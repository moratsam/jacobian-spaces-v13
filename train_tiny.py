"""Train a small GPT-2 from scratch on WikiText-103 with dense early
checkpoints, to locate the workspace "flash" in token space.

Why this experiment exists (README §6.5, experiment 1): every released
checkpoint suite starts too late to resolve the flash. Pythia's occupancy
peaks at ~60M tokens, yet the earliest modern checkpoints are at 9B
(OpenEuroLLM), 20B (TrillionLabs), or 94B (SmolLM3) tokens. Training a
125M-parameter GPT-2 on the *same* WikiText-103 corpus with checkpoints every
few million tokens directly measures when occupancy rises and begins fading.

Checkpoints are saved in HF format under
``exp0/ckpts-local/tiny-flash-160m/ckpt-{tokens}`` (plus a loss log), then
swept with the standard harness::

    python train_tiny.py
    python fit_checkpoints.py --model tiny-flash-160m --steps full

"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset
import transformers

import experiment_config as cfg


SEQ_LEN = 256
BATCH = 32
BLOCK_SIZE = 100_000_000  # total tokens

#: tokens -> save a checkpoint
CHECKPOINT_TOKENS = [
    0,
    2_500_000,
    5_000_000,
    7_500_000,
    10_000_000,
    12_500_000,
    15_000_000,
    17_500_000,
    20_000_000,
    25_000_000,
    30_000_000,
    40_000_000,
    50_000_000,
    60_000_000,
    70_000_000,
    80_000_000,
    90_000_000,
    100_000_000,
]


class WikiTextStream(IterableDataset):
    """Stream WikiText-103 raw lines into fixed-length token sequences."""

    def __init__(self, tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __iter__(self):
        from datasets import load_dataset

        ds = load_dataset(
            "Salesforce/wikitext",
            "wikitext-103-raw-v1",
            split="train",
            streaming=True,
        )
        buffer: list[int] = []
        for record in ds:
            ids = self.tokenizer(
                record["text"], add_special_tokens=False
            ).input_ids
            buffer.extend(ids)
            while len(buffer) >= self.seq_len:
                yield torch.tensor(buffer[: self.seq_len], dtype=torch.long)
                buffer = buffer[self.seq_len :]


def build_model(device: str):
    config = transformers.GPT2Config(
        vocab_size=50_257,
        n_positions=1024,  # >= 512, the harness' readout truncation length
        n_embd=768,
        n_layer=12,
        n_head=12,
        n_inner=3072,
        activation_function="gelu_new",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
    )
    model = transformers.GPT2LMHeadModel(config)
    return model.to(device=device, dtype=torch.bfloat16)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tokens", type=int, default=BLOCK_SIZE)
    p.add_argument("--save-every-tokens", type=int, default=2_500_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = args.device
    out_root = Path(cfg.EXP0_DIR) / "ckpts-local" / "tiny-flash-160m"
    out_root.mkdir(parents=True, exist_ok=True)

    tokenizer = transformers.GPT2Tokenizer.from_pretrained("gpt2")
    model = build_model(device)
    print(f"model params: {sum(x.numel() for x in model.parameters()):,} "
          f"| device={device} | tokens target={args.tokens:,}")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    total_steps = args.tokens // (BATCH * SEQ_LEN)
    warmup = min(500, total_steps // 10)

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 1e-4 + 0.5 * (args.lr - 1e-4) * (1 + math.cos(progress))

    data = DataLoader(
        WikiTextStream(tokenizer, SEQ_LEN),
        batch_size=BATCH,
    )
    iterator = iter(data)

    def save_ckpt(tokens: int, step: int, loss: float) -> None:
        path = out_root / f"ckpt-{tokens}"
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        print(f"[ckpt] tokens={tokens:,} step={step} loss={loss:.3f} -> {path}")

    log_path = out_root / "loss_log.jsonl"
    tokens_seen = 0
    step = 0
    t0 = time.perf_counter()
    save_ckpt(0, 0, float("nan"))

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        while tokens_seen < args.tokens:
            try:
                batch = next(iterator).to(device)
            except StopIteration:
                print("dataset exhausted early; stopping")
                break
            model.train()
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g in optim.param_groups:
                g["lr"] = lr_at(step)
            optim.step()
            optim.zero_grad(set_to_none=True)
            tokens_seen += batch.numel()
            step += 1

            if step % 50 == 0:
                rate = tokens_seen / (time.perf_counter() - t0)
                print(f"[{step:>6}] tokens={tokens_seen:>10,} "
                      f"loss={loss.item():.3f} lr={lr_at(step):.2e} "
                      f"tok/s={rate:,.0f} eta={ (args.tokens - tokens_seen) / max(rate,1):.0f}s")
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(
                        {"step": step, "tokens": tokens_seen, "loss": loss.item()}
                    ) + "\n")

            saved = [t for t in CHECKPOINT_TOKENS
                     if tokens_seen - batch.numel() < t <= tokens_seen]
            for t in saved:
                save_ckpt(t, step, loss.item())

    print(f"done in {time.perf_counter() - t0:.0f}s; checkpoints in {out_root}")


if __name__ == "__main__":
    main()
