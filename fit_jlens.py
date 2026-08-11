"""Fit a Jacobian lens for any HF decoder (WikiText-103 corpus, released recipe)."""

import argparse
import gc

import jlens
import torch
import transformers
from tqdm import tqdm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--dim-batch", type=int, default=32)
    ap.add_argument("--out", default="jacobian_lens.pt")
    args = ap.parse_args()

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16
    ).cuda()
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    model = jlens.from_hf(hf, tok)

    from jlens.examples import load_wikitext_prompts

    prompts = load_wikitext_prompts(n_prompts=args.n_prompts)
    gc.collect()  # datasets streaming can abort at interpreter exit otherwise

    with tqdm(prompts, desc="fitting", unit="prompt") as bar:
        lens = jlens.fit(model, bar, dim_batch=args.dim_batch, max_seq_len=128)
    lens.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
