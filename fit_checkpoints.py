"""Fit a Jacobian lens per training checkpoint and measure workspace
crystallization (kurtosis / occupancy / autocorrelation) plus a held-out
next-token loss, for any model in the experiment_config registry.

Usage (from exp0/)::

    python fit_checkpoints.py --model openeurollm-0.7b --steps quick  # smoke
    python fit_checkpoints.py --model pythia-160m                     # full sweep

Each step's lens is cached under lenses/<model>/{step}.pt and its resumable
fitting checkpoint under ckpts/<model>/{step}.ckpt, so reruns skip finished
steps unless --force is passed. Results accumulate in
results/<model>/metrics.csv and results/<model>/curves/{step}.json.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import queue
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hf import Layout

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_config as cfg  # noqa: E402
from corpus import load_corpus  # noqa: E402
from metrics import compute_eval_loss, compute_metrics  # noqa: E402


#: transformers 5.x renamed GPTNeoXForCausalLM's output head from
#: ``embed_out`` to ``lm_head``, which breaks jlens' built-in GPT-NeoX layout
#: detection. Pass the layout explicitly until that is fixed upstream.
_LAYOUTS = {
    "gpt_neox": Layout(
        path="gpt_neox",
        norm="final_layer_norm",
        embed="embed_in",
        lm_head="lm_head",
    ),
}


def _model_layout() -> Layout | None:
    """Explicit jlens layout for models whose head rename breaks auto-detect
    (Pythia); None for modern families (Qwen3 / Llama / SmolLM3) that jlens
    auto-detects via the default ``Layout("model")``."""
    key = cfg.layout_override()
    return _LAYOUTS[key] if key else None


METRICS_FIELDS = [
    "step",
    "revision",
    "n_fit_prompts",
    "eval_loss",
    "perplexity",
    "kurtosis",
    "kurtosis_control",
    "kurtosis_signal",
    "occupancy_pr",
    "occupancy_pr_control",
    "occupancy_signal",
    "occupancy_gp",
    "gp_ev",
    "gp_ev_control",
    "gp_ev_signal",
    "gp_ev_atk_signal",
    "top25_energy",
    "autocorr",
    "autocorr_null",
    "autocorr_signal",
    "nexttok_top1",
    "nexttok_top5",
    "device",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=sorted(cfg.MODELS),
        default=cfg.DEFAULT_MODEL,
        help="which checkpointed model to sweep (registry in experiment_config.py)",
    )
    p.add_argument(
        "--steps",
        default="full",
        help="'full' (19 checkpoints), 'quick' (6), or a comma list of step "
        "numbers like '0,1000,143000'",
    )
    p.add_argument("--n-prompts", type=int, default=None, help="lens corpus size")
    p.add_argument("--eval-prompts", type=int, default=None, help="eval corpus size")
    p.add_argument("--dim-batch", type=int, default=64, help="Jacobian dims/backward")
    p.add_argument("--max-seq-len", type=int, default=cfg.MAX_SEQ_LEN)
    p.add_argument("--min-chars", type=int, default=cfg.MIN_CHARS)
    p.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    p.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--control-vectors", type=int, default=cfg.CONTROL_VECTORS)
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="process checkpoints in N parallel worker processes (share the "
        "GPU; each holds one model at a time). ~2 GB VRAM per worker for "
        "Pythia-160m, more for larger models.",
    )
    p.add_argument("--seed", type=int, default=cfg.SEED)
    p.add_argument("--force", action="store_true", help="refit existing lenses")
    p.add_argument("--skip-loss", action="store_true")
    p.add_argument("--skip-metrics", action="store_true")
    p.add_argument("--random-config", action="store_true",
                   help="also fit a from_config() random-init control")
    p.add_argument("--refresh-corpus", action="store_true")
    return p.parse_args()


def select_steps(spec: str) -> list[tuple[int, str]]:
    if spec in ("full", "quick", "tail"):
        return cfg.model_steps(spec)
    wanted = {int(s.strip()) for s in spec.split(",") if s.strip()}
    return [
        (step, rev) for step, rev in cfg.model_steps("full") if step in wanted
    ]


def resolve_sizes(args: argparse.Namespace, quick: bool) -> tuple[int, int]:
    n_fit = args.n_prompts or (
        cfg.QUICK_N_FIT_PROMPTS if quick else cfg.N_FIT_PROMPTS
    )
    n_eval = args.eval_prompts or (
        cfg.QUICK_N_EVAL_PROMPTS if quick else cfg.N_EVAL_PROMPTS
    )
    return n_fit, n_eval


def load_hf_model(revision: str, device: str, dtype: torch.dtype):
    spec = cfg.current()
    if spec.local:
        path = str(Path(spec.model_id) / revision)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, low_cpu_mem_usage=True
        )
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=revision,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    return model.to(device)


def load_random_config_model(device: str, dtype: torch.dtype):
    # Some checkpoint repos (SmolLM3) keep config.json only on their
    # checkpoint branches; use the first step's revision for the architecture.
    first_revision = cfg.model_steps("full")[0][1]
    spec = cfg.current()
    if spec.local:
        config = transformers.AutoConfig.from_pretrained(
            str(Path(spec.model_id) / first_revision)
        )
    else:
        config = transformers.AutoConfig.from_pretrained(
            spec.model_id, revision=first_revision
        )
    model = transformers.AutoModelForCausalLM.from_config(config)
    return model.to(device=device, dtype=dtype)


def append_metrics_row(row: dict) -> None:
    path = cfg.metrics_csv()
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in METRICS_FIELDS})


def rewrite_metrics(rows_this_run: list[dict]) -> None:
    """Collapse metrics.csv to one canonical row per step.

    Reruns append duplicate rows; prefer the row fitted on the most prompts
    (ties -> the most recent). Rows for steps not in this run are kept.
    """
    old_rows: list[dict] = []
    path = cfg.metrics_csv()
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
    this_steps = {str(r["step"]) for r in rows_this_run}
    keep = [r for r in old_rows if str(r["step"]) not in this_steps]
    best: dict[str, dict] = {}
    for r in [*keep, *rows_this_run]:
        key = str(r["step"])
        prev = best.get(key)

        def nfit(row: dict) -> int:
            try:
                return int(row.get("n_fit_prompts", 0) or 0)
            except (TypeError, ValueError):
                return 0

        if prev is None or nfit(r) >= nfit(prev):
            best[key] = r
    ordered = [best[str(r["step"])] for r in [*keep, *rows_this_run]]
    seen: set[str] = set()
    rows_out: list[dict] = []
    for r in ordered:
        if str(r["step"]) not in seen:
            rows_out.append(r)
            seen.add(str(r["step"]))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in METRICS_FIELDS} for r in rows_out)


def process_step(
    *,
    step: int | str,
    revision: str | None,
    args: argparse.Namespace,
    tokenizer,
    fit_prompts: list[str],
    eval_prompts: list[str],
    device: str,
    dtype: torch.dtype,
    append_row: bool = True,
) -> dict:
    label = f"{step}" if revision else f"random-config"
    lens_path = cfg.lens_dir() / f"{label}.pt"
    ckpt_path = cfg.ckpt_dir() / f"{label}.ckpt"
    t0 = time.perf_counter()

    # --- fit or load the lens ------------------------------------------------
    if lens_path.exists() and not args.force:
        print(f"[{label}] loading cached lens")
        lens = jlens.JacobianLens.load(str(lens_path))
        hf_model = None
    else:
        hf_model = (
            load_hf_model(revision, device, dtype)
            if revision
            else load_random_config_model(device, dtype)
        )
        model = jlens.from_hf(hf_model, tokenizer, layout=_model_layout())
        print(
            f"[{label}] fitting lens: {len(fit_prompts)} prompts, "
            f"d={model.d_model}, target=L{model.n_layers - 1}, "
            f"device={device} dtype={dtype}"
        )
        lens = jlens.fit(
            model,
            fit_prompts,
            target_layer=cfg.TARGET_LAYER,
            dim_batch=args.dim_batch,
            max_seq_len=args.max_seq_len,
            skip_first=cfg.SKIP_FIRST_N_POSITIONS,
            checkpoint_path=str(ckpt_path),
        )
        lens.save(str(lens_path))
        print(f"[{label}] lens fitted and saved ({time.perf_counter() - t0:.0f}s)")

    # --- metrics and loss ------------------------------------------------------
    row: dict = {
        "step": label,
        "revision": revision or "from_config",
        "n_fit_prompts": lens.n_prompts,
        "device": device,
    }
    curves: dict = {}
    if not args.skip_metrics or not args.skip_loss:
        if hf_model is None:
            hf_model = (
                load_hf_model(revision, device, dtype)
                if revision
                else load_random_config_model(device, dtype)
            )
        model = jlens.from_hf(hf_model, tokenizer, layout=_model_layout())
        layers = cfg.workspace_layers(model.n_layers)
        print(f"[{label}] evaluating on {len(eval_prompts)} prompts, "
              f"workspace layers {layers}")
        if not args.skip_loss:
            loss, ppl = compute_eval_loss(
                hf_model, tokenizer, eval_prompts, args.max_seq_len
            )
            row["eval_loss"], row["perplexity"] = loss, ppl
            print(f"[{label}] eval_loss={loss:.3f} nats/tok, ppl={ppl:.1f}")
        if not args.skip_metrics:
            flat, curves = compute_metrics(
                model,
                lens,
                eval_prompts,
                layers,
                control_vectors=args.control_vectors,
                skip_first=cfg.SKIP_FIRST_N_POSITIONS,
                seed=args.seed,
            )
            row.update(
                kurtosis=flat["kurtosis"],
                kurtosis_control=flat["kurtosis_control"],
                kurtosis_signal=flat["kurtosis"] - flat["kurtosis_control"],
                occupancy_pr=flat["occupancy_pr"],
                occupancy_pr_control=flat["occupancy_pr_control"],
                occupancy_signal=flat["occupancy_pr"]
                - flat["occupancy_pr_control"],
                occupancy_gp=flat["occupancy_gp"],
                gp_ev=flat["gp_ev"],
                gp_ev_control=flat["gp_ev_control"],
                gp_ev_signal=flat["gp_ev_signal"],
                gp_ev_atk_signal=flat["gp_ev_atk_signal"],
                top25_energy=flat["top25_energy"],
                autocorr=flat["autocorr"],
                autocorr_null=flat["autocorr_null"],
                autocorr_signal=flat["autocorr"] - flat["autocorr_null"],
                nexttok_top1=flat["nexttok_top1"],
                nexttok_top5=flat["nexttok_top5"],
            )
            (cfg.curves_dir() / f"{label}.json").write_text(
                json.dumps(curves, indent=1), encoding="utf-8"
            )
            print(f"[{label}] kurtosis_signal={row['kurtosis_signal']:.3f} "
                  f"occupancy_signal={row['occupancy_signal']:.2f} "
                  f"occupancy_gp={row['occupancy_gp']:.1f} "
                  f"gp_ev_signal={row['gp_ev_signal']:.4f} "
                  f"autocorr_signal={row['autocorr_signal']:.4f}")
        del model
    if hf_model is not None:
        del hf_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if append_row:
        append_metrics_row(row)
    print(f"[{label}] done ({time.perf_counter() - t0:.0f}s total)")
    return row


def worker_main(
    worker_id: int,
    steps: list[tuple[int, str]],
    args: argparse.Namespace,
    fit_prompts: list[str],
    eval_prompts: list[str],
    device: str,
    dtype: torch.dtype,
    queue,
) -> None:
    """Process a subset of checkpoints in a spawned process (shared GPU)."""
    jlens.configure_logging()
    cfg.select_model(args.model)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        cfg.tokenizer_id(), revision=cfg.tokenizer_revision()
    )
    rows = []
    for step, revision in steps:
        row = process_step(
            step=step,
            revision=revision,
            args=args,
            tokenizer=tokenizer,
            fit_prompts=fit_prompts,
            eval_prompts=eval_prompts,
            device=device,
            dtype=dtype,
            append_row=False,
        )
        rows.append(row)
    queue.put((worker_id, rows))


def main() -> None:
    args = parse_args()
    cfg.select_model(args.model)
    steps = select_steps(args.steps)
    quick = args.steps == "quick"
    n_fit, n_eval = resolve_sizes(args, quick)

    jlens.configure_logging()
    cfg.make_dirs()

    fit_prompts, eval_prompts, source = load_corpus(
        n_fit, n_eval, force_refresh=args.refresh_corpus
    )
    print(f"corpus: {len(fit_prompts)} fit / {len(eval_prompts)} eval prompts "
          f"from {source}")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {
        "auto": torch.bfloat16 if device == "cuda" else torch.float32,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.dtype]
    print(f"device={device} dtype={dtype}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        cfg.tokenizer_id(), revision=cfg.tokenizer_revision()
    )

    # Workspace band for meta.json (from the real config, not a fixed depth).
    first_revision = cfg.model_steps("full")[0][1]
    spec = cfg.current()
    if spec.local:
        n_layers = transformers.AutoConfig.from_pretrained(
            str(Path(spec.model_id) / first_revision)
        ).num_hidden_layers
    else:
        n_layers = transformers.AutoConfig.from_pretrained(
            spec.model_id, revision=first_revision
        ).num_hidden_layers
    meta_workspace = cfg.workspace_layers(n_layers)

    meta = {
        "hypothesis": (
            "workspace crystallization (kurtosis, occupancy, autocorrelation "
            "of J-lens readouts) increases monotonically with training and "
            "may saturate before held-out loss"
        ),
        "model": cfg.model_id(),
        "model_key": cfg.current().name,
        "model_notes": cfg.current().notes,
        "steps": [{"step": s, "revision": r} for s, r in steps],
        "corpus_source": source,
        "n_fit_prompts": n_fit,
        "n_eval_prompts": n_eval,
        "fit_prompts_file": str(cfg.FIT_PROMPTS_FILE),
        "eval_prompts_file": str(cfg.EVAL_PROMPTS_FILE),
        "target_layer": cfg.TARGET_LAYER,
        "max_seq_len": args.max_seq_len,
        "skip_first": cfg.SKIP_FIRST_N_POSITIONS,
        "dim_batch": args.dim_batch,
        "control_vectors": args.control_vectors,
        "seed": args.seed,
        "device": device,
        "dtype": str(dtype),
        "workspace_layers": meta_workspace,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    cfg.meta_json().write_text(json.dumps(meta, indent=2), encoding="utf-8")

    rows = []
    if args.workers > 1 and len(steps) > 1:
        ctx = torch.multiprocessing.get_context("spawn")
        results_queue = ctx.Queue()
        chunks = [steps[i:: args.workers] for i in range(args.workers)]
        chunks = [c for c in chunks if c]
        procs = []
        print(f"spawning {len(chunks)} workers (shared {device}, "
              f"{len(steps)} steps)")
        for wid, chunk in enumerate(chunks):
            p = ctx.Process(
                target=worker_main,
                args=(
                    wid,
                    chunk,
                    args,
                    fit_prompts,
                    eval_prompts,
                    device,
                    dtype,
                    results_queue,
                ),
            )
            p.start()
            procs.append(p)
        results: dict[int, list[dict]] = {}
        done: set[int] = set()
        while len(done) < len(chunks):
            for wid, p in enumerate(procs):
                if wid in done or p.is_alive():
                    continue
                if p.exitcode != 0:
                    raise RuntimeError(
                        f"worker {wid} died with exit code {p.exitcode}; "
                        f"reduce --workers (each 0.7B lens fit holds ~14 GB) "
                        f"and rerun -- finished lenses are cached"
                    )
                done.add(wid)
            try:
                wid, worker_rows = results_queue.get(timeout=2)
                results[wid] = worker_rows
                done.add(wid)
            except queue.Empty:
                continue
        rows = [r for wid in sorted(results) for r in results[wid]]
        for p in procs:
            p.join()
    else:
        for step, revision in steps:
            row = process_step(
                step=step,
                revision=revision,
                args=args,
                tokenizer=tokenizer,
                fit_prompts=fit_prompts,
                eval_prompts=eval_prompts,
                device=device,
                dtype=dtype,
            )
            rows.append(row)

    if args.random_config:
        rows.append(
            process_step(
                step="random-config",
                revision=None,
                args=args,
                tokenizer=tokenizer,
                fit_prompts=fit_prompts,
                eval_prompts=eval_prompts,
                device=device,
                dtype=dtype,
            )
        )

    rewrite_metrics(rows)

    print("\n=== summary ===")
    header = ("step", "eval_loss", "kurt_sig", "occ_sig", "auto_sig", "nt_top1")
    print("  ".join(f"{h:>10}" for h in header))
    for r in rows:
        print(
            f"{str(r.get('step', '')):>10} "
            f"{r.get('eval_loss', float('nan')):>10.3f} "
            f"{r.get('kurtosis_signal', float('nan')):>10.3f} "
            f"{r.get('occupancy_signal', float('nan')):>10.2f} "
            f"{r.get('autocorr_signal', float('nan')):>10.4f} "
            f"{r.get('nexttok_top1', float('nan')):>10.3f}"
        )
    print(f"\nresults: {cfg.metrics_csv()}  |  curves: {cfg.curves_dir()}")


if __name__ == "__main__":
    main()
