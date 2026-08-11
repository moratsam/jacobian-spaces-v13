"""Adaptive workspace-band analysis (README §6.5 experiment 3).

The headline metrics average over a *fixed* workspace band (35-90% of depth).
If the band itself narrows or shifts with training, fixed-band aggregates
could misreport late-training changes. This script re-estimates the band per
checkpoint from per-layer gradient-pursuit occupancy and re-aggregates the
metrics over it, then compares against the fixed-band headline values.

Band rule: layers whose occupancy_gp >= max(1.5, 0.5 * max_occupancy) are
"active"; the band is the contiguous span from the first to the last active
layer. (Occupancy ≈ 1 is the random-init floor, so 1.5 is a conservative
activity threshold.)

Usage::

    python adaptive_band.py --model pythia-160m
    python adaptive_band.py --model openeurollm-0.7b
    python adaptive_band.py --model smollm3-3b

Output: results/<model>/adaptive_band.csv and a printed comparison table.
"""

from __future__ import annotations

import argparse
import csv
import json

import experiment_config as cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=sorted(cfg.MODELS),
        default=cfg.DEFAULT_MODEL,
        help="which checkpointed model's curves to re-analyze",
    )
    return p.parse_args()


def load_rows_and_curves(model: str):
    cfg.select_model(model)
    with cfg.metrics_csv().open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    curves = {}
    for path in sorted(cfg.curves_dir().glob("*.json")):
        curves[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return rows, curves


def adaptive_band(curve: dict[str, dict[str, float]]) -> list[int]:
    """Layers inside the re-estimated workspace band for one checkpoint."""
    layers = sorted(int(l) for l in curve)
    occ = {l: curve[str(l)]["occupancy_gp"] for l in layers}
    peak = max(occ.values())
    threshold = max(1.5, 0.5 * peak)
    active = [l for l in layers if occ[l] >= threshold]
    if not active:
        return []
    lo, hi = active[0], active[-1]
    return [l for l in layers if lo <= l <= hi]


def band_mean(curve: dict[str, dict[str, float]], band: list[int], key: str) -> float:
    vals = [curve[str(l)][key] for l in band if key in curve[str(l)]]
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> None:
    args = parse_args()
    rows, curves = load_rows_and_curves(args.model)
    out_path = cfg.results_dir() / "adaptive_band.csv"

    fields = [
        "step",
        "eval_loss",
        "fixed_occ_gp",
        "adapt_occ_gp",
        "fixed_ev_sig",
        "adapt_ev_sig",
        "fixed_auto",
        "adapt_auto",
        "band_first",
        "band_last",
        "band_width",
        "band_shift_pct",
    ]
    lines = []
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            step = row["step"]
            curve = curves.get(str(step))
            if not curve:
                continue
            band = adaptive_band(curve)
            if not band:
                continue
            n_layers = max(int(l) for l in curve) + 1
            lo, hi = band[0], band[-1]
            entry = {
                "step": step,
                "eval_loss": row.get("eval_loss", ""),
                "fixed_occ_gp": row.get("occupancy_gp", ""),
                "adapt_occ_gp": f"{band_mean(curve, band, 'occupancy_gp'):.3f}",
                "fixed_ev_sig": row.get("gp_ev_signal", ""),
                "adapt_ev_sig": (
                    f"{band_mean(curve, band, 'gp_ev') - band_mean(curve, band, 'gp_ev_control'):.4f}"
                ),
                "fixed_auto": row.get("autocorr_signal", ""),
                "adapt_auto": (
                    f"{band_mean(curve, band, 'autocorr') - band_mean(curve, band, 'autocorr_null'):.4f}"
                ),
                "band_first": lo,
                "band_last": hi,
                "band_width": len(band),
                "band_shift_pct": f"{100.0 * (lo + hi) / 2 / n_layers:.1f}",
            }
            writer.writerow(entry)
            lines.append(entry)

    print(f"adaptive band analysis: {out_path}\n")
    print(f"{'step':>8} {'loss':>6} {'occ_fix':>7} {'occ_adapt':>9} "
          f"{'ev_fix':>7} {'ev_adapt':>8} {'band':>9}")
    for e in lines:
        print(f"{e['step']:>8} {float(e['eval_loss']):>6.3f} "
              f"{float(e['fixed_occ_gp']):>7.1f} {float(e['adapt_occ_gp']):>9.1f} "
              f"{float(e['fixed_ev_sig']):>7.3f} {float(e['adapt_ev_sig']):>8.3f} "
              f"{e['band_first']:>4}-{e['band_last']:<4}")

    # Did the adaptive band rescue late-training occupancy vs the fixed band?
    late = [e for e in lines if float(e["eval_loss"]) < 4.0]
    if late:
        ratios = [float(e["adapt_occ_gp"]) / max(float(e["fixed_occ_gp"]), 1e-9)
                  for e in late]
        print(f"\nlate-training (loss<4.0): {len(late)} ckpts; "
              f"mean adapt/fixed occupancy ratio = {sum(ratios) / len(ratios):.2f}")


if __name__ == "__main__":
    main()
