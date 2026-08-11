"""Crystallization metrics for the checkpoint sweep.

All metrics are computed per (position, layer) cell from the *pre-softmax*
J-lens logits over the full vocabulary, then aggregated over positions and
the workspace band. Every metric ships with a null control so we report
signal = observed - control:

  kurtosis          excess kurtosis of the vocabulary score distribution --
                    how sharply the readout is peaked on a few tokens.
  occupancy         gradient-pursuit occupancy (article Fig. 30): the number
                    of J-lens vectors active at above-chance levels, i.e. the
                    K at which the marginal reconstruction gain of the
                    J-lens dictionary falls below a same-size random-direction
                    dictionary. The participation ratio (occupancy_pr) is
                    retained as a cheap secondary proxy.
  autocorrelation   the rate at which the top-1 lens token repeats on
                    adjacent positions (minus a position-shuffled null) --
                    whether concepts persist across the token stream.
  next-token match  the fraction of positions where the top-k lens token
                    equals the model's own top-1 next-token prediction --
                    locates the workspace onset and the motor regime.

The null control reads the same J_l on random unit directions, so kurtosis
and occupancy are measured against a "no structure" baseline that already
accounts for the unembedding's token distribution.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from experiment_config import (
    GP_K,
    GP_NNLS_ITERS,
    GP_POSITIONS,
    GP_TOL,
    TOP_K_ENERGY,
)
from jlens.hooks import ActivationRecorder


def excess_kurtosis(x: torch.Tensor) -> torch.Tensor:
    """Excess kurtosis of the last dimension of ``x`` (mean-0, variance-1)."""
    x = x.float()
    mu = x.mean(dim=-1, keepdim=True)
    centered = x - mu
    var = centered.square().mean(dim=-1)
    kurt = centered.pow(4).mean(dim=-1) / (var.square() + 1e-12) - 3.0
    # Cells whose scores are all identical (sigma ~ 0) carry no information.
    kurt = torch.where(var < 1e-8, torch.zeros_like(kurt), kurt)
    return kurt


def participation_ratio(logits: torch.Tensor) -> torch.Tensor:
    """Effective number of active tokens: 1 / sum_i p_i^2 with p = softmax."""
    p = logits.float().softmax(dim=-1)
    return 1.0 / p.square().sum(dim=-1).clamp_min(1e-12)


def topk_logit_energy(logits: torch.Tensor, k: int = TOP_K_ENERGY) -> torch.Tensor:
    """Fraction of squared-logit mass carried by the top-k tokens."""
    x = logits.float()
    total = x.square().sum(dim=-1).clamp_min(1e-12)
    topk = x.topk(k, dim=-1).values.square().sum(dim=-1)
    return topk / total


def _cell_stats(logits: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-row statistics of a [..., vocab] logits tensor."""
    return {
        "kurtosis": excess_kurtosis(logits),
        "occupancy_pr": participation_ratio(logits),
        "top25_energy": topk_logit_energy(logits),
    }


def _mean(vals: list[torch.Tensor]) -> float:
    if not vals:
        return float("nan")
    return float(torch.cat([v.flatten() for v in vals]).mean())


def _autocorr(
    top1_seqs: list[torch.Tensor], delta: int, gen: torch.Generator
) -> tuple[float, float]:
    """Adjacent-match rate of top-1 token sequences vs a shuffled null."""
    if not top1_seqs:
        return float("nan"), float("nan")
    real_sum, null_sum, n_pairs = 0.0, 0.0, 0
    for ids in top1_seqs:
        ids = ids.cpu()  # small index tensors; shuffle on CPU
        if ids.numel() <= delta:
            continue
        pairs = ids[:-delta] == ids[delta:]
        real_sum += pairs.sum().item()
        shuffled = ids[torch.randperm(ids.numel(), generator=gen)]
        null_sum += (shuffled[:-delta] == shuffled[delta:]).sum().item()
        n_pairs += pairs.numel()
    if n_pairs == 0:
        return float("nan"), float("nan")
    return real_sum / n_pairs, null_sum / n_pairs


@torch.no_grad()
def _greedy_pursuit_ev(
    x: torch.Tensor,
    dictionary: torch.Tensor,
    *,
    k: int,
    nnls_iters: int,
    corr_tol: float,
) -> torch.Tensor:
    """Nonnegative gradient pursuit (Blumensath & Davies), batched over rows.

    ``x`` is [P, d] activations; ``dictionary`` is [V, d] atom rows (the
    J-lens vectors, or the random-direction control). Returns ``ev`` [P, k]:
    the cumulative explained variance after each atom, carried forward for
    cells that terminate early. Same algorithm as
    ``sparse_decomposition.nonnegative_gradient_pursuit`` (selection by
    unit-normalized correlation, NNLS refit on the support), fully vectorized:
    selection is one GEMM over all rows, and the NNLS refits run as batched
    (P, k, d) tensor ops instead of a Python loop, so the 50k-atom dictionary
    stays cheap and keeps the GPU busy.
    """
    P = x.shape[0]
    x = x.float()
    dictionary = dictionary.float()
    atom_norms = dictionary.norm(dim=-1).clamp_min(1e-12)
    x_norm2 = x.square().sum(dim=-1).clamp_min(1e-30)
    residual = x.clone()
    ev = torch.zeros(P, k, dtype=torch.float32, device=x.device)
    support = torch.full((P, k), -1, dtype=torch.long, device=x.device)
    alpha = torch.zeros(P, k, dtype=x.dtype, device=x.device)
    active = torch.arange(P, device=x.device)

    for step in range(k):
        if active.numel() == 0:
            break
        # --- SELECT ---------------------------------------------------------
        scores = dictionary @ residual[active].t() / atom_norms.unsqueeze(-1)
        sup = support[active]  # [P', k], -1 padded
        valid = sup >= 0
        if valid.any():
            cols = torch.arange(active.numel(), device=x.device).unsqueeze(1)
            cols = cols.expand_as(sup)
            scores[sup[valid], cols[valid]] = float("-inf")
        best = scores.argmax(dim=0)  # [P']
        corr = scores[best, torch.arange(active.numel(), device=x.device)]
        keep = corr > corr_tol
        if not keep.any():
            break
        rows = active[keep]  # [P'']
        best = best[keep]

        # --- REFIT (batched NNLS on the enlarged support) --------------------
        slots = (support[rows] >= 0).sum(dim=1)
        support[rows, slots] = best
        alpha[rows, slots] = 0.0
        sup_rows = support[rows]                              # [P'', k]
        mask = sup_rows >= 0
        Ds = dictionary[sup_rows.clamp(min=0)] * mask.unsqueeze(-1)
        Ds_t = Ds.transpose(1, 2)                             # [P'', d, k]
        xa = x[rows]
        step_size = 1.0 / (Ds.square().sum(dim=(1, 2)).clamp_min(1e-12))
        a = alpha[rows]
        for it in range(nnls_iters):
            recompute = torch.bmm(Ds_t, a.unsqueeze(-1)).squeeze(-1)
            grad = torch.bmm(
                Ds, (recompute - xa).unsqueeze(-1)
            ).squeeze(-1)
            grad = grad * mask
            new_a = torch.clamp(a - step_size.unsqueeze(-1) * grad, min=0.0)
            diff = (new_a - a).abs().max()
            a = new_a
            if it % 10 == 0 and diff.item() < 1e-7:
                break
        a = a * mask
        a[a < 1e-12] = 0.0
        alpha[rows] = a

        component = torch.bmm(Ds_t, a.unsqueeze(-1)).squeeze(-1)
        residual[rows] = xa - component
        ev[rows, step] = 1.0 - residual[rows].square().sum(dim=-1) / x_norm2[rows]
        active = rows
    return ev.cummax(dim=1).values


def _occupancy_stats(
    ev_real: torch.Tensor, ev_ctrl: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Article Fig. 30 occupancy: first K where the J-lens marginal
    reconstruction gain falls below a same-size random-direction control.

    Returns (occupancy_K, EV_real at K, EV_control at K) per row, with
    occupancy capped at the sweep length when the J dictionary beats the
    control at every marginal step.
    """
    P, k = ev_real.shape
    marg_real = ev_real.diff(dim=1, prepend=ev_real.new_zeros(P, 1))
    marg_ctrl = ev_ctrl.diff(dim=1, prepend=ev_ctrl.new_zeros(P, 1))
    below = marg_real < marg_ctrl
    idx = torch.arange(1, k + 1, device=ev_real.device).float()
    first = (below.float() * idx.unsqueeze(0)).masked_fill(
        ~below, float("inf")
    ).min(dim=1).values
    crossing = torch.where(
        torch.isfinite(first), first, ev_real.new_full((P,), float(k))
    )
    k_idx = crossing.long().clamp(1, k) - 1
    rows = torch.arange(P, device=ev_real.device)
    return crossing, ev_real[rows, k_idx], ev_ctrl[rows, k_idx]


@torch.no_grad()
def compute_metrics(
    model,
    lens,
    eval_prompts: Sequence[str],
    layers: Sequence[int],
    *,
    control_vectors: int = 64,
    skip_first: int = 16,
    autocorr_delta: int = 1,
    seed: int = 0,
    gp_k: int = GP_K,
    gp_positions: int = GP_POSITIONS,
    gp_corr_tol: float = GP_TOL,
    gp_nnls_iters: int = GP_NNLS_ITERS,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute crystallization metrics for one fitted lens + model pair.

    Returns ``(flat_metrics, curves)`` where ``curves`` maps each layer to its
    per-layer statistics and ``flat_metrics`` averages them over the supplied
    ``layers`` (the workspace band).
    """
    d_model = model.d_model
    layer_stats: dict[int, dict[str, list[torch.Tensor]]] = {
        layer: {k: [] for k in (
            "kurtosis",
            "occupancy_pr",
            "top25_energy",
            "occupancy_gp",
            "gp_ev",
            "gp_ev_control",
            "gp_ev_atk_signal",
        )}
        for layer in layers
    }
    layer_controls: dict[int, dict[str, list[torch.Tensor]]] = {
        layer: {k: [] for k in ("kurtosis", "occupancy_pr")} for layer in layers
    }
    top1_seqs: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    nexttok_top1: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    nexttok_top5: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    residuals: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}

    final_layer = model.n_layers - 1
    record_at = sorted(set(layers) | {final_layer})
    for prompt in eval_prompts:
        input_ids = model.encode(prompt, max_length=512)
        with ActivationRecorder(model.layers, at=record_at) as recorder:
            model.forward(input_ids)
            activations = {i: recorder.activations[i].detach() for i in record_at}
        seq_len = input_ids.shape[1]
        positions = list(range(skip_first, max(skip_first + 1, seq_len - 1)))
        if not positions:
            continue
        model_top1 = model.unembed(
            activations[final_layer][0][positions].float()
        ).float().argmax(dim=-1)

        for layer in layers:
            res = activations[layer][0][positions].float()
            residuals[layer].append(res)
            # Per-cell statistics are computed on the GPU: the [P, V] logits
            # stay on-device and only small per-position summaries cross to
            # the CPU (this is ~100x faster than reducing 50k-vocab tensors on
            # the host for every cell).
            cell = model.unembed(lens.transport(res, layer)).float()
            stats = _cell_stats(cell)
            for key in ("kurtosis", "occupancy_pr", "top25_energy"):
                layer_stats[layer][key].append(stats[key])
            top1_seqs[layer].append(cell.argmax(dim=-1))
            lens_top1 = cell.topk(1, dim=-1).indices.squeeze(-1)
            lens_top5 = cell.topk(5, dim=-1).indices
            nexttok_top1[layer].append((lens_top1 == model_top1).float())
            nexttok_top5[layer].append(
                (lens_top5 == model_top1.unsqueeze(-1)).any(dim=-1).float()
            )

    # Null controls: read out the same J_l on random unit directions.
    for layer in layers:
        J = lens.jacobians[layer].to(model.input_device)
        gen = torch.Generator(device=model.input_device).manual_seed(seed + layer + 1)
        vecs = torch.randn(
            control_vectors, d_model, generator=gen, device=model.input_device
        )
        vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        control_logits = model.unembed(vecs @ J.T)
        control_stats = _cell_stats(control_logits)
        for key, vals in layer_controls[layer].items():
            vals.append(control_stats[key])

    # --- Gradient-pursuit occupancy (article Fig. 30) -------------------------
    # Decompose raw residual activations into sparse nonnegative combinations
    # of J-lens vectors (rows of W_U J_l), and compare against a same-size
    # dictionary of random unit directions. Occupancy is the K at which the
    # J-lens marginal reconstruction gain falls below the control's.
    # On 7B models the 128k x 4096 fp32 dictionaries are ~2.1 GB each, so we
    # keep only the unembedding rows on the GPU and move the rest of the model
    # to CPU for this sweep (the residuals are already captured).
    device = model.input_device
    W = model._lm_head.weight.float()
    hf_model = getattr(model, "_hf_model", None)
    if hf_model is not None:
        hf_model.to("cpu")
        torch.cuda.empty_cache()
    for layer in layers:
        cells = residuals[layer]
        if not cells:
            continue
        X_all = torch.cat(cells, dim=0)
        n = X_all.shape[0]
        if n > gp_positions:
            idx = torch.linspace(0, n - 1, gp_positions, device=device).round().long()
            X = X_all[idx]
        else:
            X = X_all
        J = lens.jacobians[layer].to(device)
        D = W @ J  # [V, d] J-lens vectors (unembedding in residual coords)
        gen = torch.Generator(device=device).manual_seed(seed + layer + 1000)
        D_ctrl = torch.randn(
            D.shape[0], D.shape[1], generator=gen, device=device
        )
        D_ctrl = D_ctrl / D_ctrl.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ev_real = _greedy_pursuit_ev(
            X, D, k=gp_k, nnls_iters=gp_nnls_iters, corr_tol=gp_corr_tol
        )
        ev_ctrl = _greedy_pursuit_ev(
            X, D_ctrl, k=gp_k, nnls_iters=gp_nnls_iters, corr_tol=gp_corr_tol
        )
        crossing, ev_atk, ctrl_atk = _occupancy_stats(ev_real, ev_ctrl)
        layer_stats[layer]["occupancy_gp"] = [crossing]
        layer_stats[layer]["gp_ev"] = [ev_real[:, -1]]
        layer_stats[layer]["gp_ev_control"] = [ev_ctrl[:, -1]]
        layer_stats[layer]["gp_ev_atk_signal"] = [ev_atk - ctrl_atk]

    curves: dict[str, dict[str, float]] = {}
    flat: dict[str, list[float]] = {k: [] for k in (
        "kurtosis",
        "kurtosis_control",
        "occupancy_pr",
        "occupancy_pr_control",
        "occupancy_gp",
        "gp_ev",
        "gp_ev_control",
        "gp_ev_signal",
        "gp_ev_atk_signal",
        "top25_energy",
        "autocorr",
        "autocorr_null",
        "nexttok_top1",
        "nexttok_top5",
    )}

    for layer in layers:
        gen = torch.Generator().manual_seed(seed + layer)
        autocorr_real, autocorr_null = _autocorr(
            top1_seqs[layer], autocorr_delta, gen
        )
        entry = {
            "kurtosis": _mean(layer_stats[layer]["kurtosis"]),
            "kurtosis_control": _mean(layer_controls[layer]["kurtosis"]),
            "occupancy_pr": _mean(layer_stats[layer]["occupancy_pr"]),
            "occupancy_pr_control": _mean(layer_controls[layer]["occupancy_pr"]),
            "occupancy_gp": _mean(layer_stats[layer]["occupancy_gp"]),
            "gp_ev": _mean(layer_stats[layer]["gp_ev"]),
            "gp_ev_control": _mean(layer_stats[layer]["gp_ev_control"]),
            "gp_ev_signal": _mean(layer_stats[layer]["gp_ev"])
            - _mean(layer_stats[layer]["gp_ev_control"]),
            "gp_ev_atk_signal": _mean(layer_stats[layer]["gp_ev_atk_signal"]),
            "top25_energy": _mean(layer_stats[layer]["top25_energy"]),
            "autocorr": autocorr_real,
            "autocorr_null": autocorr_null,
            "nexttok_top1": _mean(nexttok_top1[layer]),
            "nexttok_top5": _mean(nexttok_top5[layer]),
        }
        curves[str(layer)] = entry
        for key in flat:
            flat[key].append(entry[key])

    return {
        key: float(torch.tensor(vals).mean()) if vals else float("nan")
        for key, vals in flat.items()
    }, curves


@torch.no_grad()
def compute_eval_loss(
    hf_model, tokenizer, prompts: Sequence[str], max_seq_len: int
) -> tuple[float, float]:
    """Held-out next-token loss in nats/token, plus perplexity."""
    hf_model.eval()
    total_nll, total_tokens = 0.0, 0
    for text in prompts:
        ids = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_seq_len
        ).input_ids.to(hf_model.device)
        logits = hf_model(ids).logits.float()
        shift_logits = logits[..., :-1, :].reshape(-1, logits.size(-1))
        shift_labels = ids[..., 1:].reshape(-1)
        if shift_labels.numel() == 0:
            continue
        total_nll += torch.nn.functional.cross_entropy(
            shift_logits, shift_labels, reduction="sum"
        ).item()
        total_tokens += shift_labels.numel()
    nats = total_nll / max(total_tokens, 1)
    return nats, float(torch.exp(torch.tensor(nats)))
