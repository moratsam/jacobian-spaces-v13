# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Slice visualisation for the Jacobian lens.

Produces an interactive HTML page per prompt: a position x layer heatmap of
the lens top-1 token with rank overlays and per-token rank-tracking charts.
Data ships as gzip'd typed-array bytes, either base64-embedded inline (single
self-contained file, d3 inlined too) or as ``slice.bin`` / ``meta.json`` /
``ranks/{tid}.bin`` sidecars for static hosting.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from jlens.hooks import ActivationRecorder
from jlens.lens import JacobianLens
from jlens.protocol import LensModel

PAGE_TEMPLATE = (files("jlens") / "data" / "slice_vis.html").read_text(encoding="utf-8")

#: The page's only external dependency. The template carries a ``__D3__``
#: placeholder; :func:`_template` fills it with either the CDN tag (fetch
#: mode) or the inlined source (embed mode).
_D3_URL = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"
_D3_SRI = "sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/lX1s46w6EPhpXdqMfjK6i"
_D3_TAG = (
    f'<script src="{_D3_URL}" integrity="{_D3_SRI}" crossorigin="anonymous"></script>'
)

_TEMPLATE_FOR_MODE: dict[PageMode, str] = {}


def _template(mode: PageMode) -> str:
    """Return :data:`PAGE_TEMPLATE` with ``__D3__`` filled in for ``mode``.

    ``"fetch"`` substitutes the SRI-pinned CDN tag. ``"embed"`` fetches d3
    once (verified against :data:`_D3_SRI`) and inlines it so the page has no
    network dependency; a fetch or integrity failure raises rather than
    silently emitting a page that depends on the CDN. Memoised per mode.
    """
    if mode in _TEMPLATE_FOR_MODE:
        return _TEMPLATE_FOR_MODE[mode]
    d3 = _D3_TAG
    if mode == "embed":
        import urllib.request

        try:
            with urllib.request.urlopen(_D3_URL, timeout=30) as response:
                body = response.read()
        except OSError as exc:
            raise RuntimeError(
                f"embed mode could not fetch d3 from {_D3_URL}; retry with network "
                "access or use mode='fetch'"
            ) from exc
        sri = "sha384-" + base64.b64encode(hashlib.sha384(body).digest()).decode()
        if sri != _D3_SRI:
            raise RuntimeError(f"d3 integrity check failed (got {sri})")
        d3 = f"<script>\n{body.decode()}\n</script>"
    _TEMPLATE_FOR_MODE[mode] = PAGE_TEMPLATE.replace("__D3__", d3)
    return _TEMPLATE_FOR_MODE[mode]


def notebook_iframe(page: str, *, height: int = 620):
    """Display a built slice page inside a Jupyter notebook.

    ``page`` is the full HTML produced by :func:`build_page` with
    ``mode="embed"``. Inlining that HTML directly into a notebook cell would
    not execute its scripts (and its styles would bleed into the notebook),
    so this wraps it in an ``<iframe srcdoc=...>``: a real nested document
    where the page's scripts run and its CSS stays scoped. Returns an
    ``IPython.display.HTML`` object, which Jupyter renders as the iframe.
    """
    import warnings

    from IPython.display import HTML

    with warnings.catch_warnings():
        # IPython suggests IFrame when it sees the tag, but IFrame has no
        # srcdoc parameter; the suggestion doesn't apply here.
        warnings.simplefilter("ignore", UserWarning)
        return HTML(
            f'<iframe style="width:100%;height:{height}px;border:0" '
            f'srcdoc="{html.escape(page)}"></iframe>'
        )


# --------------------------------------------------------------------------- #
# Token helpers
# --------------------------------------------------------------------------- #


def _ranks_of(
    logits: torch.Tensor, target_ids: torch.Tensor, *, chunk_size: int = 256
) -> torch.Tensor:
    """Full-vocab ranks of ``target_ids`` at every position, chunked over the
    sequence so peak memory is one ``[chunk_size, vocab]`` sort buffer.

    Args:
        logits: ``[seq_len, vocab]``.
        target_ids: 1-D ``[n_targets]`` (same targets at every position) or
            2-D ``[seq_len, n_targets]`` (per-position).

    Returns:
        ``[seq_len, n_targets]`` int64 ranks (0 = top).
    """
    seq_len, vocab = logits.shape
    out = torch.empty(
        seq_len, target_ids.shape[-1], dtype=torch.long, device=logits.device
    )
    arange = torch.arange(vocab, device=logits.device)
    for start in range(0, seq_len, chunk_size):
        sl = slice(start, start + chunk_size)
        sorted_idx = logits[sl].argsort(dim=-1, descending=True)
        full_rank = torch.empty_like(sorted_idx)
        full_rank.scatter_(1, sorted_idx, arange.expand_as(sorted_idx))
        idx = target_ids if target_ids.ndim == 1 else target_ids[sl]
        out[sl] = full_rank.gather(1, idx.expand(full_rank.shape[0], -1))
        del sorted_idx, full_rank
    return out


_MEANINGFUL_MASK_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _meaningful_token_mask(
    tokenizer, vocab_size: int, device: torch.device
) -> torch.Tensor:
    """Vocab mask: ``True`` for tokens that decode to word characters. Used by
    ``mask_display=True`` to restrict which tokens are *displayed* (ranks stay
    full-vocab). Cached per tokenizer."""
    cache_key = (id(tokenizer), vocab_size)
    if cache_key in _MEANINGFUL_MASK_CACHE:
        return _MEANINGFUL_MASK_CACHE[cache_key].to(device)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for token_id in range(vocab_size):
        try:
            decoded = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        except Exception:
            continue
        stripped = decoded.strip()
        if not stripped:
            continue
        if "<|" in stripped or (stripped.startswith("<") and stripped.endswith(">")):
            continue  # special tokens
        is_wordlike = all(
            ch.isalnum() or (0 < pos < len(stripped) - 1 and ch in "'-’")
            for pos, ch in enumerate(stripped)
        )
        mask[token_id] = is_wordlike
    _MEANINGFUL_MASK_CACHE[cache_key] = mask
    return mask.to(device)


# --------------------------------------------------------------------------- #
# Slice computation
# --------------------------------------------------------------------------- #


@dataclass
class SliceData:
    """Everything needed to render one slice page.

    All arrays are indexed ``[seq_len, n_layers, ...]``. ``layers`` always
    includes the model's final layer (rendered with ``J = I``, i.e. the
    model's actual output) so divergences from earlier lens rows are visible.
    ``context_token_ids``/``strs`` cover the full prompt; the slice arrays
    cover positions ``ctx_offset`` onward (``ctx_offset > 0`` only when
    ``last_n_tokens`` windowed the slice).
    """

    seq_len: int
    layers: list[int]
    context_token_ids: list[int]
    context_token_strs: list[str]
    top_ids: np.ndarray  # [seq_len, n_layers, top_n] int32
    top_ranks: np.ndarray  # [seq_len, n_layers, top_n] int32
    tracked_token_ids: list[int]
    rank_tensor: np.ndarray  # [seq_len, n_layers, n_tracked] int32
    vocab_fragment: dict[int, str]
    vocab_size: int = 0  # 0 = unknown; pages fall back to max observed rank
    #: Tokens pinned at compute time; the default pinned set for the page.
    pinned_token_ids: list[int] = field(default_factory=list)
    #: Index of the first slice position within the full prompt.
    ctx_offset: int = 0
    #: Softmax probability (over the full vocab) of each top-K token at that
    #: cell — how strongly the activation aligns with that token's J-lens
    #: vector, relative to every other token. Filled by :func:`compute_slice`;
    #: ``None`` for hand-built slices that don't need it.
    top_scores: np.ndarray | None = None  # [seq_len, n_layers, top_n] float32
    #: Cosine similarity between the raw residual at that cell and each
    #: top-K token's J-lens vector ``v_t = J_l^T w_t`` (residual-stream
    #: space). Absolute, bounded alignment: 1 = the activation points
    #: exactly along that token's lens direction.
    top_cos: np.ndarray | None = None  # [seq_len, n_layers, top_n] float32
    #: L2 norm of the raw residual at each cell (absolute scale, so raw
    #: inner products/logits can be interpreted).
    h_norm: np.ndarray | None = None  # [seq_len, n_layers] float32


@torch.no_grad()
def compute_slice(
    model: LensModel,
    lens: JacobianLens,
    prompt: str,
    *,
    input_ids: torch.Tensor | None = None,
    top_n: int = 10,
    max_tracked: int | None = None,
    pinned_token_ids: set[int] | None = None,
    layer_stride: int = 1,
    last_n_tokens: int | None = None,
    max_seq_len: int = 512,
    mask_display: bool = False,
) -> SliceData:
    """Compute the raw position × layer lens grid for one prompt.

    This is the data-gathering step behind the interactive page: it runs one
    forward pass of ``model`` on ``prompt``, then for every rendered layer
    reads the residual stream at every token position and converts it into a
    ranked list of vocabulary tokens. The conversion is exactly the lens
    readout: transport the residual into the final-layer basis with the
    fitted ``J_l`` (or use the raw residual for the model's final layer,
    where ``J = I``), then decode through the model's own unembedding.

    The returned :class:`SliceData` contains three things the page needs:

    - ``top_ids`` / ``top_ranks``: the top-``top_n`` tokens at every
      ``(position, layer)`` cell (the grid you see when you hover).
    - ``rank_tensor``: the *full-vocab* rank of every "tracked" token at
      every cell, so the page can draw rank heatmaps and line charts. A token
      is tracked if it was pinned (``pinned_token_ids``) or appears often in
      the top-K grid (bounded by ``max_tracked``).
    - ``context_token_ids`` / ``context_token_strs``: the tokenized prompt
      itself, which the page shows as the left-hand token column.

    ``layers`` on the result always ends with the model's final layer (read
    with ``J = I``), so the last column of the page is the model's actual
    output and divergences from earlier lens rows are visible.

    Args:
        model: The model to read out from.
        lens: A fitted :class:`~jlens.lens.JacobianLens`.
        prompt: Input text.
        input_ids: Optional pre-tokenized sequence ``[1, seq_len]`` (on the
            model's device) to read out instead of tokenizing ``prompt``.
            Use this when the sequence was produced by generation, so the
            lens covers prompt *and* generated tokens without a text
            round-trip that could change tokenization. When given, ``prompt``
            is only used as a label; ``max_seq_len`` still truncates.
        top_n: Top tokens kept per ``(position, layer)`` cell.
        mask_display: Restrict displayed top-K to word-like tokens (ranks stay
            full-vocab). Useful for tokenizers whose raw top-K is dominated by
            punctuation or single-character tokens.
        max_tracked: Cap on frequently-high-ranked tokens to keep full rank
            tensors for, in addition to ``pinned_token_ids``. ``None`` (the
            default) tracks every token that appears in any top-K cell.
        pinned_token_ids: Tokens that always get a full rank tensor (and are
            drawn as heatmaps on page load).
        layer_stride: Render every Nth fitted layer (a cheap way to shrink the
            grid for quick exploration; e.g. 2 renders layers 0, 2, 4, ...).
        last_n_tokens: Compute the slice grid only for the last N positions
            (the forward pass still uses the full prompt). The page still
            shows the whole prompt and labels positions with their absolute
            indices. ``None`` (default) renders every position.
        max_seq_len: Truncate the prompt to this many tokens.
    """
    tokenizer = model.tokenizer
    pinned_token_ids = set(pinned_token_ids or ())
    final_layer = model.n_layers - 1

    if not lens.source_layers:
        raise ValueError("lens has no fitted layers (jacobians is empty)")
    fitted_layers = lens.source_layers
    layers = fitted_layers[::layer_stride]
    if fitted_layers[-1] not in layers:
        layers.append(fitted_layers[-1])
    if final_layer not in layers:
        layers.append(final_layer)
    layers = sorted(set(layers))

    if input_ids is None:
        input_ids = model.encode(prompt, max_length=max_seq_len)
    else:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[1] > max_seq_len:
            input_ids = input_ids[:, :max_seq_len]
    full_len = input_ids.shape[1]
    start = 0 if last_n_tokens is None else max(0, full_len - last_n_tokens)
    seq_len = full_len - start
    context_token_ids = input_ids[0].tolist()
    context_token_strs = [
        tokenizer.decode([t], clean_up_tokenization_spaces=False)
        for t in context_token_ids
    ]

    with ActivationRecorder(model.layers, at=layers) as recorder:
        model.forward(input_ids)
        activations = {layer: recorder.activations[layer].detach() for layer in layers}

    def lens_logits(layer: int, row_lo: int, row_hi: int) -> torch.Tensor:
        """Unembed rows ``[row_lo, row_hi)`` of the layer residual (slice
        positions, not absolute token indices)."""
        residual = activations[layer][0, start + row_lo : start + row_hi].float()
        if layer in lens.jacobians:
            residual = lens.transport(residual, layer)
        # else: layer == final_layer, J = I -> this row is the model's output.
        return model.unembed(residual).float().detach()  # [rows, vocab_size]

    n_layers = len(layers)
    top_ids = np.zeros((seq_len, n_layers, top_n), dtype=np.int32)
    top_ranks = np.zeros((seq_len, n_layers, top_n), dtype=np.int32)
    top_scores = np.zeros((seq_len, n_layers, top_n), dtype=np.float32)
    top_cos = np.zeros((seq_len, n_layers, top_n), dtype=np.float32)
    h_norm = np.zeros((seq_len, n_layers), dtype=np.float32)
    display_mask: torch.Tensor | None = None
    #: Row-chunk size for the full-vocab logits/argsort buffers. Bounding the
    #: chunk keeps GPU peak memory at ~chunk x vocab regardless of how long
    #: the sequence is (important when the card is shared with other jobs).
    logit_chunk = 64
    probe = lens_logits(layers[0], 0, min(1, seq_len))
    vocab_size = int(probe.shape[-1])
    del probe

    # Pass 1: per-layer top-K. Logits are not retained across layers (they
    # would dominate memory at long seq_len x large vocab x n_layers); they
    # are also computed row-chunked so no full [seq_len, vocab] buffer ever
    # exists on device.
    for layer_idx, layer in enumerate(layers):
        if mask_display and display_mask is None:
            display_mask = _meaningful_token_mask(
                tokenizer, vocab_size, activations[layer].device
            )
        unembed_rows = getattr(model, "unembed_vectors", None)
        for row_lo in range(0, seq_len, logit_chunk):
            row_hi = min(row_lo + logit_chunk, seq_len)
            logits = lens_logits(layer, row_lo, row_hi)

            if not mask_display:
                top_idx = logits.topk(top_n, dim=-1).indices
                top_ids[row_lo:row_hi, layer_idx] = top_idx.cpu().numpy()
                top_ranks[row_lo:row_hi, layer_idx] = np.tile(
                    np.arange(top_n, dtype=np.int32), (row_hi - row_lo, 1)
                )
            else:
                top_idx = (
                    logits.masked_fill(~display_mask, float("-inf"))
                    .topk(top_n, dim=-1)
                    .indices
                )
                top_ids[row_lo:row_hi, layer_idx] = top_idx.cpu().numpy()
                top_ranks[row_lo:row_hi, layer_idx] = _ranks_of(
                    logits, top_idx, chunk_size=logit_chunk
                ).cpu().numpy()
            # Strength of alignment: the token's probability under the lens
            # distribution (softmax over the full vocab, NOT renormalized
            # over the display mask), so values are comparable across layers.
            probs = logits.softmax(dim=-1)
            top_scores[row_lo:row_hi, layer_idx] = probs.gather(
                1, top_idx
            ).cpu().numpy()
            # Absolute alignment: cosine between the raw residual and each
            # top token's J-lens vector v_t = J_l^T w_t (w_t = unembed row).
            raw = activations[layer][0, start + row_lo : start + row_hi].float()
            h_norm[row_lo:row_hi, layer_idx] = raw.norm(dim=-1).cpu().numpy()
            if unembed_rows is not None:
                w = unembed_rows(top_idx)  # [rows, top_n, d_model]
                if layer in lens.jacobians:
                    J = lens.jacobians[layer].float().to(raw.device)
                    v = w @ J.t()  # v_t = J_l^T w_t
                else:
                    v = w  # final layer: J = I, the vectors are the unembed rows
                denom = v.norm(dim=-1) * raw.unsqueeze(1).norm(dim=-1)
                cos = (v * raw.unsqueeze(1)).sum(-1) / denom.clamp_min(1e-12)
                top_cos[row_lo:row_hi, layer_idx] = cos.clamp(-1.0, 1.0).cpu().numpy()
            del logits, probs, top_idx

    # Choose tracked tokens: pinned + most-frequently-high-ranked in the top-N grid.
    flat_ids = top_ids.ravel()
    flat_ranks = top_ranks.ravel()
    score_by_token: dict[int, float] = {}
    for token_id, rank in zip(flat_ids, flat_ranks, strict=True):
        score_by_token[int(token_id)] = score_by_token.get(int(token_id), 0.0) + 1.0 / (
            int(rank) + 1
        )
    by_score = sorted(score_by_token, key=score_by_token.__getitem__, reverse=True)
    tracked = sorted(set(by_score[:max_tracked]) | pinned_token_ids)

    # Pass 2: re-unembed per layer and compute tracked-token ranks chunked
    # (no full-seq argsort; peak memory is one layer's logits + a chunk sort).
    rank_tensor = np.full((seq_len, n_layers, len(tracked)), -1, dtype=np.int32)
    if tracked:
        tracked_tensor = torch.tensor(tracked, dtype=torch.long)
        for layer_idx, layer in enumerate(layers):
            for row_lo in range(0, seq_len, logit_chunk):
                row_hi = min(row_lo + logit_chunk, seq_len)
                logits = lens_logits(layer, row_lo, row_hi)
                rank_tensor[row_lo:row_hi, layer_idx] = (
                    _ranks_of(
                        logits,
                        tracked_tensor.to(logits.device),
                        chunk_size=logit_chunk,
                    )
                    .cpu()
                    .numpy()
                )
                del logits

    vocab_ids = (
        set(int(t) for t in np.unique(flat_ids)) | set(tracked) | set(context_token_ids)
    )
    vocab_fragment = {
        int(t): tokenizer.decode([int(t)], clean_up_tokenization_spaces=False)
        for t in vocab_ids
    }

    return SliceData(
        seq_len=seq_len,
        layers=layers,
        context_token_ids=context_token_ids,
        context_token_strs=context_token_strs,
        top_ids=top_ids,
        top_ranks=top_ranks,
        top_scores=top_scores,
        top_cos=top_cos,
        h_norm=h_norm,
        tracked_token_ids=tracked,
        rank_tensor=rank_tensor,
        vocab_fragment=vocab_fragment,
        vocab_size=vocab_size,
        pinned_token_ids=sorted(pinned_token_ids),
        ctx_offset=start,
    )


# --------------------------------------------------------------------------- #
# Page rendering
# --------------------------------------------------------------------------- #

PageMode = Literal["embed", "fetch"]


def _slice_meta(
    slice_data: SliceData,
    prompt: str,
    title: str,
    description: str,
    pinned_token_ids: set[int] | None,
    alt_token: dict[int, str] | None = None,
) -> dict:
    """Everything the page needs that isn't the per-cell ``(ctx, layer, token)``
    grid: context strings, layer list, vocab fragment, tracked/pinned IDs.

    ``alt_token`` optionally maps token IDs to an alternative display string
    (e.g. an English gloss for a non-Latin token); the page renders these as
    ``token (alt)`` wherever the token appears."""
    pinned = (pinned_token_ids or set()) & set(slice_data.tracked_token_ids)
    meta = {
        "title": title,
        "what": description,
        "prompt": prompt,
        "T": slice_data.seq_len,
        "layers": slice_data.layers,
        "top_n": slice_data.top_ids.shape[2],
        "ctx_strs": slice_data.context_token_strs,
        "tracked": slice_data.tracked_token_ids,
        "vocab": {str(k): v for k, v in slice_data.vocab_fragment.items()},
        "pinned": sorted(pinned),
        **({"vocab_size": slice_data.vocab_size} if slice_data.vocab_size else {}),
        **({"ctx_offset": slice_data.ctx_offset} if slice_data.ctx_offset else {}),
    }
    if alt_token:
        meta["alt_token"] = {
            str(tid): alt_token[tid]
            for tid in slice_data.vocab_fragment
            if tid in alt_token
        }
    return meta


def _slice_bin(slice_data: SliceData) -> bytes:
    """Top-K grid as gzip'd raw little-endian bytes: ``token_id<i4 || rank<i4``,
    each block ``[seq_len, n_layers, top_n]`` row-major."""
    return gzip.compress(
        slice_data.top_ids.astype("<i4").tobytes()
        + slice_data.top_ranks.astype("<i4").tobytes(),
        compresslevel=6,
    )


def write_slice_files(
    slice_data: SliceData,
    out_dir: str | Path,
    *,
    prompt: str,
    title: str,
    description: str,
    pinned_token_ids: set[int] | None = None,
    alt_token: dict[int, str] | None = None,
) -> None:
    """Write the sidecar files a ``mode="fetch"`` page reads: ``meta.json``,
    ``slice.bin``, and one ``ranks/{token_id}.bin`` (gzip'd ``[seq_len,
    n_layers]`` int32, row-major) per tracked token. ``pinned_token_ids``
    defaults to the set recorded on ``slice_data`` by :func:`compute_slice`."""
    if pinned_token_ids is None:
        pinned_token_ids = set(slice_data.pinned_token_ids)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _slice_meta(
        slice_data, prompt, title, description, pinned_token_ids, alt_token
    )
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    (out_dir / "slice.bin").write_bytes(_slice_bin(slice_data))
    ranks_dir = out_dir / "ranks"
    ranks_dir.mkdir(exist_ok=True)
    ranks = slice_data.rank_tensor.astype("<i4")
    for i, tid in enumerate(slice_data.tracked_token_ids):
        (ranks_dir / f"{tid}.bin").write_bytes(
            gzip.compress(ranks[:, :, i].tobytes(), compresslevel=6)
        )


def build_page(
    slice_data: SliceData,
    prompt: str,
    *,
    title: str,
    description: str,
    pinned_token_ids: set[int] | None = None,
    mode: PageMode = "embed",
    out_dir: str | Path | None = None,
    alt_token: dict[int, str] | None = None,
) -> tuple[str, int, int]:
    """Turn a :class:`SliceData` grid into the interactive HTML slice page.

    This is the rendering step behind the walkthrough's inline visualization:
    it embeds the grid, the tokenized prompt, and the page metadata into the
    HTML template, and hands the result back as a string. The page itself
    (d3 + a small JS app) renders the position × layer heatmap, hover
    tooltips with the per-layer readout, click-to-pin token chips, and rank
    charts — no Python needed after this call.

    The ``mode`` argument decides *where the data lives*:

    - ``"embed"`` (default): the data and d3.js are inlined into the HTML, so
      the result is one fully self-contained file, safe to display with
      :func:`notebook_iframe` or email around. Fine for short prompts; the
      payload grows with ``tracked * seq_len * n_layers``.
    - ``"fetch"``: the data is written as sidecar files (``meta.json``,
      ``slice.bin``, ``ranks/{tid}.bin``) under ``out_dir``, and the page
      fetches them over HTTP, lazily on pin. The HTML stays tiny even for
      very long prompts, at the cost of needing a static file server.

    Args:
        slice_data: The grid from :func:`compute_slice`.
        prompt: The raw prompt text (shown in the page header).
        title: Page heading (e.g. the experiment name).
        description: One-line explanation shown under the heading.
        pinned_token_ids: Tokens pinned when the page loads. Defaults to the
            set recorded on ``slice_data`` by :func:`compute_slice`.
        mode: Data delivery: ``"embed"`` (inline, self-contained) or
            ``"fetch"`` (sidecar files + lazy rank fetches; requires
            ``out_dir``).
        out_dir: Where to write sidecar files for ``"fetch"``.
        alt_token: Optional ``{token_id: gloss}`` map; the page renders
            ``token (gloss)`` whenever that token appears, so CJK vocab
            tokens can be shown with an English gloss.

    Returns:
        ``(html, raw_bytes, payload_bytes)`` — the page string, the
        uncompressed size of the grid/rank data, and the size of what is
        actually shipped to the browser (useful for deciding between embed
        and fetch modes).
    """
    if pinned_token_ids is None:
        pinned_token_ids = set(slice_data.pinned_token_ids)
    meta = _slice_meta(
        slice_data, prompt, title, description, pinned_token_ids, alt_token
    )
    bootstrap: dict
    raw_bytes = payload_bytes = 0

    if mode == "embed":
        # The fetch-mode files base64-encoded inline; the loader treats this
        # as a virtual filesystem and decodes ranks lazily on pin.
        ranks = slice_data.rank_tensor.astype("<i4")
        files = {"slice.bin": _slice_bin(slice_data)} | {
            f"ranks/{tid}.bin": gzip.compress(ranks[:, :, i].tobytes(), compresslevel=6)
            for i, tid in enumerate(slice_data.tracked_token_ids)
        }
        bootstrap = {
            "mode": "embed",
            "meta": meta,
            "files": {
                name: base64.b64encode(body).decode() for name, body in files.items()
            },
        }
        raw_bytes = slice_data.top_ids.nbytes * 2 + slice_data.rank_tensor.nbytes
        payload_bytes = sum(len(b) for b in files.values())

    elif mode == "fetch":
        if out_dir is None:
            raise ValueError("mode='fetch' requires out_dir")
        write_slice_files(
            slice_data,
            out_dir,
            prompt=prompt,
            title=title,
            description=description,
            pinned_token_ids=pinned_token_ids,
            alt_token=alt_token,
        )
        bootstrap = {"mode": "fetch"}
        payload_bytes = (Path(out_dir) / "slice.bin").stat().st_size

    else:
        raise ValueError(f"unknown mode {mode!r}")

    # ``</`` -> ``<\/`` so a vocab string can't close the <script> tag.
    bootstrap_json = json.dumps(bootstrap, ensure_ascii=False).replace("</", "<\\/")
    page = (
        _template(mode)
        .replace("__TITLE__", html.escape(title))
        .replace("__WHAT__", html.escape(description))
        .replace("__BOOTSTRAP__", bootstrap_json)
    )
    return page, raw_bytes, payload_bytes
