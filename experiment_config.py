"""Shared configuration for the checkpoint-sweep experiment.

Everything a run needs is centralized here so the README and the scripts
agree on defaults. Supported models are registered in :data:`MODELS`; pick
one with ``--model NAME`` (fit_checkpoints.py / plot.py) or by editing
``DEFAULT_MODEL``. Results, fitted lenses, and fitting checkpoints are
namespaced per model, so running one sweep never clobbers another's caches
or outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

EXP0_DIR = Path(__file__).resolve().parent

#: Model to run when none is passed via ``--model``.
DEFAULT_MODEL = "openeurollm-0.7b"


@dataclass(frozen=True)
class ModelSpec:
    """Everything that differs between checkpoint sweeps.

    Attributes:
        name: CLI key for ``--model``.
        model_id: HuggingFace repo id.
        steps: (training-step label, revision) pairs for the full sweep.
        quick_steps: short smoke subset (early / mid / late).
        tail_steps: dense late-training subset ([] to disable).
        layout_override: jlens layout key when auto-detection fails (Pythia's
            GPT-NeoX head rename); None -> auto-detect.
        workspace_fraction: (lo, hi) fraction of depth for the workspace band.
        tokenizer_id: repo to load the tokenizer from when the checkpoint
            repo itself has none on `main` (SmolLM3 checkpoints ship the
            tokenizer per branch only); None -> use ``model_id``.
        tokenizer_revision: branch to load the tokenizer from (repos like
            TrillionLabs ship tokenizer files per checkpoint branch only).
        local: True when checkpoints are local HF-format directories (e.g. the
            from-scratch flash-localization run); ``model_id`` is then the
            parent directory and each revision is a subdirectory name.
        notes: human-readable description (shown in ``--help`` / meta.json).
    """

    name: str
    model_id: str
    steps: list[tuple[int, str]]
    quick_steps: list[tuple[int, str]]
    tail_steps: list[tuple[int, str]]
    layout_override: str | None = None
    workspace_fraction: tuple[float, float] = (0.35, 0.90)
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    local: bool = False
    notes: str = ""


PYTHIA_TAIL_STEPS: list[tuple[int, str]] = [
    (step, f"step{step}") for step in range(65000, 143000, 5000)
]

#: Registry of supported checkpointed models.
MODELS: dict[str, ModelSpec] = {
    "pythia-160m": ModelSpec(
        name="pythia-160m",
        model_id="EleutherAI/pythia-160m",
        steps=[
            (0, "step0"),
            (1, "step1"),
            (2, "step2"),
            (4, "step4"),
            (8, "step8"),
            (16, "step16"),
            (32, "step32"),
            (64, "step64"),
            (128, "step128"),
            (256, "step256"),
            (512, "step512"),
            (1000, "step1000"),
            (2000, "step2000"),
            (4000, "step4000"),
            (8000, "step8000"),
            (16000, "step16000"),
            (32000, "step32000"),
            (64000, "step64000"),
            (143000, "step143000"),
        ],
        quick_steps=[
            (0, "step0"),
            (8, "step8"),
            (256, "step256"),
            (2000, "step2000"),
            (16000, "step16000"),
            (143000, "step143000"),
        ],
        tail_steps=PYTHIA_TAIL_STEPS,
        layout_override="gpt_neox",
        notes=(
            "EleutherAI 2023; 19 power-of-two checkpoints plus a dense tail; "
            "step0 is the official random-init control."
        ),
    ),
    "openeurollm-0.7b": ModelSpec(
        name="openeurollm-0.7b",
        model_id="openeurollm/datamix-0.7b-finewiki-100bt",
        steps=[
            (4000, "iter_0004000"),
            (8000, "iter_0008000"),
            (12000, "iter_0012000"),
            (16000, "iter_0016000"),
            (20000, "iter_0020000"),
            (24000, "iter_0024000"),
            (28000, "iter_0028000"),
            (32000, "iter_0032000"),
            (36000, "iter_0036000"),
            (40000, "iter_0040000"),
            (44000, "iter_0044000"),
            (47684, "main"),
        ],
        quick_steps=[
            (4000, "iter_0004000"),
            (16000, "iter_0016000"),
            (32000, "iter_0032000"),
            (47684, "main"),
        ],
        tail_steps=[],
        layout_override=None,
        notes=(
            "OpenEuroLLM 2025/26, Qwen3-based 0.7B; 12 checkpoints every "
            "4000 steps over a 100B-token run (final checkpoint on main)."
        ),
    ),
    "smollm3-3b": ModelSpec(
        name="smollm3-3b",
        model_id="HuggingFaceTB/SmolLM3-3B-checkpoints",
        steps=[
            (40000, "stage1-step-40000"),
            (720000, "stage1-step-720000"),
            (1400000, "stage1-step-1400000"),
            (2080000, "stage1-step-2080000"),
            (2760000, "stage1-step-2760000"),
            (3400000, "stage1-step-3400000"),
        ],
        quick_steps=[
            (40000, "stage1-step-40000"),
            (1400000, "stage1-step-1400000"),
            (2080000, "stage1-step-2080000"),
            (3400000, "stage1-step-3400000"),
        ],
        tail_steps=[],
        layout_override=None,
        tokenizer_id="HuggingFaceTB/SmolLM3-3B-Base",
        notes=(
            "HuggingFaceTB 2025, SmolLM3 3B (36 layers, untied); stage1 "
            "pretraining (0-3.45M steps, 8T tokens), sampled at 6 uniformly "
            "spaced checkpoints (~680k steps / ~1.6T tokens apart); each "
            "40k-step interval is 94.4B tokens."
        ),
    ),
    "tiny-flash-160m": ModelSpec(
        name="tiny-flash-160m",
        model_id=str(EXP0_DIR / "ckpts-local" / "tiny-flash-160m"),
        steps=[
            (t, f"ckpt-{t}")
            for t in (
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
            )
        ],
        quick_steps=[
            (0, "ckpt-0"),
            (5_000_000, "ckpt-5000000"),
            (20_000_000, "ckpt-20000000"),
            (100_000_000, "ckpt-100000000"),
        ],
        tail_steps=[],
        layout_override=None,
        tokenizer_id="gpt2",
        local=True,
        notes=(
            "From-scratch 125M GPT-2 trained on WikiText-103; dense early "
            "checkpoints (every 2.5-10M tokens) to locate the workspace "
            "flash in token space."
        ),
    ),
    "trillabs-7b": ModelSpec(
        name="trillabs-7b",
        model_id="trillionlabs/Tri-7B-Intermediate-Checkpoints",
        steps=[
            (120000, "0000120000"),
            (360000, "0000360000"),
            (600000, "0000600000"),
            (840000, "0000840000"),
            (1160000, "0001160000"),
        ],
        quick_steps=[
            (120000, "0000120000"),
            (600000, "0000600000"),
            (1160000, "0001160000"),
        ],
        tail_steps=[],
        layout_override=None,
        tokenizer_revision="0000120000",
        notes=(
            "TrillionLabs Tri-7B (2025, Llama, en/ko/ja); branches every "
            "80k steps (~160B tokens); sampled at 5 points over ~240B-2.3T "
            "tokens."
        ),
    ),
    "datamix-9b": ModelSpec(
        name="datamix-9b",
        model_id="openeurollm/datamix-9b-80-20",
        steps=[
            (10000, "iter_0010000"),
            (200000, "iter_0200000"),
            (400000, "iter_0400000"),
            (600000, "iter_0600000"),
            (800000, "iter_0800000"),
            (950000, "iter_0950000"),
        ],
        quick_steps=[
            (10000, "iter_0010000"),
            (400000, "iter_0400000"),
            (950000, "iter_0950000"),
        ],
        tail_steps=[],
        layout_override=None,
        notes=(
            "OpenEuroLLM datamix-9b-80-20 (2026, Llama, 32x4096, tied 262k "
            "vocab); branches every 10k steps; sampled at 6 points over the "
            "run."
        ),
    ),
    "olmo3-7b": ModelSpec(
        name="olmo3-7b",
        model_id="allenai/Olmo-3-1025-7B",
        steps=[
            (0, "stage1-step0"),
            (297000, "stage1-step297000"),
            (596000, "stage1-step596000"),
            (893000, "stage1-step893000"),
            (1193000, "stage1-step1193000"),
            (1413814, "stage1-step1413814"),
        ],
        quick_steps=[
            (0, "stage1-step0"),
            (596000, "stage1-step596000"),
            (1413814, "stage1-step1413814"),
        ],
        tail_steps=[],
        layout_override=None,
        notes=(
            "allenai OLMo-3-1025-7B (2025, olmo3, 32x4096, untied 100k "
            "vocab); stage1 branches every 1000 steps; sampled at 6 points "
            "including the stage1-step0 random-init control."
        ),
    ),
}


# ---------------------------------------------------------------------------
# Active model selection
# ---------------------------------------------------------------------------

_model: ModelSpec = MODELS[DEFAULT_MODEL]


def select_model(name: str | None = None) -> ModelSpec:
    """Set the active model (called by the CLI at startup)."""
    global _model
    key = (name or DEFAULT_MODEL).strip().lower()
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODELS)}")
    _model = MODELS[key]
    return _model


def current() -> ModelSpec:
    return _model


# ---------------------------------------------------------------------------
# Model-derived helpers
# ---------------------------------------------------------------------------


def model_id() -> str:
    return current().model_id


def model_slug() -> str:
    if current().local:
        return current().name
    return current().model_id.replace("/", "-")


def model_steps(spec: str) -> list[tuple[int, str]]:
    m = current()
    if spec == "full":
        return m.steps
    if spec == "quick":
        return m.quick_steps
    if spec == "tail":
        return m.tail_steps
    raise ValueError(f"unknown step set {spec!r}")


def layout_override() -> str | None:
    return current().layout_override


def tokenizer_id() -> str:
    return current().tokenizer_id or current().model_id


def tokenizer_revision() -> str | None:
    return current().tokenizer_revision


def workspace_layers(n_layers: int, spec: ModelSpec | None = None) -> list[int]:
    """Layer indices inside the workspace band (excludes the motor regime)."""
    lo_f, hi_f = (spec or current()).workspace_fraction
    lo = int(n_layers * lo_f)
    hi = int(n_layers * hi_f)
    return list(range(max(lo, 0), min(hi + 1, n_layers - 1)))


# --- Paths (scoped per model so sweeps never clobber each other) -------------

DATA_DIR = EXP0_DIR / "data"
FIT_PROMPTS_FILE = DATA_DIR / "fit_prompts.json"
EVAL_PROMPTS_FILE = DATA_DIR / "eval_prompts.json"


def lens_dir() -> Path:
    return EXP0_DIR / "lenses" / model_slug()


def ckpt_dir() -> Path:
    return EXP0_DIR / "ckpts" / model_slug()


def results_dir() -> Path:
    return EXP0_DIR / "results" / model_slug()


def curves_dir() -> Path:
    return results_dir() / "curves"


def plots_dir() -> Path:
    return results_dir() / "plots"


def metrics_csv() -> Path:
    return results_dir() / "metrics.csv"


def meta_json() -> Path:
    return results_dir() / "meta.json"


def make_dirs() -> None:
    for path in (
        lens_dir(),
        ckpt_dir(),
        DATA_DIR,
        results_dir(),
        curves_dir(),
        plots_dir(),
    ):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Shared experiment hyperparameters (model-independent)
# ---------------------------------------------------------------------------

# Lens fitting (matches the released-lens recipe): None -> jlens' default
# (the final layer) as the target.
TARGET_LAYER: int | None = None
MAX_SEQ_LEN: int = 128
SKIP_FIRST_N_POSITIONS: int = 16  # same attention-sink cutoff as jlens.fit
MIN_CHARS: int = 600

# Corpus sizes. The paper notes ~100 prompts gives a usable lens and quality
# saturates quickly; we trade a little quality for a sweep over checkpoints.
N_FIT_PROMPTS: int = 48
N_EVAL_PROMPTS: int = 16
QUICK_N_FIT_PROMPTS: int = 12
QUICK_N_EVAL_PROMPTS: int = 6

# Metrics.
AUTOCORR_DELTA: int = 1
CONTROL_VECTORS: int = 64  # random unit directions per layer for nulls
TOP_K_ENERGY: int = 25
SEED: int = 0

# Gradient-pursuit occupancy (article Fig. 30): sparse nonnegative
# reconstruction of the residual stream from K J-lens vectors, with a
# same-size dictionary of random unit directions as the control.
GP_K: int = 25              # max support size (paper: <= 25)
GP_POSITIONS: int = 48      # subsampled (position, layer) cells per layer
GP_TOL: float = 1e-6        # stop when no atom correlates above this
GP_NNLS_ITERS: int = 400    # projected-gradient iterations for support refit
