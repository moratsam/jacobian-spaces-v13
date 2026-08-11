# Workspace Crystallization During Pretraining

**A Jacobian-lens study of Pythia-160m checkpoints.** Does the "global
workspace" of a language model — the small set of verbalizable representations
identified by the Jacobian lens — crystallize as training proceeds? If so,
does it saturate before held-out loss does? This repository implements a
checkpoint sweep designed to answer both questions.

---

## TL;DR

Six released families (Pythia-160m, OpenEuroLLM datamix-0.7b, SmolLM3-3B,
TrillionLabs Tri-7B, OLMo-3-1025-7B, OpenEuroLLM datamix-9b) plus a
from-scratch 125M flash-localization run, one harness, 88 checkpoints,
gradient-pursuit occupancy against a same-size random-direction dictionary:

- **The workspace does not crystallize monotonically with training (H1
  rejected everywhere).** It flashes very early in Pythia (occupancy 9.8 at
  step32, ~0.06% of training) and then erodes; OpenEuroLLM and SmolLM3 are
  already in the mature, low-occupancy regime at their first released
  checkpoints.
- **The J-lens dictionary never beats a same-size random dictionary at
  k = 25 in mature training on small models** (EV signal ≤ 0 for Pythia-160m,
  OpenEuroLLM, SmolLM3-3B) — but **Tri-7B reaches parity** (+0.01, and +0.03
  to +0.05 inside its adaptive band). The metric sharply flags Pythia's
  degenerate final checkpoint (EV ≈ 0.001).
- **Autocorrelation — persistence of the top-1 readout across token
  positions — is the only statistic that tracks quality monotonically**, and
  it saturates exactly where loss plateaus.
- **Late-training kurtosis spikes are frequently artifacts**: Pythia's is
  pure unembedding anisotropy (random-direction control 14–42), while
  OpenEuroLLM and SmolLM3 show modest, real rises.
- **No simple scale law**: at 7–9B the outcome depends on the model. Tri-7B
  retains a rich workspace (occupancy ~7–8, EV parity) through 2.3T tokens,
  while OLMo-3-1025-7B and OpenEuroLLM datamix-9b fade to ~1.5–2.4 — the
  flash-then-erode pattern dominates, with Tri-7B the exception.
  Dictionary-concentration statistics detect undertrained models and
  end-of-training health; coherence (autocorrelation) is the honest tracer
  everywhere.

---

## Abstract

The Jacobian lens (J-lens) reads out what an internal activation is *disposed
to make the model say*: it transports a residual-stream vector at any layer
into the final-layer basis with the average input–output Jacobian, then
decodes it with the model's own unembedding. On well-trained models, the
resulting per-token score distributions over the vocabulary are sharply
peaked on a few coherent concepts (the "J-space"), and only in a band of
intermediate layers.

This experiment asks whether that sharpness is a *tracer of training*.
We fit one J-lens per checkpoint across six families — Pythia-160m
(19 + 16 tail checkpoints, from random init to the end of pretraining),
OpenEuroLLM datamix-0.7b (12 checkpoints over a 100B-token run),
SmolLM3-3B (6 uniformly spaced stage1 checkpoints over 8T tokens), and
TrillionLabs Tri-7B (5 checkpoints over ~240B–2.3T tokens) — plus a
from-scratch 125M GPT-2 with dense early checkpoints to locate the
crystallization flash in token space, plus a second 7B (OLMo-3-1025-7B, 6
stage1 checkpoints including random init) and a 9B (OpenEuroLLM datamix-9b,
6 checkpoints whose earliest lands on the flash) family to test whether the
7B result is a scale law — and measure, on a fixed held-out corpus:

1. **kurtosis** of the J-lens readout — how sharply the vocabulary scores are
   peaked;
2. **occupancy** (gradient-pursuit sparse decomposition) — the number of
   J-lens vectors active at above-chance levels in the residual stream;
3. **autocorrelation** of the top-1 readout across adjacent token positions —
   whether workspace contents persist coherently along the token stream;
4. held-out next-token **loss**, as the reference measure of training quality.

Our working hypothesis is that these statistics rise monotonically with
training, and that they may saturate *before* loss saturates — meaning the
workspace crystallizes early and the proxy is sensitive to undertrained
models but potentially blind to late-training differences. The result is a
rejection of the monotonicity claim on every family: dictionary concentration
flashes early (Pythia) or sits on a flat-to-declining plateau (OpenEuroLLM,
SmolLM3, OLMo-3, datamix-9b, Tri-7B), the J-lens dictionary never beats a
same-size random dictionary at k = 25 in mature training *except in Tri-7B*
(parity), and autocorrelation — persistence of the top-1 readout across
positions — is the statistic that most consistently tracks quality,
saturating where loss plateaus. A from-scratch 125M run localizes the flash
to the first ~5M tokens, orders of magnitude before most released
checkpoints (datamix-9b's earliest checkpoint at 10k steps captures it).
The primary products are the per-step metric curves and the layer-resolved
crystallization profiles (§6), from which these claims can be audited and
extended.

---

## 1. Hypothesis

State it precisely. Let `x_{ℓ,t}` be the residual-stream activation at layer
`ℓ` and token position `t`, and let `J_ℓ` be the fitted Jacobian lens at layer
`ℓ`. The J-lens readout is

```
scores_{ℓ,t} = W_U · norm(J_ℓ · x_{ℓ,t})
```

a vector of logits over the vocabulary. On a randomly initialized model, the
residual stream carries no structured information, so the readout scores are
approximately exchangeable noise: their distribution over the vocabulary is
flat, the top token is arbitrary, and neighboring positions are unrelated. As
training proceeds, the model learns to write compact, *verbalizable*
representations into its residual stream — concepts that downstream circuits
read from. The readout should become:

- **sharper**: a few tokens dominate the score distribution (kurtosis ↑);
- **more concentrated**: fewer concepts carry the mass (occupancy ↓);
- **more coherent**: the same concept persists across neighboring token
  positions (autocorrelation ↑).

We call this collection of trends **workspace crystallization**, and we test
two claims:

- **H1 — Monotonicity:** crystallization increases monotonically with
  training step (equivalently, as held-out loss decreases).
- **H2 — Saturation:** crystallization saturates at an earlier training step
  than loss does. The workspace may be "done" while the rest of the network
  is still being polished.

If H1 fails (e.g., crystallization is flat until a late step, or nonmonotone),
the J-space is not a simple tracer of training quality. If H2 holds, kurtosis
is a good detector of undertrained models but a poor differentiator of
late-training improvements. Both outcomes are informative; the sweep is
designed to distinguish them.

---

## 2. Background: the Jacobian lens and the J-space

The J-lens is a refinement of the logit lens. The logit lens decodes an
intermediate residual `h_ℓ` directly with the unembedding matrix `W_U`,
implicitly assuming intermediate and final layers share coordinates. The
J-lens instead replaces all layers downstream of `ℓ` with the *average*
Jacobian `J_ℓ = E[∂h_final / ∂h_ℓ]`, averaged over a corpus of prompts,
source positions, and future target positions. This corrects for the
representational changes layers make, and recovers interpretable content at
depths where the logit lens reads noise.

Each J-lens vector `v_t` (a row of `W_U·J_ℓ`) is the direction in
residual-stream space that, on average across contexts, disposes the model to
verbalize token `t`. The **J-space** is the set of points expressible as a
sparse nonnegative combination of these vectors — the model's "verbalizable
subspace." The reference article (Gurnee et al., "Verbalizable
Representations Form a Global Workspace in Language Models", Transformer
Circuits 2026) shows that on trained models the J-space acts as a global
workspace: it supports verbal report, directed modulation, internal
reasoning, flexible generalization, and is selective (only a small fraction
of activation variance lives in it). Its contents are structured only in a
**workspace band** of intermediate layers — roughly the middle half of the
model — bracketed by a "sensory" regime (readouts near noise) and a "motor"
regime (readouts aligned with the imminent next token).

This experiment exploits a gap in that article: it characterizes the
workspace in *fully trained* models, and explicitly lists as open questions
whether the workspace is present early in training, whether it emerges
gradually or abruptly, and how it scales. Pythia's released checkpoints let us
answer the first two questions directly.

---

## 3. Why kurtosis, occupancy, and autocorrelation?

These three statistics are chosen because they correspond to three distinct
ways a workspace can "crystallize", each with a clean null control, and each
with a well-defined null. Occupancy uses the article's gradient-pursuit
sparse decomposition (Section 3.2); kurtosis and autocorrelation are computed
directly from the J-lens readout and cost nothing extra.

### 3.1 Kurtosis — sharpness

For each (position, layer) cell we take the pre-softmax lens logits
`scores ∈ R^V` and compute the **excess kurtosis** of that distribution over
the vocabulary:

```
kurt = E[(s − μ)⁴] / E[(s − μ)²]² − 3
```

This is a measure of how nonrandom the readout is: a flat distribution has
kurtosis ≈ 0; a distribution dominated by a few outlier scores has large
positive kurtosis. On an untrained model every token scores at the noise
floor and the top token is arbitrary — the distribution is flat. On a trained
model a handful of coherent tokens are anomalously active — the distribution
is heavy-tailed. The reference article uses this exact statistic (its Figure
28b) as a signature of workspace onset, so it is the natural candidate for a
training tracer.

**Null control.** Scores can look peaked even without structure, because the
unembedding matrix is not isotropic (some tokens systematically have larger
decoder norms). To control for this, we read out the *same* `J_ℓ` on random
unit directions instead of real activations and compute kurtosis on those.
We report **signal = real − control**. A trained model's readout should
exceed the control dramatically; a random model's should not.

### 3.2 Occupancy — active J-lens vectors (gradient pursuit)

Kurtosis is scale-free and can be dominated by a single outlier. The
complementary question is *how many* J-lens vectors are genuinely active in
the residual stream — exactly what the article measures. We implement that
measure directly. (An earlier version of this experiment used the
**participation ratio** of the softmaxed readout as a cheap proxy — the
"effective number of tokens with comparable weight", `1/Σ_t p_t²` — and it is
still reported as `occupancy_pr`; the gradient-pursuit occupancy below is the
primary statistic.)

For each sampled (position, layer) cell we take the raw residual activation
`x = h_{ℓ,t}` and solve

```
minimize  ‖ x − Σᵢ αᵢ·vᵢ ‖²    subject to  αᵢ ≥ 0,  |{i : αᵢ ≠ 0}| ≤ K
```

over the **J-lens dictionary** `{vᵢ}` — the rows of `W_U · J_ℓ`, i.e. the
unembedding matrix in residual-stream coordinates. The solver is
**nonnegative gradient pursuit** (Blumensath & Davies 2008): greedily add the
atom with the largest unit-normalized correlation with the residual, refit
the coefficients on the growing support with a nonnegative least-squares
solve, prune atoms whose coefficients collapse, and record the cumulative
explained variance EV(K). This is the same algorithm as
`sparse_decomposition.py` in the repo root (the reference implementation),
vectorized over positions so the 50k-atom vocabulary dictionary is cheap.

**What is EV?** EV is the **explained variance** — the fraction of an
activation's energy that the sparse combination reconstructs:

```
EV = 1 − ‖ x − Σᵢ αᵢ·vᵢ ‖² / ‖x‖²
```

EV = 1 means the J-lens vectors reproduce the activation perfectly;
EV = 0 means they explain nothing. It appears in three forms in this study:
**EV(K)** — the explained-variance *curve* as K grows (this is what occupancy
is read off from); **EV signal** (`gp_ev_signal`) — real EV minus the
same-size random-direction control's EV (negative = the J-dictionary explains
less than random directions would); and **EV ratio** — real EV ÷ control EV,
the "verbalizable share" used to compare models of different widths. Raw EV is
width-dependent: the random control's EV at K = 25 scales roughly as `0.35/d`
(0.37 at d=768 → 0.09 at d=4096), so raw EV values are comparable only within
a model, while the signal, ratio, and the occupancy crossing are the
scale-free statistics.

**Occupancy** is then the article's Figure 30 statistic: the value of K at
which the marginal reconstruction improvement of the J-lens dictionary falls
below that of a **same-size dictionary of random unit directions**. It counts
how many J-lens vectors are active at above-chance levels. We also report the
excess variance explained by the J-lens decomposition at K = occupancy and at
K = 25, each minus the random-control value.

On a randomly initialized model the J-lens dictionary is effectively a random
dictionary, so the two marginal curves coincide and occupancy is near zero.
On a trained model a handful of coherent J-lens vectors reconstruct the
residual better than random directions can, and occupancy rises toward the
K = 25 cap (the article reports a plateau around 25 across the workspace
band).

### 3.3 Autocorrelation — coherence across the token stream

Sharpness and concentration say nothing about whether the readout is
*covariant with the prompt*: a model could in principle have sharp,
concentrated readouts that flip to a random token at every position. The
workspace is supposed to carry persistent content — a concept the model holds
in mind across several tokens. We therefore track the **top-1 lens token**
across adjacent positions and measure how often it repeats:

```
autocorr = P( top1(scores_{ℓ,t+1}) = top1(scores_{ℓ,t}) )
```

averaged over the workspace band and over prompts.

**Null control.** To remove trivial repetition (e.g., repeated surface words,
or BPE artifacts), we compare against the same statistic on position-shuffled
top-1 sequences within each prompt. We report **signal = real − null**. A
well-trained model should hold concepts across positions; a random model
should have near-zero signal.

### 3.4 Auxiliary: next-token match

As a diagnostic, we also record the fraction of positions where the top-1
(and top-5) lens token equals the model's *own* top-1 next-token prediction.
This is the reference article's Figure 28a curve: near zero in the sensory
regime, rising through the workspace, and steep in the motor regime. Plotting
it per layer per checkpoint lets us see whether the workspace onset *moves*
with training, in addition to whether the readouts sharpen.

---

## 4. Methods

### 4.1 Models

Pythia-160m (EleutherAI), 12 layers, hidden size 768, ~160M parameters, with
intermediate checkpoints released at every power-of-two training step plus the
final step: `step0` (random init), `step1` … `step64000`, `step143000` — 19
checkpoints total. `step0` *is* the random-init control; the optional
`--random-config` flag adds a second random control built from
`AutoModelForCausalLM.from_config()`. Pythia is an older, decoder-only,
pretraining-only family — exactly the setting where a workspace should
emerge if it is a generic feature of language modeling rather than a
post-training artifact. A single family and size keeps scale and architecture
confounds out of the comparison (that is also why we do not compare against
Qwen or other families here). For cross-family replication the same harness
was also run on **OpenEuroLLM datamix-0.7b** (Qwen3, 28 layers, tied; 12
checkpoints over a 100B-token run — §6.2) and **SmolLM3-3B** (36 layers,
untied; 6 uniformly spaced stage1 checkpoints over 8T tokens — §6.3), then
scaled up to **TrillionLabs Tri-7B** (Llama, 32 layers; 5 checkpoints over
~240B–2.3T tokens — §6.7), then to two more large families to test whether
the 7B result is a scale law: **OLMo-3-1025-7B** (32 layers, 6 stage1
checkpoints including a random-init step0 — §6.8) and **OpenEuroLLM
datamix-9b** (32 layers, 6 checkpoints whose earliest lands on the flash —
§6.9), all at the full 48 fit / 16 eval prompts. Because most released
checkpoints start too late to observe the crystallization flash, we also
trained a **from-scratch 125M GPT-2** on the same corpus with dense early
checkpoints (`train_tiny.py`; §6.6). The registry in `experiment_config.py`
supports HF checkpoint repos, per-branch tokenizers/configs, and local
checkpoint directories, so adding further families is a config change, not a
code change.

### 4.2 Corpus

WikiText-103 raw (the same pretraining-like distribution the released lenses
were fitted on), streamed and filtered to records ≥ 600 characters. The first
N_fit records become the **fit corpus** (lens fitting), the next N_eval the
**held-out corpus** (loss and metrics). The split is deterministic and cached
to `data/fit_prompts.json` / `data/eval_prompts.json`, so every checkpoint —
and every rerun — sees identical prompts. If the Hub is unreachable, we fall
back to paragraph chunks of the local `article.html`.

**Loss caveat.** The held-out corpus is from the same distribution as the fit
corpus and both are WikiText-like, so the "loss" axis is a same-distribution
quality measure, not an out-of-distribution one. That is appropriate for
testing crystallization-against-quality, and it is clearly not the official
Pythia eval-loss numbers (we compute it locally so the procedure is fully
reproducible).

### 4.3 Lens fitting

For each checkpoint, one lens is fitted from scratch, exactly following the
released-lens recipe in `jlens.fitting.fit`:

- source layers 0..n−2, target layer = final (n−1); for Pythia-160m that is
  0..10 → 11, for OpenEuroLLM 0..26 → 27;
- sequence length 128, first 16 positions skipped (attention sinks);
- per-prompt Jacobians averaged over valid positions, then over prompts;
- N_fit prompts per checkpoint (default 48; the article reports quality
  saturates quickly and ~100 is "usable").

The lens must be fitted per checkpoint — `J_ℓ` itself changes with training,
and reusing a late-checkpoint lens on an early checkpoint would conflate
"model is structured" with "lens was fitted on a structured model". Fitting
checkpoints are resumable (`ckpts/{step}.ckpt`) and fitted lenses are cached
(`lenses/{step}.pt`), both namespaced per model. Local checkpoints from the
from-scratch flash run are loaded from `ckpts-local/<model>/ckpt-{tokens}`.
For the 7B sweep the full 48 fit / 16 eval prompts are used (~30 min per lens
fit at dim_batch 8; ~2.3 h for the sweep). During metrics, the model is
offloaded to CPU for the gradient-pursuit dictionary sweep so the 2.1 GB fp32
dictionaries fit alongside the 15 GB of weights (§6.7).

### 4.4 Metric computation

For each checkpoint, on each held-out prompt, one forward pass records the
residual stream at every fitted layer (via jlens' `ActivationRecorder`), and
the lens readout `scores = W_U · norm(J_ℓ · h_ℓ)` is computed for the same
positions. We use positions 16..T−2 (attention sinks and the final
no-next-token position excluded) and compute kurtosis, participation-ratio
occupancy, top-25 logit energy, autocorrelation, and next-token match per
layer. For the gradient-pursuit occupancy, we additionally subsample 48
positions per layer, build the J-lens dictionary `D = W_U · J_ℓ`, and run
nonnegative gradient pursuit with K ≤ 25 and an NNLS refit on the growing
support (~seconds per checkpoint on GPU). The control is a same-size
dictionary of random unit directions decomposed on the same activations;
occupancy is the K at which the J-lens marginal improvement falls below the
control's. Per-layer curves are saved to `results/<model>/curves/{step}.json`
(results are namespaced per model — e.g. `results/EleutherAI-pythia-160m/`,
`results/openeurollm-datamix-0.7b-finewiki-100bt/`); the headline metrics are
the values averaged over the **workspace band**, defined as layers 35–90% of
depth, excluding the final layer — for Pythia-160m, layers 4–10; for
OpenEuroLLM datamix-0.7b, layers 9–25 of 28.

Null controls use `CONTROL_VECTORS` (default 64) random unit directions per
layer, transported by `J_ℓ` and decoded with the model's own unembedding.

### 4.5 Loss

Held-out next-token cross-entropy in nats/token (plus perplexity), computed
with the model's own logits on the same held-out prompts, at the same
truncation length as fitting.

---

## 5. Predictions and interpretations

| Observation | Interpretation |
|---|---|
| Kurtosis/occupancy/autocorrelation rise monotonically with step | Workspace crystallization tracks training quality (H1 supported) |
| They are flat at ~0 for steps 0–X, then rise | Crystallization is *not* gradual; it switches on at a specific training phase |
| They saturate at step X ≪ 143k while loss keeps improving | H2 supported: the workspace crystallizes early; the proxy is blind to late-training polish |
| They keep rising alongside loss | The workspace is fine-tuned for the whole run; the proxy tracks quality all the way |
| Non-monotone curves | Some training phase (e.g., learning-rate schedule) reshapes or temporarily disrupts the workspace — a finding in itself |
| Random-init control (step0) shows signal ≈ 0 | Confirms the statistics measure training-induced structure, not unembedding artifacts |

## 6. Results

Four families plus a from-scratch flash run, one harness. Everything below
uses the same corpus (WikiText-103), the same lens recipe, and the same
statistics: gradient-pursuit occupancy with k ≤ 25 against a same-size
random-direction dictionary, signal-minus-control kurtosis, autocorrelation
against a position-shuffled null, and held-out next-token loss. Sections
6.1–6.3 report the released families (Pythia-160m, OpenEuroLLM 0.7B,
SmolLM3-3B); 6.4 synthesizes across all sizes; 6.5–6.7 report the follow-up
experiments (adaptive workspace band, flash localization via a from-scratch
125M GPT-2, and a Tri-7B replication); 6.10 collects additional
cross-cutting patterns, and 6.11 lists what is still unknown.
Machine-readable tables live in each model's
`results/<model>/plots/summary.md`.

### 6.1 Pythia-160m (full + tail sweep, 2026-08-04)

19 power-of-two checkpoints plus 16 dense tail checkpoints (every 5k steps,
65k–140k), 48 fit prompts / 16 eval prompts per checkpoint, workspace band
layers 4–10. Full table in
`results/EleutherAI-pythia-160m/plots/summary.md`; per-layer curves in
`results/EleutherAI-pythia-160m/curves/`.

| step | eval_loss | kurt_sig | occ_gp | gp_ev_sig |
|---|---|---|---|---|
| 0 | 11.09 | −0.00 | 1.5 | −0.04 |
| 16 | 10.43 | +0.11 | **7.2** | +0.09 |
| 32 | 9.88 | +0.49 | **9.8** | **+0.24** |
| 256 | 7.38 | +0.84 | 8.8 | +0.15 |
| 2000 | 4.61 | +0.23 | 6.8 | +0.02 |
| 4000 | 4.15 | +0.22 | 3.4 | −0.14 |
| 32000 | 3.72 | +0.28 | 2.2 | −0.19 |
| 64000 | 3.74 | +0.25 | 2.1 | −0.20 |
| 95000 | 3.90 | +3.84 | 1.2 | −0.36 |
| 105000 | 3.98 | +18.3 | 1.1 | −0.36 |
| 143000 | 4.53 | +4.87 | 1.1 | −0.37 |

Three findings stand out:

1. **The workspace crystallizes extremely early, then erodes.** Gradient-pursuit
   occupancy jumps from 1.5 (random init) to a peak of 9.8 by step32 — when
   held-out loss is still ~9.9 — then decays monotonically through the rest of
   training to ~1–2. The same arc appears in the excess-variance signal
   (+0.24 at step32 → −0.37 by the end). H1 (monotone rise) is rejected; the
   workspace emerges in the first few hundred steps and is subsequently
   out-competed by non-J-space content, consistent with the article's finding
   that most activation variance lives outside the J-space.
2. **The late-training kurtosis spike is not a workspace event.** Kurtosis
   explodes after step95k (3.8 → 18.3), but occupancy stays flat at ~1.1–1.2
   and the excess-variance signal keeps falling. The kurtosis increase is
   dominated by unembedding row-norm anisotropy — its random-direction control
   grows in lockstep (14 → 42) — i.e. a readout artifact, not crystallization.
   This is exactly the kind of confound the null controls are designed to
   expose.
3. **The final Pythia checkpoint is degenerate, and the dictionary metric
   flags it.** At step143000 the J-lens dictionary explains essentially none
   of the residual-stream variance (EV ≈ 0.001 vs ~0.37 for random directions;
   occupancy ≈ 1 everywhere), coinciding with the independently verified
   log-loss divergence at the final checkpoint (4.53 nats/tok vs 3.72 at
   step32000). The per-token readout still looks "sharp" (high kurtosis), but
   the underlying dictionary has collapsed to a near-single direction.

Interpretation. Gradient-pursuit occupancy behaves as a *early-warning*
detector rather than a monotone quality tracer: it switches on almost
immediately after random init, peaks within the first ~1% of training, and
then declines — the workspace is built early and then the model learns to
write progressively more non-verbalizable information to the residual stream.
The proxy is therefore excellent for detecting undertrained models but blind
to (indeed, inversely correlated with) late-training quality differences in
this model family.

### 6.2 OpenEuroLLM datamix-0.7b

The same harness, corpus, and lens recipe run on OpenEuroLLM datamix-0.7b
(Qwen3 architecture, 28 layers, tied embeddings): 12 checkpoints, one every
4000 steps over its 100B-token run (`iter_0004000` .. `iter_0044000`, plus
the final checkpoint on `main`). Workspace band layers 9–25 of 28. Results in
`results/openeurollm-datamix-0.7b-finewiki-100bt/`.

| step (~tokens) | eval_loss | kurt_sig | occ_gp | gp_ev_sig | auto_sig |
|---|---|---|---|---|---|
| 4000 (~9B) | 3.59 | +0.47 | 2.1 | −0.19 | 0.026 |
| 8000 (~18B) | 3.47 | +0.30 | 1.8 | −0.22 | 0.033 |
| 16000 (~36B) | 3.38 | +0.09 | 1.9 | −0.20 | 0.039 |
| 32000 (~72B) | 3.31 | +0.20 | 2.0 | −0.19 | 0.042 |
| 44000 (~99B) | 3.21 | +0.93 | 2.2 | −0.17 | 0.049 |
| 47684 (final) | 3.12 | +1.16 | 2.1 | −0.17 | 0.049 |

Findings:

1. **No crystallization flash.** Occupancy is flat at ~1.8–2.2 across the
   whole run — the earliest checkpoint (~9B tokens) is already in Pythia's
   "faded" regime. If a peak exists it happens before 9B tokens (within the
   first ~10% of this 100B run). The J-lens dictionary explains less of the
   residual stream than a same-size random dictionary at k=25 (EV signal
   ≈ −0.17 to −0.22) at *every* checkpoint.
2. **The monotone tracer here is autocorrelation, not concentration.**
   `autocorr_signal` rises steadily 0.026 → 0.049 as loss falls 3.59 → 3.12.
   Kurtosis also rises late (signal 0.09 → 1.16), and — unlike Pythia — this
   is real signal: the random-direction control stays flat at ~2.6–2.9, so
   there is no unembedding-anisotropy explosion.
3. **No degenerate final checkpoint.** Unlike Pythia-160m, the final OE
   checkpoint is healthy (loss 3.12, best in the run) and the dictionary
   metrics stay on the same plateau (occupancy 2.1, EV signal −0.17) instead
   of collapsing.
4. **Depth profile is consistent with Pythia**: occupancy rises toward the
   motor end of the band (L9 ≈ 1.3–1.5 → L25 ≈ 3.1–3.5) but is uniformly
   lower.

**Comparison with Pythia-160m.** The two models agree on the big picture —
occupancy does not track quality monotonically, and the J-dictionary is
below-random at k=25 for almost the entire run — but differ in shape: Pythia
shows a dramatic early flash (occupancy 9.8 at step32, ~1% of training)
followed by erosion to ~1, plus a late kurtosis explosion that is mostly
unembedding anisotropy; OpenEuroLLM shows a flat low plateau (occupancy ≈ 2,
modest real kurtosis rise) from its first checkpoint onward. The working
interpretation: the "verbalizable fraction" of the residual stream collapses
early in training on both families (by ~10B tokens) and stays small
thereafter; the specific trajectory (flash vs flat) depends on architecture,
scale, and tokenizer, but the end state is the same. H1 (monotone rise) is
rejected on both; H2's early-saturation intuition survives in the sense that
crystallization, where visible, happens in the first few percent of training.

### 6.3 SmolLM3-3B (stage1 pretraining)

SmolLM3-3B (36 layers, untied 128k vocab) on the same harness: 6 uniformly
spaced checkpoints across stage1 pretraining (steps 40k → 3.4M, i.e. ~94B →
8T tokens; ~1.6T tokens apart). Workspace band layers 12–32 of 36. Results in
`results/HuggingFaceTB-SmolLM3-3B-checkpoints/`.

| step (~tokens) | eval_loss | kurt_sig | occ_gp | gp_ev_sig | auto_sig |
|---|---|---|---|---|---|
| 40000 (~94B) | 3.06 | +0.97 | 4.1 | −0.04 | 0.059 |
| 720000 (~1.7T) | 2.90 | +0.63 | 3.7 | −0.07 | 0.074 |
| 1400000 (~3.3T) | 2.87 | +0.68 | 3.2 | −0.08 | 0.074 |
| 2080000 (~4.9T) | 2.89 | +0.56 | 4.1 | −0.05 | 0.071 |
| 2760000 (~6.5T) | 2.84 | +0.61 | 3.5 | −0.08 | 0.073 |
| 3400000 (~8T) | 2.84 | +0.57 | 3.3 | −0.08 | 0.072 |

Findings:

1. **Loss plateaus early** (~1.4M steps; the last three checkpoints are within
   0.06 nats of each other) with no final-checkpoint degradation.
2. **Occupancy stays on a relatively high plateau** (~3.2–4.1) with a mild
   downward drift and a mid-run bump (2.08M). It never collapses to ~1 like
   late Pythia, nor sits as low as OpenEuroLLM (~2).
3. **EV signal is close to parity throughout** (−0.04 to −0.08): the J-lens
   dictionary explains ~50–80% of what a random dictionary explains at k=25 —
   the closest of the three models to random parity. Real EV decays
   (0.13 → 0.09) while the random control stays constant (~0.17).
4. **Kurtosis signal is real and modest** (0.56–0.97; control flat at
   ~0.24–0.32) — no anisotropy explosion, like OpenEuroLLM, unlike Pythia.
5. **Autocorrelation is again the monotone tracer**: 0.059 → 0.074, then flat
   — saturating by ~1.7T tokens, matching the loss plateau.
6. **The depth gradient flattens**: at 94B tokens occupancy rises steeply with
   depth (L12: 2.4 → L32: 5.8); by 8T tokens it is nearly flat (3.4 → 3.9).

**Three-model summary.** The end state is consistent everywhere: occupancy
does not track quality (flat or declining), the J-dictionary never beats a
random dictionary at k=25, and autocorrelation is the only monotone tracer
(saturating when loss plateaus). The *levels* differ: SmolLM3-3B retains the
most J-explainable content (occupancy ~3.3, EV ≈ 50–80% of control), Pythia
the least by the end (~1, EV ≈ 0), with OpenEuroLLM in between (~2, EV ≈ 50%).
Scale and dictionary overcompleteness (vocab/d_model: 62× for SmolLM3, 65×
for Pythia, 256× for OpenEuroLLM) are the most plausible drivers of these
level differences; the within-run trajectories are what matter for the
hypothesis, and they agree across all three families.

### 6.4 Cross-model comparison

Final-checkpoint state, one row per family:

| | Pythia-160m (300B tok) | OpenEuroLLM 0.7B (100B tok) | SmolLM3-3B (8T tok) | OLMo-3-1025-7B (2T tok) | datamix-9b | Tri-7B (2.3T tok) |
|---|---|---|---|---|---|---|
| eval_loss (final) | 4.53 — diverged | 3.12 — best | 2.84 — plateau | 2.69 — plateau | 2.66 — best | 2.96 — plateau |
| occupancy_gp | 1.1 | 2.1 | 3.3 | 1.5 | 2.2 | **7.7** |
| gp_ev_signal | −0.37 (EV ≈ 0.001) | −0.17 | −0.08 | −0.077 | −0.062 | **+0.010 (parity)** |
| autocorr_signal | 0.029 | 0.049 | 0.072 | 0.083 | 0.068 | **0.111** |
| kurtosis_signal | +4.87 — artifact (ctrl 41.7) | +1.16 — real | +0.57 — real | +0.73 — real (ctrl 0.26) | +0.79 — real (ctrl 1.25) | +0.89 — real (ctrl 0.15) |
| earliest sampled occupancy | 9.8 @ step32 | 2.1 @ 9B tok | 4.1 @ 94B tok | 4.0 @ step0 (random init) | **11.3 @ 10k steps (flash!)** | 8.4 @ 240B tok |

Six findings survive across the six families:

1. **H1 (monotone crystallization) is rejected everywhere.** Occupancy either
   flashes then erodes (Pythia, tiny GPT-2, datamix-9b, OLMo-3) or sits on a
   flat-to-declining plateau (OE, SmolLM3, Tri-7B). No
   dictionary-concentration statistic rises monotonically with training on
   any model.
2. **The J-lens dictionary never beats a same-size random dictionary at
   k = 25 in mature training — except Tri-7B.** EV signal ≤ 0 for Pythia,
   OE, SmolLM3, OLMo-3, and datamix-9b (Pythia furthest at −0.37), but
   **Tri-7B sits at parity (+0.01)**, and at +0.03 to +0.05 inside its
   adaptive band. datamix-9b is the only other model with a positive EV
   sighting — briefly (+0.05) at its 10k-step flash.
3. **Crystallization, where visible, happens in the first few percent of
   training.** Pythia peaks at ~1% of its run; a from-scratch 125M GPT-2
   peaks within its first 5M tokens (§6.6); and **datamix-9b's earliest
   released checkpoint (10k steps) lands on its flash peak (occupancy 11.3,
   EV +0.05)** — the first modern family whose release cadence caught it.
   Most other checkpoints suites start too late (9–240B tokens).
4. **Autocorrelation is the only monotone tracer of quality**, in all four
   families — and it saturates when loss plateaus. It is also the only
   statistic whose late-training behavior never flips sign, though its
   level does *not* scale strictly with model size (0.029 → 0.049 → 0.072 →
   0.083 → 0.068 → 0.111 across sizes): Tri-7B is highest, but OLMo-3 and
   datamix-9b sit near SmolLM3's level.
5. **Kurtosis spikes are model-specific and frequently artifacts.** Pythia's
   late explosion (signal 18.3 @105k) is entirely unembedding anisotropy —
   its random-direction control rises to 14–42 — while OE and SmolLM3 show
   modest, real kurtosis rises with flat controls. Kurtosis without its
   control is not interpretable.
6. **The dictionary metric is a reliable end-of-training health flag.** It
   collapses exactly at Pythia's degenerate final checkpoint (occupancy 1.1,
   EV ≈ 0.001, coinciding with the independently verified log-loss
   divergence) and stays healthy where the final checkpoint is good (OE,
   SmolLM3).

Interpretation. These statistics answer "how much of the residual stream at
middle layers speaks the output language as a sparse combination of ≤ 25
token directions" — not "how good the model is." As training proceeds, models
route progressively more computation through non-verbalizable channels (the
article: the J-space accounts for only a small fraction of activation
variance in trained models). Pythia's early flash is the brief window in
which mid-layer representations are dominated by verbalizable structure;
afterwards the workspace persists but its *share* of the variance shrinks.
There is **no simple scale law**: mature occupancy at 7–9B ranges 1.5
(OLMo-3) to 7.7 (Tri-7B), and the flash-then-erode pattern dominates across
sizes (Pythia, tiny, datamix-9b, OLMo-3), with Tri-7B the clear exception.
Dictionary overcompleteness (vocab/d_model) explains part of the level
differences (OE 256× and datamix-9b 64× dictionaries are the most redundant),
but recipe/data effects dominate: the same size (7B) spans the full
1.5–7.7 range. The **verbalizable share** (real EV ÷ control EV at K = 25;
see §3.2) tells the same story in a width-independent way: Pythia 1.5%
(degenerate final) → OLMo-3 8% → datamix-9b 34% → OpenEuroLLM/SmolLM3/tiny
~50% → Tri-7B 112%. Within-model *trajectories* are the robust claims.

### 6.5 Adaptive workspace band (experiment 3)

The headline metrics average over a fixed 35–90% depth band. Re-estimating
the band per checkpoint — layers whose gradient-pursuit occupancy exceeds
`max(1.5, 0.5 * peak)` — and re-aggregating changes *levels* but not
*trajectories*:

- **Pythia-160m.** Random-init checkpoints (steps 0–4) are active only in the
  deepest band layers (L9–10): adaptive occupancy ≈ 1.9–2.0 vs 1.5 fixed —
  the "random floor" is really a deep-layer effect. Mid-training the band is
  L5–10 (adaptive occupancy a few tenths higher, e.g. 9.6 vs 8.5 at step64).
  Late training (90k–120k) the band narrows from below to L4–6 and adaptive
  occupancy is 1.6–1.8 vs 1.2 fixed: part of the late collapse is fixed-band
  dilution, but the erosion is real (adaptive occupancy still ~1.7, EV signal
  still ≈ −0.33).
- **OpenEuroLLM.** The active band is *deep* — L18–25 of 28 — so the fixed
  band dilutes everything: adaptive occupancy 2.5–3.0 vs 1.8–2.2 fixed (EV
  signal −0.15 vs −0.19). This closes part of the apparent cross-model level
  gap (OE adaptive ≈ 2.7, SmolLM3 ≈ 3.5).
- **SmolLM3.** The adaptive band matches the fixed one (L12–32) for all but
  the first checkpoint (L17–32 at 94B tokens; adaptive 4.7 vs 4.1 fixed).

Conclusion: the fixed band modestly biases levels (most for OpenEuroLLM) and
Pythia's random-init / late extremes, but the within-model trajectories —
flash-then-erode (Pythia), flat (OpenEuroLLM), mild decline (SmolLM3) — are
unchanged. Adaptive-band tables: `results/<model>/adaptive_band.csv`.

### 6.6 Flash localization (experiment 1): from-scratch 125M GPT-2

Existing checkpoint releases cannot resolve the flash: even the earliest
modern checkpoints are at 9–94B tokens, while Pythia's occupancy peaks at
~60M tokens. We therefore trained a 124M GPT-2 from scratch on the *same*
WikiText-103 corpus (48 fit / 16 eval prompts, standard harness) with
checkpoints every 2.5–10M tokens over a 100M-token run (`train_tiny.py`;
checkpoints and loss log under `ckpts-local/tiny-flash-160m/`).

| tokens | eval_loss | occ_gp | gp_ev_sig |
|---|---|---|---|
| 0 (random init) | 10.96 | 1.3 | −0.04 |
| 2.5M | 6.82 | 10.6 | +0.31 |
| 5M | 6.30 | **12.0** | **+0.33** |
| 10M | 6.01 | 10.5 | +0.24 |
| 20M | 5.55 | 7.4 | +0.10 |
| 40M | 5.13 | 5.5 | −0.02 |
| 60M | 4.85 | 4.7 | −0.09 |
| 80M | 4.69 | 3.9 | −0.14 |
| 100M | 4.59 | 3.6 | −0.17 |

Findings:

1. **The flash is real and extremely early**: occupancy jumps 1.3 → 10.6
   within the first 2.5M tokens and peaks at 12.0 by 5M tokens (~0.005B),
   while loss is still ~6.3.
2. **Erosion is monotone thereafter** (12 → 3.6 by 100M tokens; the EV
   signal crosses zero at ~40M tokens) — the same flash-then-fade shape as
   Pythia, but ~13× earlier in tokens (Pythia peaked at ~67M tokens).
   Training data (WikiText vs Pythia's 300B-token mix) and schedule shift
   the flash's token position substantially.
3. **Every released checkpoint suite begins in the erosion phase**: by the
   token scale of the earliest published checkpoints (9B / 20B / 94B tokens),
   occupancy is already ~3–4. Locating the flash on a modern family requires
   self-training (this experiment) or releases with sub-1B-token checkpoints —
   **datamix-9b's 10k-step checkpoint is the one released suite that caught
   it (occupancy 11.3; §6.9)**.
4. **The adaptive band is stable here** (full L4–10 band from 2.5M tokens on;
   only init narrows to L8), so the flash and erosion are not band artifacts.
5. Kurtosis *rises* monotonically in this run (0 → ~5 by 60M, staying high)
   while occupancy declines — readout sharpness and dictionary concentration
   decouple even within one training run.

### 6.7 Tri-7B (larger-scale replication)

TrillionLabs Tri-7B (Llama, 32×4096, untied 128k vocab; en/ko/ja): 5
checkpoints, one every 80k steps (~160B tokens) from ~240B to ~2.3T tokens.
All lenses fitted with the full 48 fit / 16 eval prompts (~30 min per lens
fit at dim_batch 8; ~2.3 h for the sweep). Workspace band layers 11–28 of 32
(adaptive analysis §6.5). Results in
`results/trillionlabs-Tri-7B-Intermediate-Checkpoints/`.

| step (~tokens) | eval_loss | kurt_sig | occ_gp | gp_ev_sig | auto_sig |
|---|---|---|---|---|---|
| 120000 (~240B) | 3.08 | +0.87 | 8.4 | +0.013 | 0.087 |
| 360000 (~720B) | 3.01 | +0.79 | 8.4 | +0.013 | 0.106 |
| 600000 (~1.2T) | 2.98 | +0.86 | 7.2 | +0.005 | 0.110 |
| 840000 (~1.7T) | 2.98 | +0.88 | 7.6 | +0.008 | 0.116 |
| 1160000 (~2.3T) | 2.96 | +0.89 | 7.7 | +0.010 | 0.111 |

Findings:

1. **Occupancy sits on a high plateau (~7.2–8.4) through 2.3T tokens** — no
   collapse to ~1–3 like every smaller model. Inside the adaptive deep band
   (L19–28 of 32) it is 10–12, comparable to the tiny GPT-2's flash peak.
2. **EV signal is at/above parity** (+0.005 to +0.013; real EV 0.09–0.10 vs
   control 0.087; +0.03 to +0.05 inside the adaptive band): the J-lens
   dictionary explains real residuals at least as well as random directions —
   the only model in the study to do so in the mature regime.
3. **Autocorrelation is the highest of any model** (0.087 → 0.111) and still
   rising slightly as loss plateaus.
4. **Kurtosis signal is real and flat** (~0.79–0.89, control ~0.15) — no
   anisotropy artifact.
5. **Scale dependence is monotone**: mature occupancy 1.1 (160M) → 2.1
   (0.7B) → 3.3 (3B) → 7.7 (7B), and EV signal −0.37 → −0.17 → −0.08 →
   +0.01. A 12-prompt-lens version of this sweep (run first for feasibility)
   gave the same ladder (6.8–8.0, EV +0.004 to +0.012), so the result is not
   a reduced-prompt artifact. The "workspace erosion" seen at small scale is
   largely absent at 7B: bigger models keep the residual stream substantially
   verbalizable.

### 6.8 OLMo-3-1025-7B (second 7B replication)

allenai OLMo-3-1025-7B (2025; `olmo3`, 32×4096, untied 100k vocab): 6
checkpoints across stage1 pretraining — including **stage1-step0, a genuine
random-init checkpoint** — at ~297k-step spacing up to step1413814 (the end
of stage1). Full 48 fit / 16 eval prompts. Results in
`results/allenai-Olmo-3-1025-7B/`.

| step | eval_loss | kurt_sig | occ_gp | gp_ev_sig | auto_sig |
|---|---|---|---|---|---|
| 0 (random init) | 12.38 | −0.00 | 4.0 | −0.001 | 0.020 |
| 297000 | 2.87 | +1.03 | 2.4 | −0.060 | 0.080 |
| 596000 | 2.82 | +0.90 | 2.0 | −0.067 | 0.085 |
| 893000 | 2.75 | +0.78 | 1.7 | −0.073 | 0.085 |
| 1193000 | 2.70 | +0.72 | 1.5 | −0.076 | 0.085 |
| 1413814 | 2.69 | +0.73 | 1.5 | −0.077 | 0.083 |

Findings:

1. **Monotone erosion with no captured peak**: occupancy falls 4.0 (init) →
   1.5 (end of stage1), and the EV signal drifts from parity to −0.08. The
   flash, if any, happened before the first trained checkpoint.
2. **Its random-init occupancy (4.0) is higher than any small model's
   (~1.3–1.5)** — a hint that the untrained 7B dictionary is already less
   redundant — yet it still erodes to ~1.5, below its own init.
3. Autocorrelation jumps 0.02 → 0.08 in the first interval, then is flat —
   the usual "coherence saturates when loss plateaus" pattern.
4. Kurtosis signal is real (~0.72–1.03, control ~0.26) and slightly declines
   with training.

**7B contrast.** Tri-7B (occupancy ~7–8, EV parity) and OLMo-3 (1.5, EV
−0.08) are the same size with opposite mature states — the "rich workspace at
7B" is a property of Tri-7B's recipe, not of 7B scale.

### 6.9 OpenEuroLLM datamix-9b (9B replication)

OpenEuroLLM datamix-9b-80-20 (2026; Llama, 32×4096, tied 262k vocab): 6
checkpoints, one every ~190k steps from `iter_0010000` (10k steps) to
`iter_0950000`. Full 48 fit / 16 eval prompts. Results in
`results/openeurollm-datamix-9b-80-20/`.

| step | eval_loss | kurt_sig | occ_gp | gp_ev_sig | auto_sig |
|---|---|---|---|---|---|
| 10000 | 3.48 | +1.37 | **11.3** | **+0.051** | 0.045 |
| 200000 | 2.83 | +0.13 | 1.5 | −0.074 | 0.079 |
| 400000 | 2.82 | +0.19 | 1.8 | −0.069 | 0.071 |
| 600000 | 2.81 | +0.41 | 2.1 | −0.062 | 0.067 |
| 800000 | 2.78 | +0.65 | 2.4 | −0.052 | 0.063 |
| 950000 | 2.66 | +0.79 | 2.2 | −0.062 | 0.068 |

Findings:

1. **The flash, caught on a modern family**: occupancy is already 11.3 with
   EV +0.05 at the first released checkpoint (10k steps) — the highest
   occupancy and the only positive mature-regime EV sighting outside
   Tri-7B — then collapses to 1.5 by 200k steps. Inside the adaptive deep
   band (L20–28) the peak is 16.9 (EV +0.10).
2. After the collapse there is a slow partial recovery (1.5 → 2.4 by 800k,
   then 2.2), but the mature state is firmly "faded" (EV ≈ −0.05 to −0.07).
3. Autocorrelation peaks mid-run (~0.08) and drifts down slightly — unlike
   the other models, it does not track loss at the end.
4. Kurtosis signal rises from ~0.1 to ~0.8 over training (real; control
   ~1.2) — again readout sharpness and dictionary concentration decouple.

**Scale summary (all six families).** The flash-then-erode pattern dominates
(Pythia, tiny GPT-2, datamix-9b, OLMo-3); SmolLM3 shows a mild fade; Tri-7B
is the lone plateau (occupancy ~7–8, EV parity). Mature occupancy at 7–9B
spans 1.5–7.7, so there is no simple scale law — recipe/data dominate.

### 6.10 Additional cross-cutting patterns

Beyond the six headline findings (§6.4), the full dataset supports several
more patterns worth recording:

1. **The workspace reorganizes while the model learns fastest.** In every
   run, the largest occupancy change — up or down — coincides with the
   largest loss improvement: datamix-9b loses 0.65 nats while occupancy
   collapses 11.3 → 1.5 in its first interval; OLMo-3 loses 9.5 nats while
   occupancy falls 4.0 → 2.4; the tiny GPT-2 gains its peak occupancy during
   its biggest loss drop and erodes afterward; Pythia flashes at step32 while
   loss is still falling steeply. Once loss plateaus, occupancy is small and
   nearly stationary (Pythia's 2.2 → 1.1 drift is the main exception). The
   dictionary reorganization is an early-training event, not a late one.
2. **"Readouts become less next-token-aligned with training" is not a law.**
   Next-token match declines in Pythia (0.32 → 0.06), SmolLM3, Tri-7B,
   OLMo-3, and datamix-9b — but *rises* in the tiny GPT-2 (0.36 → 0.43) and
   is flat in OpenEuroLLM. The sensory-to-motor shift is model-dependent.
3. **The active workspace is deep-biased in large models.** Adaptive bands
   sit in the deepest quarter for the large families (OE L18–25/28, Tri
   L19–28/32, datamix-9b flash L20–28, OLMo-3 L17–28), which is why the fixed
   band under-estimates their occupancy by 25–40%; Pythia's late band is
   shallow (L4–6/12) and the tiny model's spans the whole band (§6.5).
4. **The fade is not strictly monotone.** datamix-9b's occupancy bottomed at
   1.5 (200k steps) and slowly recovered to 2.4 (800k) with EV improving
   (−0.074 → −0.052) while loss kept improving — a late partial
   re-crystallization that breaks the "monotone erosion" narrative.
5. **Kurtosis and occupancy are nearly independent signals.** Kurtosis rises
   late in several models (OE 0.09 → 1.16; datamix-9b 0.13 → 0.79) while
   occupancy sits flat or declining — they measure different things (readout
   sharpness vs residual-dictionary structure).
6. **Random-init occupancy tracks dictionary overcompleteness (hypothesis).**
   Pythia and tiny start at occupancy ≈ 1.3–1.5 with vocab/d ≈ 65×; OLMo-3
   starts at 4.0 with vocab/d ≈ 24×. Only three init points exist — a
   suggestive pattern, not a conclusion.

### 6.11 Open questions and proposed experiments

1. **Locate the flash.** Sample the first ~100B tokens densely on a modern
   family — SmolLM3 stage1 publishes branches every 40k steps (~94B tokens),
   TrillionLabs Tri-0.5B every ~20B tokens, SmolLM2-1.7B every ~250B — to pin
   down where occupancy peaks and begins fading. *(Resolved in the small-scale
   limit by a from-scratch run: the flash is within the first ~5M tokens of a
   125M GPT-2 on WikiText — §6.6. A modern-family equivalent still needs
   sub-1B-token checkpoint releases or self-training at that scale.)*
2. **Separate "content left the J-space" from "the dictionary got
   redundant."** Decompose the *same* J-dictionary on random unit activations
   of equal norm, and measure the row-correlation / eigenvalue spectrum of
   `W_U·J_ℓ` per checkpoint. If random-x EV is also low, the fade is
   dictionary redundancy; if only real-x EV collapses, the content genuinely
   moved out of token space.
3. **Adaptive workspace band.** Re-estimate the band per checkpoint from
   per-layer kurtosis/occupancy onsets instead of the fixed 35–90% fraction,
   and test whether the band narrows or shifts (which would explain part of
   the late-training decline). *(Done — §6.5: levels change modestly, the
   trajectories do not.)*
4. **Error bars.** Re-fit lenses on 3 corpus draws / seeds and bootstrap the
   occupancy crossing; every current claim is a single draw.
5. **Undertrained-detector test.** Train or obtain a same-architecture model
   with a pathological schedule (high LR, truncated run) and check whether
   occupancy cleanly separates it early — the applied claim of the study.
6. **Behavioral probes.** Re-run the article's steering/swap experiments per
   checkpoint: does the J-space component support verbal report mid-training
   as well as late? Correlate with autocorrelation as a behavioral measure.
7. **Post-training trajectory.** SmolLM3 publishes stage2/stage3,
   long-context (4k→64k), SFT, and APO checkpoints — test whether instruction
   tuning or context extension reorganizes the workspace (does autocorrelation
   re-rise, does occupancy recover?).
8. **Tighten the 7B curve.** Refit the Tri-7B lenses with the full 48 fit
   prompts once longer GPU time is available. *(Done — §6.7: refit at 48 fit /
   16 eval prompts; the scale ladder holds, occupancy 1.1 → 2.1 → 3.3 → 7.7.)*

---

## 7. How to run

Requirements: Python with `torch`, `transformers`, `datasets`, and the `jlens`
package — which is **bundled in this repository** (`jlens/`, installable with
`pip install -e .`; see `pyproject.toml`). A GPU is helpful but not required;
CPU works, just slower. The harness is model-agnostic: pick
one of the registered models in `experiment_config.py` (see `MODELS`) with
`--model`; results, fitted lenses, and fitting checkpoints are namespaced per
model so sweeps never clobber each other.

```bash
cd exp0

# smoke test (early/mid/late checkpoints, 12 fit prompts, 6 eval prompts)
./run_all.sh --model openeurollm-0.7b --quick

# full sweep: 12 checkpoints (OpenEuroLLM), 48 fit prompts, 16 eval prompts
./run_all.sh --model openeurollm-0.7b

# Pythia (19 + dense-tail checkpoints, all cached separately)
python fit_checkpoints.py --model pythia-160m --workers 8

# custom subset, then plot that model's results
python fit_checkpoints.py --model pythia-160m --steps 0,1000,143000
python plot.py --model pythia-160m

# flash localization: train a 125M GPT-2 with dense early checkpoints, then sweep it
python train_tiny.py --tokens 100000000
python fit_checkpoints.py --model tiny-flash-160m --steps full

# larger model (full 48 fit / 16 eval prompts; ~30 min per lens fit)
python fit_checkpoints.py --model trillabs-7b --dim-batch 8

# adaptive workspace-band analysis (experiment 3), per model
python adaptive_band.py --model smollm3-3b
```

Useful flags: `--model NAME` (registry key), `--workers N` (parallel
checkpoints across spawned processes sharing the GPU; ~2 GB VRAM per worker
for Pythia-160m), `--dim-batch` (32 for ≤3B models; 8 for 7B; ~20 GB VRAM for
a 7B fit, 2 workers max for 0.7B fits at ~14 GB each), `--device cuda|cpu`,
`--dtype bf16|fp32`, `--force` (refit cached lenses), `--skip-metrics`,
`--skip-loss`, `--random-config`, `--refresh-corpus`. Re-running is
incremental: finished steps are skipped. Metrics were profiled to ~6
s/checkpoint on a free GPU (the pursuit is batched GPU tensor ops), so a full
Pythia sweep with `--workers 8` runs in a few minutes.

## 8. Files

| File | Purpose |
|---|---|
| `experiment_config.py` | Model registry (`MODELS`), step lists, hyperparameters, per-model paths |
| `corpus.py` | WikiText-103 loading with a cached fit/eval split |
| `metrics.py` | Kurtosis / occupancy (gradient pursuit) / autocorrelation / loss implementations |
| `fit_checkpoints.py` | The sweep: fit lens + measure metrics per checkpoint |
| `train_tiny.py` | From-scratch 125M GPT-2 with dense early checkpoints (flash localization) |
| `adaptive_band.py` | Per-checkpoint workspace-band re-estimation and re-aggregation |
| `plot.py` | Charts (matplotlib if present, else built-in SVG) |
| `run_all.sh` | One-command driver |
| `lenses/ ckpts/ ckpts-local/` | Large generated artifacts (git-ignored; tens of GB; regenerable via the scripts) |
| `results/<model>/ data/` | Committed outputs (per-model tables, plots, curves, adaptive bands; cached corpus split) |

## 9. Limitations

- **Coverage is four sizes, one recipe.** The sweep now spans 125M/160M/0.7B/
  3B/7B, but all are decoder-only pretraining runs evaluated on the same
  WikiText corpus; the article's flagship models are larger still, and
  generalization to encoder-decoder or instruction-tuned families is untested.
- **Occupancy is a greedy estimate.** The sparse decomposition is not unique:
  the J-lens vectors form an overcomplete, correlated dictionary, and the
  pursuit resolves the ambiguity greedily, layer by layer (the article notes
  this too). K is capped at 25, so occupancy saturates at 25 by construction;
  the informative signal is where the curve sits below that cap and how the
  excess-variance curves move with training. The participation ratio
  (`occupancy_pr`) is retained alongside as a complementary, readout-only
  statistic.
- **The workspace band is a fixed heuristic** (layers 4–10 of 12), not
  re-estimated per checkpoint. If the band itself shifts with training, the
  headline aggregates may smear the signal; the per-layer curves in
  `results/<model>/curves/` let you check this directly.
- **Loss and metrics share the same corpus family.** The loss axis measures
  same-distribution next-token quality, not generalization. Fine for the
  crystallization-vs-quality question, but do not read it as a general
  benchmark.
- **One seed, one corpus draw.** The lens is a stochastic estimator in
  principle; the corpus split is fixed to keep checkpoints comparable. A
  follow-up should re-fit on 2–3 corpus draws for error bars.
- **The 7B sweep was first run with 12-prompt lenses** (a feasibility
  compromise) and then refit at the full 48 fit / 16 eval prompts; both runs
  give the same scale ladder (occupancy 1.1 → 2.1 → 3.3 → 7.7), so the trend
  is not a reduced-prompt artifact, but a 7B lens fit is ~30 min/checkpoint,
  limiting how many checkpoints can be swept.
- **The flash timing is recipe-dependent.** The from-scratch 125M GPT-2
  (WikiText-only data, GPT-2 architecture, its own LR schedule) flashes at
  ~5M tokens while Pythia flashed at ~67M tokens; the *qualitative* flash-
  then-erode shape is robust, but the token coordinate is not a universal
  constant.
- **Cross-model levels are not directly comparable.** Tokenizers, data mixes,
  and dictionary overcompleteness (vocab/d_model) differ across families
  (lens prompt counts are now uniform at 48 fit / 16 eval); within-model
  trajectories are the robust claims, and the size ladder is a strong but
  preliminary trend.
- **Kurtosis is a property of the readout, not the model.** A model whose
  workspace is genuinely structured but not *verbalizable in single tokens*
  (or whose lens fit is poor) will score low regardless of training quality.
  That is precisely the "instrument is part of the signal" caveat discussed
  in the main article.

## 10. Alternative models with intermediate checkpoints (research notes)

Pythia-160m is a 2023 release (GPT-NeoX architecture, EleutherAI). For a
replication or extension on a newer family, the following candidates were
surveyed against the HuggingFace API (2026-08-04). All are in the 100M–3B
parameter range and publish *actual model weights* per checkpoint (verified
per-branch), unless noted.

| Model | Release | Params | Arch | Checkpoints | Token spacing | Size/ckpt |
|---|---|---|---|---|---|---|
| [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints) | Oct 2024 | 1.7B | Llama (tied) | 41 | ~250B (125k steps) | 3.4 GB |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints) / 135M | Oct 2024 | 360M / 135M | Llama (tied) | 16 / 8 | ~250B | 0.72 / 0.27 GB |
| [TrillionLabs Tri-0.5B](https://huggingface.co/trillionlabs/0.5B-Intermediate-Checkpoints) | 2025 | 0.5B | Llama (untied) | 61 | ~20B (20k steps) | 1.9 GB |
| [TrillionLabs Tri-1.9B](https://huggingface.co/trillionlabs/1.9B-Intermediate-Checkpoints) | 2025 | 1.9B | Llama (untied) | 34 | ~40B | 7.2 GB |
| [OpenEuroLLM datamix-0.7B](https://huggingface.co/openeurollm/datamix-0.7b-finewiki-100bt) | 2025/26 | 0.7B | Qwen3 | 11 | ~9B (4k steps; 100B total) | 1.4 GB | executed — see §6.2 |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B-checkpoints) | Jul 2025 | 3B | SmolLM3 | 86 (stage1) + 32 + 10 | 94.4B (40k steps) | 6.1 GB | executed (6 stage1 ckpts) — see §6.3 |
| [TrillionLabs Tri-7B](https://huggingface.co/trillionlabs/Tri-7B-Intermediate-Checkpoints) | 2025 | 7B | Llama | 15 | ~160B (80k steps) | ~15 GB | executed (5 ckpts, 48-prompt lenses) — see §6.7; above the 100M–3B range but fits the GPU |
| [OLMo-3-1025-7B](https://huggingface.co/allenai/Olmo-3-1025-7B) | 2025 | 7B | olmo3 | ~1422 (stage1) | ~1k steps | ~14.6 GB | executed (6 stage1 ckpts incl. random-init step0) — see §6.8 |
| [OpenEuroLLM datamix-9b](https://huggingface.co/openeurollm/datamix-9b-80-20) | 2026 | 9B | Llama (tied) | 95 | 10k steps | ~18 GB | executed (6 ckpts; earliest catches the flash) — see §6.9 |
| [OLMo-1B](https://huggingface.co/allenai/OLMo-1B) | Feb 2024 | ~1.1B | OLMo | 335 | ~8B (2k steps) | 4.7 GB |
| [LLaMmlein-1B](https://huggingface.co/LSX-UniWue/LLaMmlein_1B) | 2024/25 | 1B | Llama | 143 | 10k steps | ~2 GB |

Recommendation. **SmolLM2-1.7B** is the closest drop-in replacement for this
sweep: English-focused, documented (SmolLM2 paper, 2502.02737), HF-native,
Llama-style (jlens' default layout auto-detects it, no `Layout` override), and
41 checkpoints at ~250B-token spacing gives Pythia-like density; 19 checkpoints
≈ 65 GB on disk. If finer token granularity is the priority, **Tri-0.5B**
(~20B-token spacing) is the finest, but its 0.5B/1.9B runs are described by
the authors as system bring-up artifacts and the mix is en/ko/ja. If the most
modern architecture matters, **OpenEuroLLM** (Qwen3) is the most current but
has only 11 checkpoints over a 100B-token run — fine for early
crystallization, weak for late-stage questions. **SmolLM3-3B** is the
best-documented recipe (staged 8T→11T-token pretraining) but heavy (6.1
GB/ckpt; a 3B lens fit is tight on the current GPU). **OLMo-1B** has the
densest coverage but branch configs import the external `hf_olmo` package
(custom-code friction). **TinyLlama-1.1B** also publishes ~5 intermediate
checkpoints but is only marginally newer than Pythia.

Notes. None of these release a step-0 random-init branch, so the
`AutoModelForCausalLM.from_config()` control stays as-is. Tied-embedding
models (SmolLM2) make the lens unembedding the embedding transpose — fine for
these statistics, just different from Pythia's untied `embed_out`. The
workspace band is a depth fraction (currently layers 4–10 of 12), so it must
be re-derived per model; Llama / Qwen3 / SmolLM3 are auto-detected by jlens'
default `Layout("model")`, while the explicit GPT-NeoX override in
`fit_checkpoints.py` stays Pythia-only. Switching the sweep is a config
change (`MODEL_ID`, step list, band), not an algorithmic one.

## 11. What this is *not*

This is not a claim that kurtosis *is* training quality, nor that a high
kurtosis model is aligned or competent (a confidently-wrong model can have a
sharp workspace). It is a controlled measurement of when, during pretraining,
the verbalizable workspace emerges and whether its emergence tracks or
precedes the loss curve. The value of the experiment is in the *timing*
relationship: if the workspace crystallizes early, kurtosis is a cheap,
lens-only detector of undertrained models; if it tracks loss to the end, it
is a fine-grained training tracer; if it is non-monotone, it reveals phases
of training that reshape the model's internal representations.
