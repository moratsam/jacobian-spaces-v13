#!/usr/bin/env python3
"""Sparse decomposition of an activation into J-lens vectors, from scratch.

This is a self-contained, toy implementation of the "reconstruction" method
described in article.html ("The J-Space" and "Technical details of J-lens use
cases" sections). It uses a synthetic overcomplete dictionary so you can run
every step without loading a model.

What the paper does, in one paragraph
-------------------------------------
The J-lens produces one vector v_t per vocabulary token t (the rows of the
unembedding matrix, in residual-stream coordinates). Because there are far
more tokens than dimensions, the set {v_t} is *overcomplete*: any activation
x can be written as a linear combination of J-lens vectors, and in many
different ways. The paper defines the **J-space** as the set of points
expressible as a *sparse nonnegative* combination of J-lens vectors, with
sparsity k (the number of active vectors) typically chosen to be at most 25.

To find the J-space component of an activation x, they solve

    minimize  ‖ x − Σᵢ αᵢ·vᵢ ‖²          (squared reconstruction error)
    subject to  αᵢ ≥ 0                   (nonnegativity → conic combination)
                |{i : αᵢ ≠ 0}| ≤ k       (sparsity / cardinality bound)

greedily using **gradient pursuit** (the paper cites Blumensath & Davies,
"Gradient pursuits", 2008). The winning coefficients αᵢ are the activation's
"local J-space coordinates", the sum Σᵢ αᵢ·vᵢ is its **J-space component**,
and the leftover x − Σᵢ αᵢ·vᵢ is its **non-J-space component**.

The objective, term by term
---------------------------
    x            ∈ ℝ^d   the activation to explain (the target vector; in
                         the real setup: a transported residual stream).
    vᵢ           ∈ ℝ^d   the i-th dictionary vector (in the real setup: the
                         J-lens vector of vocabulary token i, i.e. a row of
                         the unembedding matrix). "Atom" in this code is
                         just another word for dictionary vector.
    αᵢ           ∈ ℝ≥0   the coefficient ("coordinate") of vᵢ; the sparse
                         code we are solving for. Nonnegativity means the
                         combination is *conic*: vectors can only be added,
                         never subtracted.
    Σᵢ αᵢ·vᵢ            the reconstruction: a weighted sum of the chosen
                         dictionary vectors (the J-space component).
    x − Σᵢ αᵢ·vᵢ        the residual / approximation error: what the chosen
                         vectors fail to explain (non-J-space component).
    ‖·‖                 the Euclidean (ℓ₂) norm; ‖x − Σᵢ αᵢ·vᵢ‖² is the
                         squared Euclidean distance = sum of squared errors
                         over all d dimensions. Minimizing it is ordinary
                         (nonnegative, sparse) least squares.
    i                  runs over the support set S = {i : αᵢ ≠ 0}, and the
                         constraint |S| ≤ k bounds how many dictionary
                         vectors may be used at once.

Why "reconstruction" is different from the walkthrough's readout
----------------------------------------------------------------
The readout (walkthrough.ipynb) computes inner products ⟨v_t, x⟩ and ranks
them: it reports every token whose direction x is aligned with. The
reconstruction instead asks which *combination* of directions reproduces x.
Because the dictionary is overcomplete and correlated, the two answers
differ: the readout flags near-duplicate tokens (e.g. " shape", " shaped"),
while the pursuit collapses them into one dictionary vector -- the second
has almost no *marginal* reconstruction value once the first is selected.
The paper says exactly this: sparse decomposition gives "a different (and
typically less redundant) set of active concepts than simply taking the top-k
by inner product".

Run it with:

    python sparse_decomposition.py                     # micro demo: k=3, all vectors printed
    python sparse_decomposition.py --demo synthetic    # bigger overcomplete-dictionary demo
    python sparse_decomposition.py --demo synthetic --k 3
    python sparse_decomposition.py --demo synthetic --mode gradient
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SparseDecomposition:
    """The output of a sparse decomposition of one activation.

    Attributes:
        atom_ids:      Indices of the selected dictionary rows (vocabulary
                       tokens in the real setup). Length ≤ k.
        coefficients:  αᵢ ≥ 0, one per selected dictionary vector. These are
                       the activation's "local J-space coordinates".
        component:     Σᵢ αᵢ·vᵢ -- the J-space component of x.
        remainder:     x − component -- the non-J-space component.
        explained_var: 1 − ‖remainder‖² / ‖x‖², the fraction of x's
                       energy the decomposition accounts for.
        history:       One dict per added dictionary vector, for inspecting the greedy
                       choices (correlation at selection time, current
                       support, running explained variance).
    """

    atom_ids: list[int]
    coefficients: np.ndarray
    component: np.ndarray
    remainder: np.ndarray
    explained_var: float
    history: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Step 2 of the method: refit coefficients on a chosen set of dictionary
# vectors ("atoms" in sparse-coding jargon -- the columns of the dictionary).
#
# Gradient pursuit is greedy in WHICH dictionary vectors are used, but the
# coefficients on the current support must be re-optimized after every
# addition (otherwise a newly added vector would only patch up the previous
# mistake). The clean way is a nonnegative least squares (NNLS) solve
# restricted to the support. This is also exactly what the paper's oracle-lens
# appendix does: "we recover coefficients by a non-negative least-squares
# refit".
# ---------------------------------------------------------------------------

def nonnegative_lstsq(
    D: np.ndarray,
    x: np.ndarray,
    *,
    max_iters: int = 5000,
    tol: float = 1e-10,
) -> np.ndarray:
    """Solve ``min_{α ≥ 0} ‖x − Dα‖²`` by projected gradient.

    Args:
        D: [d_model, m] matrix whose columns are the selected dictionary
           vectors.
        x: [d_model] target activation.

    The gradient of f(α) = ½ ‖x − Dα‖² is Dᵀ(Dα − x), and f is
    L-Lipschitz-smooth with ``L = ‖DᵀD‖₂ ≤ ‖D‖₂²``. Projected gradient descent

        α ← max(0, α − (1/L)·∇f(α))

    therefore converges to the (unique, since columns are independent) NNLS
    solution. The support never exceeds k ≤ 25 dictionary vectors, so all of
    this is cheap even for a 150k-token vocabulary.
    """
    m = D.shape[1]
    alpha = np.zeros(m, dtype=np.float64)

    # Operator norm of D (largest singular value); square it to get a safe
    # Lipschitz constant. Works even if the atoms are near-duplicates.
    L = float(np.linalg.norm(D, 2) ** 2)
    if L == 0.0:
        return alpha  # degenerate dictionary (all-zero atoms): keep zeros
    step = 1.0 / L

    for _ in range(max_iters):
        grad = D.T @ (D @ alpha - x)
        alpha_new = np.maximum(alpha - step * grad, 0.0)
        # Projected-gradient fixed-point test: α is optimal iff
        # α == max(0, α − ∇f(α)/L).
        if float(np.max(np.abs(alpha_new - alpha))) < tol:
            alpha = alpha_new
            break
        alpha = alpha_new

    alpha[np.abs(alpha) < 1e-12] = 0.0  # scrub floating-point noise
    return alpha


def _projected_steepest_step(
    D: np.ndarray, x: np.ndarray, alpha: np.ndarray
) -> tuple[np.ndarray, bool]:
    """One exact-line-search gradient step on the nonnegative orthant.

    This is the coefficient update that gives "gradient pursuit" its name
    (as opposed to matching pursuit, which re-orthogonalizes instead). We take
    the steepest-descent direction -grad, restrict it so the step stays in
    α ≥ 0, and move the exact distance that minimizes the objective
    along that direction.

    Returns the updated coefficients and whether a real step was taken.
    """
    grad = D.T @ (D @ alpha - x)
    direction = -grad
    # Coordinates currently pinned at 0 may only move upward.
    pinned = alpha == 0.0
    direction[pinned] = np.maximum(direction[pinned], 0.0)

    denom = float(np.sum((D @ direction) ** 2))
    if denom <= 1e-30 or float(np.max(np.abs(direction))) <= 1e-30:
        return alpha, False

    # Exact minimizer of f(α + t·direction) along the ray t ≥ 0:
    #   t* = ⟨direction, Dᵀ(x − Dα)⟩ / ‖D·direction‖²
    #      = −⟨direction, ∇f⟩ / ‖D·direction‖²
    t = float(-np.dot(direction, grad) / denom)
    t = max(t, 0.0)

    # Keep α + t·direction ≥ 0: for coordinates with direction < 0,
    # t is capped by αᵢ / (−directionᵢ).
    moving_down = direction < 0.0
    if np.any(moving_down):
        t = min(t, float(np.min(-alpha[moving_down] / direction[moving_down])))

    new_alpha = np.maximum(alpha + t * direction, 0.0)
    return new_alpha, True


# ---------------------------------------------------------------------------
# Step 1 + 3: the main loop -- nonnegative gradient pursuit.
#
# Loop invariant: support S, coefficients α_S (≥ 0), residual
# r = x − Σ_{i∈S} αᵢ·vᵢ.  At each iteration:
#
#   1. SELECT:  gradient pursuit adds the dictionary vector that most
#      decreases the cost. From a coefficient of 0, moving vector j upward by
#      ε changes the cost by
#          f(α + ε·eⱼ) − f(α) ≈ −ε·⟨vⱼ, r⟩
#      so only vectors with POSITIVE correlation with the residual can help,
#      and the best candidate maximizes ⟨vⱼ, r⟩ / ‖vⱼ‖ (unit-normalized, so a
#      big-magnitude token vector doesn't win just by being big).
#
#   2. REFIT:  re-solve the coefficients on the enlarged support (NNLS, or a
#      few projected-gradient steps in the pure "gradient pursuit" mode).
#
#   3. PRUNE:  vectors whose refit coefficient collapses to ~0 are dropped,
#      the residual is recomputed, and we repeat until k vectors are used or
#      no vector remains positively correlated with the residual.
#
# After an exact NNLS refit, every vector already in the support has
# correlation ≤ 0 with the residual (that is the KKT condition for NNLS), so
# the argmax naturally picks a NEW vector each time; we still exclude the
# support explicitly for robustness.
# ---------------------------------------------------------------------------

def nonnegative_gradient_pursuit(
    x: np.ndarray,
    dictionary: np.ndarray,
    *,
    k: int = 25,
    mode: str = "nnls",
    corr_tol: float = 1e-6,
    gp_steps: int = 5,
    nnls_iters: int = 5000,
) -> SparseDecomposition:
    """Decompose one activation into a sparse nonnegative combination of
    dictionary vectors (the code calls these "atoms", following sparse-coding
    jargon; see the module docstring for a term-by-term reading of the
    objective ‖x − Σᵢ αᵢ·vᵢ‖²).

    Args:
        x:          [d_model] activation to decompose.
        dictionary: [n_atoms, d_model] matrix whose rows are the candidate
                    vectors (the J-lens dictionary; toy in this file).
        k:          Maximum number of dictionary vectors to use, i.e. the
                    sparsity bound |S| ≤ k (paper: typically ≤ 25).
        mode:       "nnls" refits exactly on the support (robust default);
                    "gradient" uses a handful of projected-gradient steps per
                    addition, i.e. the literal gradient-pursuit coefficient
                    update from Blumensath & Davies.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n_atoms, d_model = dictionary.shape

    # Unit-normalized directions for FAIR selection. The dictionary rows
    # (real unembedding rows) have very different norms; selection should
    # compare directions, while reconstruction keeps the raw vectors so the
    # coefficients αᵢ are in "activation units".
    atom_norms = np.linalg.norm(dictionary, axis=1)
    atom_norms[atom_norms == 0.0] = 1.0

    support: list[int] = []
    residual = x.copy()
    history: list[dict] = []
    norm_x2 = float(np.dot(x, x))

    for _ in range(k):
        # Snapshot the state before this iteration so callers can replay
        # every greedy step (the micro demo prints these).
        residual_start = residual.copy()

        # --- SELECT ---------------------------------------------------------
        # @ is Python's matrix-multiplication operator. Here it's a
        # matrix-vector product: row j of `dictionary` dotted with `residual`
        # gives ⟨vⱼ, r⟩, so `scores` has one entry per dictionary vector.
        # Shapes: [n_atoms, d_model] @ [d_model] -> [n_atoms].
        scores = dictionary @ residual
        scores = scores / atom_norms            # unit-normalized correlation
        scores[support] = -np.inf               # don't re-add existing vectors
        best = int(np.argmax(scores))

        if scores[best] <= corr_tol:
            # No vector can reduce the cost: everything left is orthogonal
            # (or anti-aligned) with the residual. Local optimum reached.
            break
        support.append(best)

        # --- REFIT ----------------------------------------------------------
        D_s = dictionary[support].T              # [d_model, |support|]
        if mode == "nnls":
            coef = nonnegative_lstsq(D_s, x, max_iters=nnls_iters)
        elif mode == "gradient":
            # Literal gradient-pursuit coefficient update: only a few exact
            # line-search steps per added atom. This is the algorithm that
            # gives the method its name, but with few inner steps the
            # coefficients are only approximately optimal, so a later atom can
            # temporarily worsen the fit (you may see slightly negative
            # "marginal" improvements at large k). A robust implementation --
            # and the paper's oracle-lens appendix -- refits exactly, which is
            # what mode="nnls" does.
            coef = np.zeros(len(support))
            for _ in range(gp_steps):
                coef, moved = _projected_steepest_step(D_s, x, coef)
                if not moved:
                    break
        else:
            raise ValueError(f"unknown mode: {mode!r}")

        # --- PRUNE ----------------------------------------------------------
        keep = coef > 1e-12
        support = [s for s, keep_it in zip(support, keep) if keep_it]
        coef = coef[keep]
        if not support:
            break

        component = dictionary[support].T @ coef
        residual = x - component
        explained = 1.0 - float(np.dot(residual, residual)) / norm_x2
        history.append(
            {
                "atom": best,
                "score": float(scores[best]),
                "scores": scores.copy(),        # full correlation vector
                "support": list(support),
                "coefficients": coef.tolist(),  # after pruning
                "residual_before": residual_start,
                "residual": residual.copy(),    # after this iteration's refit
                "explained_var": explained,
            }
        )

    # Rebuild the final quantities from the pruned support.
    component = dictionary[support].T @ coef if support else np.zeros_like(x)
    residual = x - component
    explained = 1.0 - float(np.dot(residual, residual)) / norm_x2 if norm_x2 else 0.0
    return SparseDecomposition(
        atom_ids=support,
        coefficients=coef,
        component=component,
        remainder=residual,
        explained_var=explained,
        history=history,
    )


# ---------------------------------------------------------------------------
# The readout, for comparison. This is what walkthrough.ipynb does: rank
# atoms by plain inner product with x (in the real package: transport the
# residual with J_l, then unembed). No combination, no coefficients.
# ---------------------------------------------------------------------------

def readout_topk(
    x: np.ndarray, dictionary: np.ndarray, k: int = 10
) -> tuple[list[int], np.ndarray]:
    """Return the top-k atoms by inner product with x, and their scores."""
    scores = dictionary @ np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores)[:k]
    return [int(i) for i in order], scores[order]


# ---------------------------------------------------------------------------
# The paper's occupancy analysis (toy version).
#
# The paper does not just fix k=25 blindly: "we measure the J-space contents
# using sparse decomposition ... the value of K at which the marginal
# improvement in reconstruction falls below that of a control set of random
# directions of the same size" (Figure 30). The toy analogue below computes
# explained variance as a function of k for the J-lens dictionary and for
# same-size random direction sets, and reports the crossing point.
# ---------------------------------------------------------------------------

def explained_variance_curve(
    x: np.ndarray,
    dictionary: np.ndarray,
    *,
    kmax: int = 25,
    mode: str = "nnls",
    n_random: int = 200,
    seed: int = 0,
) -> tuple[list[float], list[float], list[float]]:
    """Return (jlens_ev[k], jlens_marginal[k], random_control_ev[k])."""
    rng = np.random.default_rng(seed)
    d_model = dictionary.shape[1]
    norm_x2 = float(np.dot(x, x))

    jlens_ev: list[float] = []
    control_ev: list[float] = []
    for k in range(kmax + 1):
        if k == 0:
            jlens_ev.append(0.0)
        else:
            dec = nonnegative_gradient_pursuit(x, dictionary, k=k, mode=mode)
            jlens_ev.append(dec.explained_var)

        # Control: fit x onto k random unit directions (best linear fit, no
        # sparsity constraint), averaged over trials.
        trials = []
        for _ in range(n_random):
            A = rng.normal(size=(k, d_model))
            A /= np.linalg.norm(A, axis=1, keepdims=True)
            coef, *_ = np.linalg.lstsq(A.T, x, rcond=None)
            err = float(np.sum((x - A.T @ coef) ** 2))
            trials.append(1.0 - err / norm_x2)
        control_ev.append(float(np.mean(trials)) if k else 0.0)

    marginals = [0.0]
    for k in range(1, kmax + 1):
        marginals.append(jlens_ev[k] - jlens_ev[k - 1])
    return jlens_ev, marginals, control_ev


# ---------------------------------------------------------------------------
# Micro demo: every number printed, so you can verify the algorithm by hand.
#
# Design goals:
#   * d_model = 3 so each vector is a short triple you can eyeball.
#   * 5 dictionary atoms, 3 of which truly compose x with integer
#     coefficients, plus one distractor and one scaled copy of a true
#     direction (to show the redundancy collapse again).
#   * k = 3, no noise, so the reconstruction is exact and the greedy trace is
#     deterministic and hand-checkable.
# ---------------------------------------------------------------------------

def _fmt_vec(v: np.ndarray) -> str:
    """Format a short vector like "(+4.00, +9.00, +1.00)" for printing."""
    return "(" + ", ".join(f"{float(x):+.2f}" for x in np.asarray(v).reshape(-1)) + ")"


def micro_demo() -> None:
    """A k=3 example in R^3 with 5 atoms, fully hand-verifiable."""
    print("=" * 72)
    print("Micro example: k=3 in R^3, 5 atoms -- every number is checkable")
    print("=" * 72)

    print("""
How the algorithm works (read this, then the steps below):

  Goal: explain x as a weighted sum of at most k dictionary vectors vᵢ
  (the "atoms"; stored as rows of the dictionary matrix here), i.e. solve

        minimize  ‖ x − Σᵢ αᵢ·vᵢ ‖²          (squared reconstruction error)
        subject to  αᵢ ≥ 0                   (nonnegativity)
                    |{i : αᵢ ≠ 0}| ≤ k       (sparsity: at most k vectors)

  The objective, term by term:
     x            = the activation to explain (the target vector);
     vᵢ           = the i-th dictionary vector (J-lens vector);
     v_t          = the same object as vᵢ, just indexed by vocabulary token
                    instead of by a generic counter: in the real setup, token
                    t (e.g. "Spider") has one J-lens vector v_t; in the toy,
                    the atoms A..E are v_0..v_4;
     αᵢ           = its coefficient in the combination (the unknown we solve
                    for), with αᵢ ≥ 0;
     Σᵢ αᵢ·vᵢ     = the reconstruction: a weighted sum of dictionary vectors;
     x − Σᵢ αᵢ·vᵢ = the residual: what the reconstruction fails to explain;
     ‖·‖          = Euclidean (ℓ₂) norm, so ‖x − Σᵢ αᵢ·vᵢ‖² is the sum of
                    squared errors over all dimensions (least squares).

  The nonnegativity constraint makes this a "conic" combination: vectors can
  only be added, never subtracted.

  The greedy loop, one dictionary vector per iteration:

    1. residual r = what x still needs explaining after the vectors chosen so
       far (r = x at the start);
    2. for each vector, the gradient of the error w.r.t. its coefficient is
       −⟨v_t, r⟩. A POSITIVE correlation ⟨v_t, r⟩ means raising that
       coefficient from 0 reduces the error, so only positive correlations
       can win. Correlations are normalized by ‖v_t‖ so big-magnitude
       vectors don't win just by being big;
    3. pick the vector with the largest normalized correlation;
    4. refit ALL coefficients on the chosen set with nonnegative least
       squares (NNLS): a new vector doesn't just patch the previous mistake,
       the whole support is re-optimized;
    5. update r and repeat until k vectors are used or no positive correlation
       remains (nothing left to gain).

  The output is the same object the paper calls the J-space component:
       coefficients αᵢ          = "local J-space coordinates"
       Σᵢ αᵢ·vᵢ                 = J-space component (the reconstruction)
       x − Σᵢ αᵢ·vᵢ             = non-J-space remainder

  Ties (equal correlations) are broken by lowest index -- the greedy choice
  is arbitrary when two vectors are equivalent for the residual.
""")

    # --- The toy dictionary (rows are the "J-lens vectors" v_t) -------------
    dictionary = np.array(
        [
            [2.0, 0.0, 0.0],   # v0 = A : true atom, coefficient 2 in x
            [0.0, 3.0, 0.0],   # v1 = B : true atom, coefficient 3 in x
            [0.0, 0.0, 1.0],   # v2 = C : true atom, coefficient 1 in x
            [1.0, 1.0, 1.0],   # v3 = D : distractor (not in x)
            [0.0, 0.0, 1.5],   # v4 = E : scaled copy of C's direction
        ]
    )
    names = ["A", "B", "C", "D", "E"]

    print("\nDictionary rows v_t (toy J-lens vectors):")
    for i, (name, v) in enumerate(zip(names, dictionary)):
        if i <= 2:
            tag = "  <- true atom"
        elif i == 3:
            tag = "  <- distractor"
        else:
            tag = "  <- scaled copy of C's direction (norm 1.5 vs 1)"
        print(f"  v{i} = {name} = {_fmt_vec(v)}{tag}")

    # --- The activation: x = 2A + 3B + 1C -----------------------------------
    x = 2.0 * dictionary[0] + 3.0 * dictionary[1] + 1.0 * dictionary[2]
    print(f"\nActivation: x = 2*A + 3*B + 1*C = {_fmt_vec(x)}")
    print("  ‖x‖² = 4² + 9² + 1² = 98")

    # --- The walkthrough readout, for contrast ------------------------------
    print("\nReadout (walkthrough method): inner products ⟨v_t, x⟩:")
    scores0 = dictionary @ x
    for i, name in enumerate(names):
        print(f"  ⟨{name}, x⟩ = {scores0[i]:+.2f}")
    top_ids, _ = readout_topk(x, dictionary, k=3)
    print("  top-3:", ", ".join(f"{names[t]}({scores0[t]:+.0f})" for t in top_ids))
    print("  Note: the readout flags D (a distractor, score 14) even though D "
          "is not in x.")
    print("  The reconstruction below does not pick it.")

    # --- The reconstruction, step by step -----------------------------------
    dec = nonnegative_gradient_pursuit(x, dictionary, k=3, mode="nnls")
    print("\nGreedy nonnegative gradient pursuit (k=3):")
    why = {
        1: "B wins: it points along y, x's largest coordinate (9), so it has "
           "the biggest correlation. D is close (8.08) only because it has a "
           "component along every axis.",
        2: "With B fit exactly (α_B = 3) the y-coordinate is fully "
           "explained; the residual is (4, 0, 1) and A now dominates the "
           "correlations.",
        3: "Only the z-axis is left. C and E tie (same direction, E is just a "
           "scaled copy); the greedy rule breaks the tie by index, and E "
           "would add nothing after C.",
    }
    for it, step in enumerate(dec.history, 1):
        r_before = step["residual_before"]
        r_after = step["residual"]
        scores = step["scores"]
        chosen = step["atom"]

        print(f"\n  Iteration {it}:")
        print(f"    residual r = x − reconstruction so far = {_fmt_vec(r_before)}")
        print("    normalized correlations ⟨v_t, r⟩ / ‖v_t‖:")
        for j, name in enumerate(names):
            if np.isneginf(scores[j]):
                print(f"      {name}:     --   (already in support)")
            else:
                star = "  <-- pick" if j == chosen else ""
                print(f"      {name}: {scores[j]:+.2f}{star}")
        ties = [
            names[j]
            for j in range(len(names))
            if not np.isneginf(scores[j])
            and j != chosen
            and abs(scores[j] - scores[chosen]) < 1e-9
        ]
        if ties:
            print(f"    (tie with {', '.join(ties)}; lowest index wins)")
        if it in why:
            print(f"    why: {why[it]}")

        if chosen in step["support"]:
            coef_str = ", ".join(
                f"{names[s]}={c:.3f}"
                for s, c in zip(step["support"], step["coefficients"])
            )
            print(f"    picked {names[chosen]} (v{chosen}); NNLS refit on "
                  f"support gives alpha = [{coef_str}]")
        else:
            print(f"    picked {names[chosen]} (v{chosen}); refit drove it to "
                  "~0, so it was pruned")
        print(f"    new residual = {_fmt_vec(r_after)}   "
              f"explained so far = {step['explained_var']:.4f}")

    # --- Final result and a manual check -------------------------------------
    print("\nFinal result:")
    for i, (tid, coef) in enumerate(zip(dec.atom_ids, dec.coefficients), 1):
        print(f"  {i}. {names[tid]} (v{tid})  coefficient {coef:.4f}")
    print(f"  J-space component = Σᵢ αᵢ·vᵢ = {_fmt_vec(dec.component)}")
    print(f"  remainder (non-J-space component)   = {_fmt_vec(dec.remainder)}")
    print(f"  explained variance = {dec.explained_var:.4f}")
    print("\n  Manual check:")
    print("    3·B + 2·A + 1·C = 3·(0,3,0) + 2·(2,0,0) + 1·(0,0,1)")
    print("                   = (0,9,0) + (4,0,0) + (0,0,1) = (4,9,1) == x")
    print("  so the reconstruction is exact and the remainder is zero.")
    print("  Also note E (a scaled copy of C's direction) tied C at "
          "iteration 3 but")
    print("  lost by index order -- same redundancy collapse as the readout "
          "vs. reconstruction story.")


# ---------------------------------------------------------------------------
# Toy demo
# ---------------------------------------------------------------------------

def synthetic_demo(*, seed: int = 0, k: int = 25, mode: str = "nnls") -> None:
    """Run the whole pipeline on a synthetic dictionary + activation."""
    rng = np.random.default_rng(seed)
    d_model = 48
    vocab = 200
    print("=" * 72)
    print("Toy sparse decomposition (paper method, no model needed)")
    print("=" * 72)
    print(f"d_model = {d_model}, dictionary atoms = {vocab}  (overcomplete: "
          f"{vocab} > {d_model})")
    print()

    # --- Toy J-lens dictionary --------------------------------------------
    # Rows = "token directions" v_t, like rows of an unembedding matrix.
    dictionary = rng.normal(size=(vocab, d_model))

    # Add near-duplicate "spellings" of some tokens, e.g. " shape" vs
    # " shaped": nearly the same direction with a tiny perturbation. The
    # readout will flag both; the reconstruction should collapse them.
    n_dups = 12
    dup_sources = [7] + [
        int(t) for t in rng.choice(
            [i for i in range(vocab) if i != 7], n_dups - 1, replace=False
        )
    ]
    dup_ids = []
    for t in dup_sources:
        dup_ids.append(len(dictionary))
        dictionary = np.vstack(
            [dictionary, dictionary[t] + 0.02 * rng.normal(size=d_model)]
        )
    print(f"Added {n_dups} near-duplicate atoms (e.g. atom {dup_sources[0]} and "
          f"its copy {dup_ids[0]}, cosine ~0.999)")

    # --- A synthetic activation with a known sparse structure ---------------
    # x = 0.9 * v_7 + 0.5 * v_101 + 0.35 * v_173 + a little noise.
    # This mimics a residual stream that "contains" three concepts.
    true_ids = [7, 101, 173]
    true_coefs = np.array([0.9, 0.5, 0.35])
    noise = 0.02
    x = dictionary[true_ids].T @ true_coefs + noise * rng.normal(size=d_model)
    print(f"\nTrue active atoms: {true_ids} with coefficients "
          f"{list(true_coefs)} (+ noise {noise})")
    print(f"Note: atom {dup_ids[0]} is a near-duplicate of the strongest true "
          f"atom ({true_ids[0]})")

    # --- 1. The walkthrough readout -----------------------------------------
    print("\n" + "-" * 72)
    print("Readout (walkthrough method): top-10 atoms by inner product ⟨v_t, x⟩")
    print("-" * 72)
    top_ids, top_scores = readout_topk(x, dictionary, k=10)
    for i, (tid, score) in enumerate(zip(top_ids, top_scores), 1):
        marker = "  <-- duplicate of atom 7" if tid == dup_ids[0] else ""
        print(f"  {i:2d}. atom {tid:4d}  score {score:+7.3f}{marker}")

    # --- 2. The reconstruction ----------------------------------------------
    print("\n" + "-" * 72)
    print(f"Sparse decomposition (nonnegative gradient pursuit, k={k}, "
          f"mode={mode!r})")
    print("-" * 72)
    dec = nonnegative_gradient_pursuit(x, dictionary, k=k, mode=mode)
    print("Selection order (greedy, by residual correlation):")
    for step in dec.history:
        tid = step["atom"]
        dup_marker = (
            f"  <-- near-duplicate of true atom {true_ids[0]} "
            f"(near-tie, either would do)"
            if tid == dup_ids[0]
            else ""
        )
        print(f"  atom {tid:4d}  correlation {step['score']:+8.4f}  "
              f"explained so far {step['explained_var']:.4f}{dup_marker}")

    print("\nFinal support and coefficients:")
    for i, (tid, c) in enumerate(
        sorted(zip(dec.atom_ids, dec.coefficients), key=lambda p: -p[1]), 1
    ):
        role = " (true atom)" if tid in true_ids else ""
        dup = f" (duplicate of {true_ids[0]})" if tid == dup_ids[0] else ""
        print(f"  {i:2d}. atom {tid:4d}  coefficient {c:+.4f}{role}{dup}")
    print(f"\nExplained variance: {dec.explained_var:.4f} "
          f"({dec.explained_var * 100:.1f}% of ‖x‖²)")
    print(f"Non-J-space remainder energy: "
          f"{np.linalg.norm(dec.remainder) / np.linalg.norm(x):.4f} of ‖x‖")

    atom7_picked = true_ids[0] in dec.atom_ids
    duplicate_picked = dup_ids[0] in dec.atom_ids
    recovered = sorted(set(dec.atom_ids) & set(true_ids))
    # The near-duplicate "stands in" for atom 7: same direction, arbitrary tie.
    n_directions = len(recovered) + (1 if duplicate_picked and not atom7_picked else 0)
    print(f"\nCheck: {n_directions}/3 true DIRECTIONS recovered "
          f"({recovered}" + (f" + atom {dup_ids[0]} standing in for atom 7" if duplicate_picked and not atom7_picked else "") + ")")
    if duplicate_picked and not atom7_picked:
        print(f"Check: the near-duplicate atom {dup_ids[0]} was selected INSTEAD "
              f"of atom {true_ids[0]} -- they are the same direction to the "
              f"pursuit, so the tie breaks arbitrarily (here, toward the copy). "
              f"Readout flags both; decomposition keeps just one.")
    elif atom7_picked:
        print(f"Check: atom {true_ids[0]} selected, near-duplicate correctly "
              f"not -- readout flags both, decomposition collapses to one.")
    else:
        print(f"Check: neither atom {true_ids[0]} nor its duplicate was selected "
              f"this run.")

    # --- 3. The occupancy analysis (paper Figure 30, toy version) -----------
    print("\n" + "-" * 72)
    print("Occupancy analysis: explained variance vs k, vs random control")
    print("-" * 72)
    jlens_ev, marginals, control_ev = explained_variance_curve(
        x, dictionary, kmax=min(k, 12), mode=mode, seed=seed
    )
    control_marginals = [0.0] + [
        control_ev[i] - control_ev[i - 1] for i in range(1, len(control_ev))
    ]
    print("   k   jlens EV   jlens marginal   random marginal   "
          "j>rand?")
    occupancy = None
    for kk in range(1, len(jlens_ev)):
        above = marginals[kk] > control_marginals[kk]
        if occupancy is None and not above:
            occupancy = kk - 1
        print(f"  {kk:3d}   {jlens_ev[kk]:7.4f}   {marginals[kk]:12.4f}   "
              f"{control_marginals[kk]:14.4f}   {str(above):>5}")
    if occupancy is not None:
        print(f"\nEstimated occupancy (last k with useful marginal gain): "
              f"~{occupancy}")
    else:
        print("\nEstimated occupancy: ≥ kmax (marginal gain still above "
              "random control)")
    print("\nIn the paper: occupancy plateaus around k=25 in the workspace "
          "layers, and the J-space component never explains more than ~10% of "
          "activation variance -- the toy numbers are much higher because the "
          "synthetic x was built from the dictionary on purpose.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Toy implementation of the paper's sparse decomposition "
        "(nonnegative gradient pursuit) into J-lens vectors."
    )
    parser.add_argument(
        "--demo",
        choices=["micro", "synthetic"],
        default="micro",
        help="micro: k=3 in R^3, every vector printed by hand; synthetic: "
        "the larger overcomplete-dictionary demo",
    )
    parser.add_argument("--k", type=int, default=25,
                        help="sparsity: max number of atoms (paper default 25)")
    parser.add_argument("--mode", choices=["nnls", "gradient"], default="nnls",
                        help="coefficient refit: exact NNLS, or pure "
                             "gradient-pursuit steps")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.demo == "micro":
        micro_demo()
    else:
        synthetic_demo(seed=args.seed, k=args.k, mode=args.mode)


if __name__ == "__main__":
    main()
