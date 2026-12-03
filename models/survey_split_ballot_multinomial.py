"""
Model: Split-ballot survey - effects shared by all questions on one packed logit axis
Source: synthetic stress test written for this catalogue, shaped after multilevel regression
    models of modular (split-ballot) surveys; sized as a rewrite-cost sentinel.
Authors: pymc-model-catalogue
Description: N = 2000 respondents answer a questionnaire of 6 modules, each with 4
    multiple-choice questions of 5 options. Everyone gets the first, core module; each other
    module went to a random 60% of the respondents. Every (question, option) pair has one
    column on a packed axis of 120 logits, and the linear predictor is a single (N, 120)
    matrix that each effect is written into: base rates, 6 demographic main effects and all
    15 pairwise interactions (zero-sum tables gathered per respondent). An effect has one
    scale per question - a constant prior magnitude times a unit HalfNormal - spread over
    that question's columns. Each module's Categorical likelihood reads the rows of the
    respondents who got it, then its own columns. 19008 parameters.

    Sizing note: three patterns carry the cost, and two of them need the size.
    ``mu[rows][:, cols]`` gathers full-width rows and then slices them, at any size. The 22
    same-shaped per-question scale vectors give 22 identical zero gradient buffers, each
    written in place, which a rewriter must not try to merge; and the ~900-node graph has
    over a hundred in-place candidates whose validation is a whole-graph check. Both of
    those grow steeply with the number of effects: ``build_model(n_interactions=0)`` keeps
    only the first pattern. About 110 s build / 1.07 GB peak RSS on pytensor 3.4.0 +
    numba 0.68.

Benchmark results:
- Original:  logp = -68867.2151, grad norm = 298.6328, 5975.0 us/call (2583 evals)
- Frozen:    logp = -68867.2151, grad norm = 298.6328, 5138.5 us/call (2993 evals)
"""

from itertools import combinations

import numpy as np
import pymc as pm
import pytensor.tensor as pt

N, M, QM, K = 2000, 6, 4, 5  # respondents, modules, questions per module, options per question
DEMOS, L = ("region", "age", "education", "gender", "settlement", "ethnicity"), 4
ASKED = 0.6  # share of respondents who got each non-core module


def build_model(n_interactions=15):
    Q, W = M * QM, QM * K  # questions, columns per module
    A = Q * K  # packed columns: one per (question, option)
    q_of_col = np.repeat(np.arange(Q), K)

    rng = np.random.default_rng(0)
    codes = {d: rng.integers(0, L, size=N) for d in DEMOS}
    # who got each module: everyone the core (first) one, a random share each of the others
    rows = [None] + [np.sort(rng.choice(N, int(ASKED * N), replace=False)) for _ in range(M - 1)]
    y = [rng.integers(0, K, size=(N if r is None else len(r), QM)) for r in rows]

    with pm.Model(check_bounds=False) as model:
        def scale(name):  # one scale per (effect, question): prior magnitude x unit HalfNormal
            return (0.5 * pm.HalfNormal(f"sd_{name}", 1.0, shape=Q))[q_of_col]

        def table(name, *levels):  # scaled zero-sum offsets, shape (*levels, A)
            off = pm.ZeroSumNormal(f"a_{name}", 1.0, shape=(A, *levels), n_zerosum_axes=len(levels))
            return pt.moveaxis(off, 0, -1) * scale(name)

        def add(mu, eff):  # write an effect into the packed matrix
            return pt.inc_subtensor(mu[:, :A], eff)

        base = pm.Normal("base", 0.0, 1.0, shape=A) * scale("base")
        mu = add(pt.zeros((N, A)), base[None, :])
        for d in DEMOS:  # main effects: zero-sum across the levels
            mu = add(mu, table(d, L)[codes[d]])
        for a, b in list(combinations(DEMOS, 2))[:n_interactions]:  # zero-sum over both axes
            mu = add(mu, table(f"{a}_x_{b}", L, L)[codes[a], codes[b]])

        # each module's likelihood reads its respondents' rows, then its columns
        for m in range(M):
            got = mu if rows[m] is None else mu[rows[m]]
            logits = got[:, m * W : (m + 1) * W].reshape((-1, QM, K))
            pm.Categorical(f"y_{m}", logit_p=logits, observed=y[m])

    ip = model.initial_point()
    model.rvs_to_initial_values = {rv: None for rv in model.free_RVs}
    return model, ip


if __name__ == "__main__":
    from _benchmark import run_benchmark

    run_benchmark(build_model)
