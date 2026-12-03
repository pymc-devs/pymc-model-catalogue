"""
Model: Split-ballot survey - module-specific effects on one packed logit axis
Source: synthetic stress test written for this catalogue, shaped after multilevel regression
    models of modular (split-ballot) surveys; sized as a runtime sentinel.
Authors: pymc-model-catalogue
Description: The survey of ``survey_split_ballot_multinomial`` - N = 2000 respondents, 6
    modules of 4 multiple-choice questions with 5 options, the first module asked of
    everyone and each other one of a random 60%, one packed (N, 120) logit matrix - with
    effects that belong to single modules. Each of 6 demographics matters for two of the
    modules, and each module also has the interaction of its two demographics: 18 zero-sum
    tables of 20 columns, each with one scale per question, written into its module's
    columns of the predictor. 2016 parameters.

    Sizing note: each likelihood reads 20 columns of a matrix that is built by 19 writes,
    only three of which land in those columns. The loop runs over demographics first, so
    consecutive writes go to different modules and cannot be merged pairwise. Unless every
    read is routed to the writes that reach it, the full matrix is built write after write
    and its gradient is passed back through all of them. About 100 s build / 0.96 GB peak
    RSS on pytensor 3.4.0 + numba 0.68.

Benchmark results:
- Original:  logp = -53336.0512, grad norm = 135.1259, 7116.1 us/call (2007 evals)
- Frozen:    logp = -53336.0512, grad norm = 135.1259, 5948.2 us/call (2569 evals)
"""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

N, M, QM, K = 2000, 6, 4, 5  # respondents, modules, questions per module, options per question
DEMOS, L = ("region", "age", "education", "gender", "settlement", "ethnicity"), 4
ASKED = 0.6  # share of respondents who got each non-core module


def build_model():
    Q, W = M * QM, QM * K  # questions, columns per module
    A = Q * K  # packed columns: one per (question, option)

    rng = np.random.default_rng(0)
    codes = {d: rng.integers(0, L, size=N) for d in DEMOS}
    # who got each module: everyone the core (first) one, a random share each of the others
    rows = [None] + [np.sort(rng.choice(N, int(ASKED * N), replace=False)) for _ in range(M - 1)]
    y = [rng.integers(0, K, size=(N if r is None else len(r), QM)) for r in rows]

    with pm.Model(check_bounds=False) as model:
        def scale(name, n_q):  # one scale per (effect, question)
            return (0.5 * pm.HalfNormal(f"sd_{name}", 1.0, shape=n_q))[np.repeat(np.arange(n_q), K)]

        def table(name, *levels):  # scaled zero-sum offsets for one module, shape (*levels, W)
            off = pm.ZeroSumNormal(f"a_{name}", 1.0, shape=(W, *levels), n_zerosum_axes=len(levels))
            return pt.moveaxis(off, 0, -1) * scale(name, QM)

        def add(mu, eff, m=None):  # write an effect at module m's columns (None: all columns)
            cols = slice(None, A) if m is None else slice(m * W, (m + 1) * W)
            return pt.inc_subtensor(mu[:, cols], eff)

        base = pm.Normal("base", 0.0, 1.0, shape=A) * scale("base", Q)
        mu = add(pt.zeros((N, A)), base[None, :])
        for j, d in enumerate(DEMOS):  # each demographic matters for two of the modules
            for m in (j, (j - 1) % M):
                mu = add(mu, table(f"{d}_m{m}", L)[codes[d]], m)
        for m in range(M):  # and each module has the interaction of its two demographics
            a, b = DEMOS[m], DEMOS[(m + 1) % M]
            mu = add(mu, table(f"{a}_x_{b}_m{m}", L, L)[codes[a], codes[b]], m)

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
