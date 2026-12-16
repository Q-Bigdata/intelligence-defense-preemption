"""Boundaries of the model (EC.6): preemption chosen after learning, and a power-law vulnerability.
Usage: python extensions.py <outdir>   (about 20 seconds)

(1) Timing of preemption.  n symmetric targets, prior threat index ybar0, variance reduction Delta per
    target, either independent across targets or driven by one common factor.  Ex ante: P is chosen before
    the signals (the main model, P re-optimised for each Delta).  Ex post: P is chosen after the signals.
(2) Vulnerability.  Exponential (main model, damage c e^{-alpha x}) versus power law c (1 + x)^{-k}:
    single-target value of intelligence relative to Delta/2 as the prior threat index varies.
"""
import sys, json, pathlib
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm


def cost_given_P(Y, P, alpha, beta, gamma):
    P = np.asarray(P, float)
    return gamma * P + vm.g(Y - beta * P[..., None]).sum(-1) / alpha


def best_P(Y, alpha, beta, gamma):
    """min over P >= 0 of gamma P + (1/alpha) sum_i g(Y_i - beta P); rows of Y are states."""
    Y = np.atleast_2d(Y)
    f = lambda P: gamma - beta / alpha * np.minimum(np.exp(np.minimum(Y - beta * P[:, None], 0)), 1).sum(1)
    lo = np.zeros(len(Y)); hi = np.full(len(Y), 1.0)
    while (f(hi) < 0).any():
        hi = np.where(f(hi) < 0, hi * 2, hi)
    for _ in range(70):
        mid = (lo + hi) / 2; neg = f(mid) < 0
        lo = np.where(neg, mid, lo); hi = np.where(neg, hi, mid)
    P = np.where(f(np.zeros(len(Y))) < 0, hi, 0.0)
    return P, cost_given_P(Y, P, alpha, beta, gamma)


def timing(n=8, ybar0=2.0, alpha=1.0, beta=0.25, B=1.2, N=200000, seed=4):
    gamma = n * beta / (alpha * B)
    rng = np.random.default_rng(seed)
    Zi = rng.standard_normal((N, n)); Zc = rng.standard_normal((N, 1))
    P0, c0 = best_P(np.full((1, n), ybar0), alpha, beta, gamma)
    rows = []
    for D in [0.25, 0.5, 1.0, 2.0]:
        for kind, Z in [('independent', Zi), ('common factor', np.repeat(Zc, n, 1))]:
            Y = ybar0 - D / 2 + np.sqrt(D) * Z
            # ex ante: P fixed before signals; expected cost is gamma P + (n/alpha) G(ybar0 - beta P, D) by symmetry
            exante = minimize_scalar(lambda P: gamma * P + vm.g(Y - beta * P).sum(1).mean() / alpha,
                                     bounds=(0, 40), method='bounded', options={'xatol': 1e-8})
            _, cpost = best_P(Y, alpha, beta, gamma)
            rows.append(dict(Delta=D, structure=kind, VOI_exante=float(c0[0] - exante.fun), P_exante=float(exante.x),
                             VOI_expost=float(c0[0] - cpost.mean()), se_expost=float(cpost.std() / np.sqrt(N)),
                             VOI_cond_P0=float(n * vm.Psi(ybar0 - beta * P0[0], D) / alpha) if kind == 'independent' else np.nan))
    return dict(n=n, ybar0=ybar0, alpha=alpha, beta=beta, gamma=gamma, P0=float(P0[0]), rows=rows)


def vulnerability(ks=(1.0, 3.0), Ds=(0.25, 1.0), nq=80):
    """Single-target VOI / (Delta/2) for exponential and power-law vulnerability with the same
    marginal effectiveness at x = 0 (alpha = k), as a function of the prior threat index ln(alpha c)."""
    zq, wq = np.polynomial.hermite_e.hermegauss(nq); wq = wq / wq.sum()
    out = []
    for k in ks:
        def stage2(c):           # min_x c (1+x)^{-k} + x
            x = np.maximum((k * c) ** (1 / (k + 1)) - 1, 0)
            return c * (1 + x) ** (-k) + x
        for D in Ds:
            for yb in np.linspace(-3, 6, 37):
                c_prior = np.exp(yb) / k               # alpha c = e^{ybar} with alpha = k
                cs = c_prior * np.exp(-D / 2 + np.sqrt(D) * zq)
                voi_pow = stage2(c_prior) - (wq * stage2(cs)).sum()
                voi_exp = vm.Psi(yb, D) / k
                out.append(dict(k=k, Delta=D, ybar=float(yb), ratio_power=float(voi_pow / (D / (2 * k))),
                                ratio_exponential=float(voi_exp / (D / (2 * k)))))
    return out


if __name__ == '__main__':
    o = pathlib.Path(sys.argv[1]); o.mkdir(parents=True, exist_ok=True)
    res = dict(timing=timing(), vulnerability=vulnerability())
    json.dump(res, open(o / 'extensions.json', 'w'), indent=1)
    for r in res['timing']['rows']:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    import pandas as pd
    v = pd.DataFrame(res['vulnerability'])
    print(v[v.ybar.isin([-2.0, 0.0, 2.0, 4.0, 6.0])].round(3).to_string())
