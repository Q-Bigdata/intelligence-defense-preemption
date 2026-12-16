"""Single-target (max-loss) attacker: Section 7, Figure 3, Table EC.2.
Usage: python robustness.py <outdir>   (about 6 minutes on one core)

The defender hardens n symmetric, independent targets with prior theta_i ~ N(0, sigma2) and the attacker
strikes only the target with the largest realised loss K exp(theta_i - alpha x_i) (zero-sum in that loss).
Finite K: sample-average approximation, x optimised on M draws and its cost evaluated on an independent set
of M_eval draws, conditional on the fitted policy.  Large K: the exact
limit of Proposition 7, (n/alpha)[kappa_n(sigma) - kappa_n(sqrt(sigma2 - Delta))].
"""
import sys, json, pathlib
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm


def main(outdir, n=3, sigma2=1.0, alpha=1.0, M=4000, M_eval=20000, NOUT=300, seed=7):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((M, n)); eps_ev = rng.standard_normal((M_eval, n))

    def inner(m, s, K):
        def f(x):
            e = np.exp(m + s * eps - alpha * x); mx = e.max(1); am = e.argmax(1)
            return x.sum() + K * mx.mean(), np.ones(n) - alpha * K * np.bincount(am, weights=mx, minlength=n) / M
        x = minimize(f, np.full(n, 1.0), jac=True, method='L-BFGS-B', bounds=[(0, None)] * n).x
        return x.sum() + K * np.exp(m + s * eps_ev - alpha * x).max(1).mean()
    rows = []
    for K in [5.0, 20.0, 80.0]:
        base = inner(np.zeros(n), np.sqrt(sigma2), K)
        for D in [0.1, 0.25, 0.5, 0.75, 0.9]:
            s = np.sqrt(sigma2 - D)
            vals = np.array([inner(m, s, K) for m in np.sqrt(D) * rng.standard_normal((NOUT, n))])
            rows.append(dict(K=K, Delta=D, VOI_single=base - vals.mean(), se=vals.std() / np.sqrt(NOUT),
                             VOI_single_limit=float(vm.voi_single_limit(D, n, sigma2, alpha)),
                             VOI_multi=float(n * vm.Psi(np.log(alpha * K) + sigma2 / 2, D) / alpha),
                             VOI_multi_limit=n * D / (2 * alpha)))
    lim = [dict(Delta=float(D), limit=float(vm.voi_single_limit(D, n, sigma2, alpha)))
           for D in np.linspace(0, 1, 101)]
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows=rows, limit_curve=lim, mean_max=vm.mean_max(n)),
              open(pathlib.Path(outdir) / 'robust_concentrated.json', 'w'), indent=1)
    return rows


if __name__ == '__main__':
    for r in main(sys.argv[1]):
        print({k: round(v, 4) for k, v in r.items()})
