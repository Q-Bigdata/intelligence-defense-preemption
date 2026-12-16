"""Symmetric regime map (Figure 2).  Usage: python regime_map.py <outdir>   (about 2 minutes)

n symmetric independent targets, one source per target with productivity rho.  Because the targets are
symmetric and independent, the symmetric solution is estimated on a refined one-dimensional grid over the common
variance reduction D in [0, sigma2): for each D the optimal preemption P*(D) is the smallest root of the
monotone first-order condition (Theorem 3), and the spending that buys D is I(D) = (1/(sigma2 - D) - 1/sigma2)/rho.
The search restricts attention to symmetric policies; asymmetric policies are checked on a subsample.
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm


def P_star(ybar0, D, n, alpha, beta, gamma):
    """Smallest minimiser of gamma P + (n/alpha) G(ybar0 - beta P, D) (vectorised in D)."""
    D = np.atleast_1d(D).astype(float)
    f = lambda P: gamma - beta / alpha * n * vm.eta(ybar0 - beta * P, D)
    lo = np.zeros_like(D); hi = np.full_like(D, 1.0)
    act = f(lo) < 0
    while (f(hi)[act] < 0).any():
        hi = np.where(act & (f(hi) < 0), 2 * hi, hi)
    for _ in range(80):
        mid = (lo + hi) / 2; neg = f(mid) < 0
        lo = np.where(neg, mid, lo); hi = np.where(neg, hi, mid)
    return np.where(act, hi, 0.0)


def sym_solve(n, ybar0, sigma2, rho, alpha, beta, gamma, ngrid=4001):
    D = np.concatenate([[0.0], sigma2 * (1 - np.geomspace(1, 1e-6, ngrid))[1:]])
    I = np.where(D > 0, (1 / (sigma2 - D) - 1 / sigma2) / rho, 0.0)
    P = P_star(ybar0, D, n, alpha, beta, gamma)
    c = n * I + gamma * P + n * vm.G(ybar0 - beta * P, D) / alpha
    k = int(c.argmin())
    lo, hi = D[max(k - 1, 0)], D[min(k + 1, len(D) - 1)]
    if k > 0:
        Df = np.linspace(lo, hi, 401)
        If = (1 / (sigma2 - Df) - 1 / sigma2) / rho
        Pf = P_star(ybar0, Df, n, alpha, beta, gamma)
        cf = n * If + gamma * Pf + n * vm.G(ybar0 - beta * Pf, Df) / alpha
        j = int(cf.argmin())
        if cf[j] < c[k]:
            return dict(D=float(Df[j]), I=float(If[j]), P=float(Pf[j]), cost=float(cf[j]))
    return dict(D=float(D[k]), I=float(I[k]), P=float(P[k]), cost=float(c[k]))


def main(outdir, n=8, alpha=1.0, beta=0.25, sigma2=1.0, ybar0=2.0):
    Bs = np.geomspace(0.25, 8, 81); Rs = np.geomspace(0.25, 20, 81)
    I_map = np.zeros((len(Rs), len(Bs))); P_map = np.zeros_like(I_map); q_map = np.zeros_like(I_map); D_map = np.zeros_like(I_map)
    for a, R in enumerate(Rs):
        rho = 2 * alpha * R / sigma2 ** 2
        for b, B in enumerate(Bs):
            gamma = n * beta / (alpha * B)
            s = sym_solve(n, ybar0, sigma2, rho, alpha, beta, gamma)
            I_map[a, b] = s['I']; P_map[a, b] = s['P']; D_map[a, b] = s['D']
            q_map[a, b] = vm.q_hard(ybar0 - beta * s['P'], s['D'])
    regime = (I_map > 1e-9).astype(int) + 2 * (P_map > 1e-9).astype(int)
    # asymmetric check on a subsample: compare with the multistart solver on the full (iota, P) space
    rng = np.random.default_rng(5); worst = 0.0
    for _ in range(40):
        a, b = rng.integers(0, len(Rs)), rng.integers(0, len(Bs))
        rho = 2 * alpha * Rs[a] / sigma2 ** 2; gamma = n * beta / (alpha * Bs[b])
        sol = vm.solve_stage1(np.full(n, ybar0), sigma2 * np.eye(n), np.eye(n), np.full(n, rho), alpha, beta, gamma, n_starts=8, seed=int(a * 100 + b))
        sym = n * I_map[a, b] + gamma * P_map[a, b] + n * vm.G(ybar0 - beta * P_map[a, b], D_map[a, b]) / alpha
        worst = max(worst, sym - sol['cost'])
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    np.savez(pathlib.Path(outdir) / 'regime_map.npz', Bs=Bs, Rs=Rs, I=I_map, P=P_map, q=q_map, D=D_map, regime=regime,
             asym_check=worst)
    return regime, worst


if __name__ == '__main__':
    reg, worst = main(sys.argv[1])
    print('regime counts {0: hardening only, 1: intelligence, 2: preemption only, 3: both}:', np.bincount(reg.ravel(), minlength=4))
    print('max (symmetric cost - multistart cost) on 40 random cells:', worst)
