"""Worked examples that mark the limits of the results (Table EC.2).  Usage: python counterexamples.py <outdir>"""
import sys, json, pathlib
import numpy as np
from scipy.optimize import minimize_scalar, minimize
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm


def common_factor_example(b, alpha=1.0, beta=1.0, gamma=1.99, rho=2.0):
    """Two targets driven by one common factor z ~ N(0,1) (theta_1 = theta_2 = z); one source observes z.
    Prior threat indices both equal b.  Returns the no-intelligence and the joint optimum."""
    def C(i, P):
        D = 1 - 1 / (1 + rho * i)
        return i + gamma * P + 2 * vm.G(b - beta * P, D) / alpha
    noi = minimize_scalar(lambda P: C(0.0, P), bounds=(0, 50), method='bounded', options={'xatol': 1e-10})
    best = None
    for i0 in [0.0, 0.05, 0.2, 1.0]:
        for P0 in [0.0, b / 2, b]:
            r = minimize(lambda z: C(z[0], z[1]), [i0, P0], method='L-BFGS-B', bounds=[(0, None), (0, None)],
                         options=dict(ftol=1e-15, gtol=1e-11))
            if best is None or r.fun < best.fun:
                best = r
    return dict(b=b, P_noI=float(noi.x), cost_noI=float(noi.fun), iota=float(best.x[0]), P=float(best.x[1]),
                cost=float(best.fun))


def cap_total(n, alpha=1.0, beta=1.0, gamma=1.9, Delta=4.0):
    from scipy.optimize import brentq
    ys = brentq(lambda y: vm.eta(y, Delta) - alpha * gamma / (n * beta), -40, 40)
    return dict(n=n, cap=float(ys), VOI_total=float(n * vm.Psi(ys, Delta) / alpha), VOI_per_target=float(vm.Psi(ys, Delta) / alpha))


def tie(alpha=1.0, beta=1.0, gamma=1.0, y0=1.0):
    return {f'P={P:g}': float(gamma * P + vm.g(y0 - beta * P) / alpha) for P in [0, 0.5, 1.0, 1.5]}


def lump(yb=-0.1, s2=1.0, rho=100.0, iota=0.01, alpha=1.0):
    D = s2 - 1 / (1 / s2 + rho * iota)
    return dict(ybar=yb, Delta=D, IC0_marginal=0.0, VOI=float(vm.Psi(yb, D) / alpha), cost=iota,
                net=float(vm.Psi(yb, D) / alpha - iota))


if __name__ == '__main__':
    out = dict(shift=[common_factor_example(0.0), common_factor_example(3.0)],
               cap=[cap_total(2), cap_total(3)], tie=tie(), lump=lump())
    o = pathlib.Path(sys.argv[1]); o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / 'counterexamples.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))
