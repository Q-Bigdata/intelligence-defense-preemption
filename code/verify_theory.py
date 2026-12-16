"""Numerical checks of the closed forms (Table EC.1).  Usage: python verify_theory.py <outdir>

Each check is labelled by its method: MC = Monte Carlo against the closed form (z-score reported),
FD = central finite differences, QUAD = numerical quadrature, GRID = exhaustive grid evaluation,
OPT = numerical optimisation.  One check (E2E) simulates the whole game with the attacker's best
response, a general loading matrix L, residual noise Xi, non-identity sources H and positive P.
"""
import sys, json, pathlib
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm


def main(outdir):
    rng = np.random.default_rng(20261211)
    rows = []

    def add(name, method, value, note=""):
        rows.append(dict(check=name, method=method, value=float(value), note=note))

    # 1. G vs Monte Carlo, with z-scores
    zs, rel = [], []
    for yb in [-3, -1, -0.2, 0, 0.3, 1, 3]:
        for D in [0.05, 0.5, 2, 6]:
            Y = yb - D / 2 + np.sqrt(D) * rng.standard_normal(400000)
            gy = vm.g(Y)
            zs.append(abs(gy.mean() - vm.G(yb, D)) / (gy.std() / np.sqrt(len(gy))))
            rel.append(abs(gy.mean() - vm.G(yb, D)) / vm.G(yb, D))
    add("G closed form (28 pairs, 4e5 draws each): max |z|", "MC", max(zs))
    add("G closed form: max relative error", "MC", max(rel))
    # 2. bounds and monotonicity of Psi
    yb = np.linspace(-8, 8, 801); Ds = np.linspace(0.01, 8, 200)
    YB, DD = np.meshgrid(yb, Ds, indexing='ij'); Ps = vm.Psi(YB, DD)
    add("min Psi on grid (should be >= 0 up to rounding)", "GRID", Ps.min())
    add("max Psi/(Delta/2) on grid (should be < 1)", "GRID", (Ps / (DD / 2)).max())
    add("Psi nondecreasing in ybar (1 = yes)", "GRID", float((np.diff(Ps, axis=0) >= -1e-12).all()))
    add("Psi increasing in Delta (1 = yes)", "GRID", float((np.diff(Ps, axis=1) >= -1e-12).all()))
    # 3. derivatives
    h = 1e-6; e3 = []; e4 = []; e5 = []
    for y0 in [-2, -0.5, 0, 0.7, 2.5]:
        for D in [0.2, 1, 3]:
            e3.append(abs((vm.Psi(y0, D + h) - vm.Psi(y0, D - h)) / (2 * h) - vm.q_hard(y0, D) / 2))
            e4.append(abs((vm.G(y0 + h, D) - vm.G(y0 - h, D)) / (2 * h) - vm.eta(y0, D)))
            a = 1.3; dy = np.log(a * (1 + h)) - np.log(a)
            lhs = (vm.Psi(y0 + np.log(1 + h), D) / (a * (1 + h)) - vm.Psi(y0 - np.log(1 + h), D) / (a / (1 + h))) / (a * (1 + h) - a / (1 + h))
            m = y0 - D / 2; s = np.sqrt(D)
            EYp = m * norm.cdf(m / s) + s * norm.pdf(m / s)
            e5.append(abs(lhs - (EYp - max(y0, 0)) / a ** 2))
    add("dPsi/dDelta = q/2 (15 points): max abs error", "FD", max(e3))
    add("dG/dybar = eta (15 points): max abs error", "FD", max(e4))
    add("Proposition 2 identity (15 points): max abs error", "FD", max(e5))
    e6 = []
    for y0 in [-2, 0, 1.5]:
        for D in [0.5, 3]:
            I, _ = quad(lambda u: vm.q_hard(y0, u) / 2, 0, D); e6.append(abs(I - vm.Psi(y0, D)))
    add("integral representation of Psi (6 points): max abs error", "QUAD", max(e6))
    # 4. curvature change at Delta = -2 ybar
    dev = []
    for y0 in [-0.5, -1, -2, -3]:
        Dg = np.linspace(1e-3, 8, 40001); p = vm.Psi(y0, Dg); d2 = np.diff(p, 2)
        last_pos = Dg[1:-1][d2 > 1e-14].max()
        dev.append(abs(last_pos - (-2 * y0)))
    add("Proposition 1(d) inflection at Delta = -2 ybar: max abs deviation (grid step 2e-4)", "GRID", max(dev))
    # 5. eta monotone
    yb2 = np.linspace(-6, 6, 241); Ds2 = np.linspace(0.02, 6, 150)
    E = vm.eta(yb2[:, None], Ds2[None, :])
    add("eta nonincreasing in Delta (1 = yes)", "GRID", float((np.diff(E, axis=1) <= 1e-12).all()))
    add("eta nondecreasing in ybar (1 = yes)", "GRID", float((np.diff(E, axis=0) >= -1e-12).all()))
    # 6. Hessian of G: formulas and sign of determinant
    errs = []
    hh = 1e-4
    for y0 in [-1.5, 0, 0.7, 2]:
        for D in [0.3, 1, 3]:
            Gyy, GDD, GyD, _ = vm.hessian_G(y0, D)
            fyy = (vm.G(y0 + hh, D) - 2 * vm.G(y0, D) + vm.G(y0 - hh, D)) / hh ** 2
            fDD = (vm.G(y0, D + hh) - 2 * vm.G(y0, D) + vm.G(y0, D - hh)) / hh ** 2
            fyD = (vm.G(y0 + hh, D + hh) - vm.G(y0 + hh, D - hh) - vm.G(y0 - hh, D + hh) + vm.G(y0 - hh, D - hh)) / (4 * hh * hh)
            errs.append(max(abs(fyy - Gyy), abs(fDD - GDD), abs(fyD - GyD)))
    add("Hessian of G (Proposition 4): max abs error vs FD", "FD", max(errs))
    Y, D = np.meshgrid(np.linspace(-8, 8, 401), np.linspace(0.01, 10, 400), indexing='ij')
    add("max det Hessian(G) on grid (Proposition 4: < 0)", "GRID", vm.hessian_G(Y, D)[3].max())
    # 7. threshold supremum 1/pi
    Dg = np.linspace(0.3, 1.2, 1801); yd = np.array([vm.ydagger(x) for x in Dg])
    add("max ybar_dagger on grid minus 1/pi", "GRID", yd.max() - 1 / np.pi)
    add("argmax Delta minus 2/pi", "GRID", Dg[yd.argmax()] - 2 / np.pi)
    # 8. end-to-end simulation: general L, Xi, H, P > 0, attacker best response
    n, k, m = 4, 3, 2
    alpha, beta, P = 1.3, 0.8, 0.4
    d = np.array([1.0, 2.0, 0.5, 1.5]); mu = np.array([0.2, -0.3, 0.5, 0.0])
    L = rng.standard_normal((n, k)) * 0.7
    A = rng.standard_normal((k, k)); Sz = A @ A.T / k + 0.3 * np.eye(k)
    Xi = np.diag([0.1, 0.2, 0.05, 0.15])
    H = rng.standard_normal((m, k)); rho = np.array([1.5, 0.7]); iota = np.array([0.8, 1.2])
    Szp = vm.posterior_cov(Sz, H, rho, iota)
    Sigma = L @ Sz @ L.T + Xi; S = L @ Szp @ L.T + Xi
    Delta = np.diag(Sigma) - np.diag(S)
    ybar0 = np.log(alpha * d) + mu + np.diag(Sigma) / 2
    N = 1000000
    z = rng.standard_normal((N, k)) @ np.linalg.cholesky(Sz).T
    theta = mu + z @ L.T + rng.standard_normal((N, n)) * np.sqrt(np.diag(Xi))
    s = z @ H.T + rng.standard_normal((N, m)) / np.sqrt(rho * iota)
    K = Sz @ H.T @ np.linalg.inv(H @ Sz @ H.T + np.diag(1 / (rho * iota)))
    m_theta = mu + (s @ K.T) @ L.T
    c = d * np.exp(m_theta + np.diag(S) / 2 - beta * P)
    x = np.maximum(np.log(alpha * c), 0) / alpha
    pi = np.exp(-alpha * x / 2); a = np.exp(theta) * pi / np.exp(beta * P)
    loss = (d * a * pi).sum(1) + x.sum(1)                       # second-stage cost (excludes iota and gamma P)
    cf = vm.G(ybar0 - beta * P, Delta).sum() / alpha
    add("E2E second-stage cost: (simulated - closed form)/s.e.", "MC", (loss.mean() - cf) / (loss.std() / np.sqrt(N)),
        f"simulated {loss.mean():.4f}, closed form {cf:.4f}")
    x0 = np.maximum(ybar0 - beta * P, 0) / alpha
    pi0 = np.exp(-alpha * x0 / 2); loss0 = (d * np.exp(theta) * pi0 ** 2 / np.exp(beta * P)).sum(1) + x0.sum()
    diff = loss0 - loss
    vcf = vm.Psi(ybar0 - beta * P, Delta).sum() / alpha
    add("E2E gross value of intelligence: (simulated - closed form)/s.e.", "MC", (diff.mean() - vcf) / (diff.std() / np.sqrt(N)),
        f"simulated {diff.mean():.4f}, closed form {vcf:.4f}")
    # 9. gradient of C (Theorems 2(a), 3(a)) for L = I
    Sig3 = Sz; ybar3 = ybar0[:3]; H3 = H; gamma = 0.9
    gi, gp = vm.stage1_grad(iota, P, ybar3, Sig3, H3, rho, alpha, beta, gamma)
    num = []
    for j in range(m):
        e = np.zeros(m); e[j] = 1e-6
        num.append((vm.stage1_cost(iota + e, P, ybar3, Sig3, H3, rho, alpha, beta, gamma)
                    - vm.stage1_cost(iota - e, P, ybar3, Sig3, H3, rho, alpha, beta, gamma)) / 2e-6)
    nump = (vm.stage1_cost(iota, P + 1e-6, ybar3, Sig3, H3, rho, alpha, beta, gamma)
            - vm.stage1_cost(iota, P - 1e-6, ybar3, Sig3, H3, rho, alpha, beta, gamma)) / 2e-6
    add("gradient of C vs finite differences: max abs error", "FD", max(np.abs(np.array(num) - gi).max(), abs(nump - gp)))
    # 10. variance target in the high-index limit (active case)
    res = []
    for (al, r, s2) in [(1, 4, 3.0), (0.5, 2, 2.0), (2, 10, 1.5)]:
        sol = vm.solve_stage1(np.array([30.0]), np.array([[s2]]), np.eye(1), np.array([r]), al, 1.0, 1e9, allow_P=False)
        res.append(abs(1 / (1 / s2 + r * sol['iota'][0]) - np.sqrt(2 * al / r)))
    add("Corollary 1 variance target (3 active cases): max abs error", "OPT", max(res))
    # 11. certificate bound (Proposition 3): VOI <= sum_j iota_j c_j on random designs
    worst = -np.inf
    for t in range(200):
        Szr = (lambda B: B @ B.T / 3 + 0.2 * np.eye(3))(rng.standard_normal((3, 3)))
        Hr = rng.standard_normal((2, 3)); rr = rng.uniform(0.2, 3, 2); it = rng.exponential(1.0, 2)
        yb0 = rng.normal(0, 1.5, 3)
        Dl = np.diag(Szr) - np.diag(vm.posterior_cov(Szr, Hr, rr, it))
        voi = vm.Psi(yb0, Dl).sum()
        bound = (it * vm.certificate(Szr @ Hr.T, rr, 1.0, yb0)).sum()
        worst = max(worst, voi - bound)
    add("Proposition 3 bound: max (VOI - bound) over 200 random designs (should be <= 0)", "GRID", worst)
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(pathlib.Path(outdir) / 'verify_theory.json', 'w'), indent=1)
    return rows


if __name__ == '__main__':
    for r in main(sys.argv[1]):
        print(f"{r['method']:5s} {r['value']: .3e}  {r['check']}  {r['note']}")
