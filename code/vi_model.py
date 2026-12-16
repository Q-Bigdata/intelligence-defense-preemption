"""
Closed-form building blocks for the two-period intelligence / hardening / preemption model.

Notation (matches the manuscript):
  ybar  : prior threat index  ln(alpha d_i) + mu_i + Sigma_ii/2 - beta P
  Delta : variance reduction on target i produced by intelligence (Sigma_ii - S_ii)
  Y     : posterior threat index, Y ~ N(ybar - Delta/2, Delta) before signals are seen
  g(y)  : stage-2 value in units of 1/alpha:  e^y (y<0),  1+y (y>=0)
  G     : E g(Y)
  Psi   : g(ybar) - G(ybar, Delta)   (gross value of intelligence, units of 1/alpha)
  q     : marginal weight dPsi/dDelta * 2.  For Delta>0, q = Pr(Y>0), the probability
          that the target is hardened after learning.  At Delta=0, q is the right limit
          1{ybar>0} + 1/2 * 1{ybar=0}  (this is NOT Pr(Y>0) at the degenerate point ybar=0).
  eta   : dG/dybar = E[min(e^Y,1)]  (effective exposure); eta(ybar,0) = min(e^ybar, 1)
  qbar  : sup_{u>0} q(ybar, u)  (1 for ybar>0, 1/2 at 0, Phi(-sqrt(-2 ybar)) for ybar<0)
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq, minimize
from scipy.integrate import quad

_TINY = 1e-14


def g(y):
    y = np.asarray(y, dtype=float)
    return np.where(y < 0, np.exp(np.minimum(y, 0.0)), 1.0 + y)


def G(ybar, Delta):
    ybar = np.asarray(ybar, float)
    Delta = np.asarray(Delta, float)
    s = np.sqrt(np.maximum(Delta, 1e-300))
    m = ybar - Delta / 2.0
    out = (np.exp(ybar) * norm.cdf(-(ybar + Delta / 2.0) / s)
           + (1.0 + m) * norm.cdf(m / s) + s * norm.pdf(m / s))
    return np.where(Delta <= _TINY, g(ybar), out)


def Psi(ybar, Delta):
    return g(ybar) - G(ybar, Delta)


def q_hard(ybar, Delta):
    """Marginal weight q(ybar, Delta) with the right-limit convention at Delta = 0."""
    ybar = np.asarray(ybar, float)
    Delta = np.asarray(Delta, float)
    s = np.sqrt(np.maximum(Delta, 1e-300))
    pos = norm.cdf((ybar - Delta / 2.0) / s)
    zero = np.where(ybar > 0, 1.0, np.where(ybar == 0, 0.5, 0.0))
    return np.where(Delta <= _TINY, zero, pos)


def eta(ybar, Delta):
    ybar = np.asarray(ybar, float)
    Delta = np.asarray(Delta, float)
    s = np.sqrt(np.maximum(Delta, 1e-300))
    pos = norm.cdf((ybar - Delta / 2.0) / s) + np.exp(ybar) * norm.cdf(-(ybar + Delta / 2.0) / s)
    return np.where(Delta <= _TINY, np.minimum(np.exp(np.minimum(ybar, 50)), 1.0), pos)


def qbar(ybar):
    """sup over u>0 of q(ybar, u)."""
    ybar = np.asarray(ybar, float)
    return np.where(ybar > 0, 1.0, np.where(ybar == 0, 0.5, norm.cdf(-np.sqrt(np.maximum(-2 * ybar, 0)))))


def hessian_G(ybar, Delta):
    """(G_yy, G_DD, G_yD, det) for Delta > 0."""
    s = np.sqrt(Delta)
    w = (ybar - Delta / 2) / s
    v = w + s
    Gyy = np.exp(ybar) * norm.cdf(-v)
    GDD = norm.pdf(w) * v / (4 * Delta)
    GyD = -norm.pdf(w) / (2 * s)
    return Gyy, GDD, GyD, Gyy * GDD - GyD ** 2


def ydagger(Delta):
    """Threshold of Proposition 2: unique root of E[Y+] = ybar (Delta > 0)."""
    s = np.sqrt(Delta)
    k = lambda y: ((y - Delta / 2) * norm.cdf((y - Delta / 2) / s) + s * norm.pdf((y - Delta / 2) / s)) - y
    return brentq(k, 1e-300, 60.0)


# ---------------------------------------------------------------- intelligence design
def posterior_cov(Sigma, H, rho, iota):
    """S = (Sigma^{-1} + H' diag(rho*iota) H)^{-1}, computed as (I + Sigma H' D H)^{-1} Sigma
    (no inversion of the prior covariance)."""
    k = Sigma.shape[0]
    D = np.diag(rho * iota)
    return np.linalg.solve(np.eye(k) + Sigma @ H.T @ D @ H, Sigma)


def stage1_cost(iota, P, ybar0, Sigma, H, rho, alpha, beta, gamma):
    """Expected total cost C(iota, P) = sum iota + gamma P + (1/alpha) sum_i G(ybar_i - beta P, Delta_i)
    for L = I, Xi = 0 (prior covariance Sigma of theta, sources h_j' theta)."""
    S = posterior_cov(Sigma, H, rho, iota)
    Delta = np.clip(np.diag(Sigma) - np.diag(S), 0, None)
    return iota.sum() + gamma * P + G(ybar0 - beta * P, Delta).sum() / alpha


def stage1_grad(iota, P, ybar0, Sigma, H, rho, alpha, beta, gamma):
    """Right-hand gradient (Theorems 2(a) and 3(a))."""
    S = posterior_cov(Sigma, H, rho, iota)
    Delta = np.clip(np.diag(Sigma) - np.diag(S), 0, None)
    yb = ybar0 - beta * P
    q = q_hard(yb, Delta)
    SH = S @ H.T
    dDelta = rho[None, :] * SH ** 2
    g_iota = 1.0 - (q[:, None] * dDelta).sum(0) / (2 * alpha)
    g_P = gamma - beta / alpha * eta(yb, Delta).sum()
    return g_iota, g_P


def solve_stage1(ybar0, Sigma, H, rho, alpha, beta, gamma, allow_P=True, allow_I=True,
                 n_starts=6, seed=0):
    """Best of n_starts L-BFGS-B runs (a local method: returns the best solution found)."""
    m = H.shape[0]
    rng = np.random.default_rng(seed)

    def f2(z):
        iota = z[:m] if allow_I else np.zeros(m)
        P = z[m] if allow_P else 0.0
        return stage1_cost(iota, P, ybar0, Sigma, H, rho, alpha, beta, gamma)

    def j2(z):
        iota = z[:m] if allow_I else np.zeros(m)
        P = z[m] if allow_P else 0.0
        gi, gp = stage1_grad(iota, P, ybar0, Sigma, H, rho, alpha, beta, gamma)
        return np.concatenate([gi if allow_I else np.zeros(m), [gp if allow_P else 0.0]])

    bounds = [(0, None if allow_I else 0)] * m + [(0, None if allow_P else 0)]
    best = None
    for k in range(n_starts):
        z0 = np.concatenate([rng.exponential(2.0, m) * (k > 0), [rng.exponential(1.0) * (k > 0)]])
        if not allow_I:
            z0[:m] = 0
        if not allow_P:
            z0[m] = 0
        r = minimize(f2, z0, jac=j2, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=2000, ftol=1e-13, gtol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return dict(iota=best.x[:m], P=best.x[m], cost=best.fun)


def certificate(LSzH, rho, alpha, ybar0=None):
    """Proposition 3: coefficients c_j = rho_j sum_i w_i (L Sigma_z h_j)_i^2 / (2 alpha) with
    w_i = qbar(ybar_i(0)) (or 1 if ybar0 is None).  If max_j c_j <= 1, zero intelligence is
    optimal at every P (and under joint optimisation over P >= 0)."""
    w = np.ones(LSzH.shape[0]) if ybar0 is None else qbar(ybar0)
    return rho * (w[:, None] * LSzH ** 2).sum(0) / (2 * alpha)


# ---------------------------------------------------------------- concentrated (max-loss) attacker
def kappa_max(s, n):
    """kappa_n(s) = log E[exp(s M_n)], M_n = max of n iid standard normals."""
    if n == 1:
        return 0.5 * s * s
    f = lambda z: n * np.exp(s * z) * norm.pdf(z) * norm.cdf(z) ** (n - 1)
    return np.log(quad(f, -14, 14 + 2 * s, limit=400)[0])


def voi_single_limit(Delta, n, sigma2=1.0, alpha=1.0):
    """Large-K limit of the value of intelligence against a single-target (max-loss) attacker,
    n symmetric independent targets, common variance reduction Delta (Proposition 7)."""
    return n / alpha * (kappa_max(np.sqrt(sigma2), n) - kappa_max(np.sqrt(max(sigma2 - Delta, 0.0)), n))


def mean_max(n):
    return quad(lambda z: z * n * norm.pdf(z) * norm.cdf(z) ** (n - 1), -14, 14)[0]
