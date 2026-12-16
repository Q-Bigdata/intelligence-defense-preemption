"""
Application: crop monitoring (intelligence), channel hardening and multilateral preemption
against strategic export restrictions in the world wheat and rice markets.

Data: USDA FAS Production, Supply and Distribution (PSD) database, file psd_grains_pulses.csv
(https://apps.fas.usda.gov/psdonline/downloads/psd_grains_pulses_csv.zip); the replication
package ships the wheat and rice production and export rows used here.

Usage:  python application.py <psd csv> <output folder> [--quick]
"""
import sys, json, pathlib, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm

EXP = {'Wheat': ['Russia', 'European Union', 'Australia', 'Canada', 'United States',
                 'Ukraine', 'Argentina', 'Kazakhstan'],
       'Rice, Milled': ['India', 'Thailand', 'Vietnam', 'Pakistan', 'Cambodia',
                        'United States', 'Burma', 'China']}
TAG = {'Wheat': 'wheat', 'Rice, Milled': 'rice'}
Y0, Y1 = 1999, 2024          # estimation window (EU-27 series starts in 1999)
SHARE_YEARS = (2020, 2024)   # export shares

BASE = dict(alpha=1.0, beta=0.25, gamma=1.0, phi=5.0, tau=0.5, Lam=10.0, rho=100.0)


# ------------------------------------------------------------------ data
def load(psd_path):
    psd = pd.read_csv(psd_path, dtype={'Commodity_Code': str})
    sub = psd[psd.Commodity_Description.isin(list(EXP)) &
              psd.Attribute_Description.isin(['Production', 'Exports'])]
    return sub.pivot_table(index=['Commodity_Description', 'Country_Name', 'Market_Year'],
                           columns='Attribute_Description', values='Value').reset_index()


def anomalies(prod, years=None, degree=2):
    """log production minus a country-specific polynomial trend (degree 1 or 2) fitted on `years`."""
    lp = np.log(prod)
    yrs = lp.index.values if years is None else np.asarray(years)
    tc = (lp.index.values - 2011.5) / 10
    X = np.column_stack([tc ** k for k in range(degree + 1)])
    fit = np.isin(lp.index.values, yrs)
    b = np.linalg.lstsq(X[fit], lp.values[fit], rcond=None)[0]
    return pd.DataFrame(lp.values - X @ b, index=lp.index, columns=lp.columns)


def market(piv, com):
    cs = EXP[com]
    p = piv[(piv.Commodity_Description == com) & piv.Country_Name.isin(cs) &
            piv.Market_Year.between(Y0, Y1)]
    prod = p.pivot(index='Market_Year', columns='Country_Name', values='Production')[cs]
    w = piv[(piv.Commodity_Description == com) & piv.Market_Year.between(*SHARE_YEARS)]
    tot = w.groupby('Market_Year').Exports.sum().mean()
    share = w[w.Country_Name.isin(cs)].groupby('Country_Name').Exports.mean()[cs] / tot
    return prod, share


def ledoit_wolf(U):
    """Ledoit-Wolf (2004) shrinkage of the sample covariance towards a scaled identity."""
    X = U - U.mean(0); T, n = X.shape
    S = X.T @ X / T
    m = np.trace(S) / n
    d2 = ((S - m * np.eye(n)) ** 2).sum()
    b2 = sum(((np.outer(x, x) - S) ** 2).sum() for x in X) / T ** 2
    b2 = min(b2, d2)
    return (b2 / d2) * m * np.eye(n) + (1 - b2 / d2) * S, b2 / d2


# ------------------------------------------------------------------ model mapping
def setup(Sigma_u, share, prm, phi_vec=None, tau_vec=None):
    """theta_i = mu_i - phi_i u_i + xi_i; source j observes u_j.  Returns L, Sigma_theta, ybar(0)."""
    n = len(share)
    phi = np.full(n, prm['phi']) if phi_vec is None else np.asarray(phi_vec)
    tau = np.full(n, prm['tau']) if tau_vec is None else np.asarray(tau_vec)
    Lz = -np.diag(phi)
    Sig_theta = Lz @ Sigma_u @ Lz.T + np.diag(tau ** 2)
    ybar0 = np.log(prm['Lam'] * np.asarray(share)) + np.diag(Sig_theta) / 2
    return Lz, Sig_theta, ybar0


def Delta_of(iota, Sigma_u, Lz, rho):
    Sz = vm.posterior_cov(Sigma_u, np.eye(len(iota)), np.full(len(iota), rho), iota)
    return np.clip(np.diag(Lz @ (Sigma_u - Sz) @ Lz.T), 0, None), Sz


def cost(iota, P, Sigma_u, ybar0, Lz, prm):
    D, _ = Delta_of(iota, Sigma_u, Lz, prm['rho'])
    return iota.sum() + prm['gamma'] * P + vm.G(ybar0 - prm['beta'] * P, D).sum() / prm['alpha']


def grad(iota, P, Sigma_u, ybar0, Lz, prm):
    D, Sz = Delta_of(iota, Sigma_u, Lz, prm['rho'])
    yb = ybar0 - prm['beta'] * P
    q = vm.q_hard(yb, D)
    C = Lz @ Sz
    gi = 1.0 - prm['rho'] * (q[:, None] * C ** 2).sum(0) / (2 * prm['alpha'])
    gp = prm['gamma'] - prm['beta'] / prm['alpha'] * vm.eta(yb, D).sum()
    return gi, gp


def solve(Sigma_u, ybar0, Lz, prm, allow_I=True, allow_P=True, effort='full', seed=1, diag=False):
    """Multistart L-BFGS-B over (iota, P) >= 0.  Starts: the origin; 'lump' starts that concentrate
    spending on one source at three intensities (posterior variance of that source cut by a factor
    2, 11 or 101), each paired with P = 0 and, when enabled, half the threat-cap level; a grid of fixed-P starts;
    and random starts.  effort='quick' keeps the origin, the middle lump intensity and 3 random starts."""
    n = len(ybar0)
    rng = np.random.default_rng(seed)
    rho = prm['rho']; sd2 = np.diag(Sigma_u)
    Pcap = max(ybar0.max(), 0) / prm['beta']
    kap = [1.0, 10.0, 100.0] if effort == 'full' else [10.0]
    Ps = [0.0, 0.5 * Pcap] if (allow_P and effort == 'full') else [0.0]
    starts = [np.zeros(n + 1)]
    if allow_I:
        for j in range(n):
            for k in kap:
                for P in Ps:
                    z = np.zeros(n + 1); z[j] = k / (rho * sd2[j]); z[n] = P; starts.append(z)
    if allow_P and effort == 'full':
        for P in np.linspace(0, Pcap, 6)[1:]:
            z = np.zeros(n + 1); z[n] = P; starts.append(z)
    for _ in range(8 if effort == 'full' else 3):
        z = np.concatenate([rng.exponential(1.0, n) / (rho * sd2), [rng.uniform(0, Pcap)]]); starts.append(z)
    if not allow_I:
        starts = [np.concatenate([np.zeros(n), s[n:]]) for s in starts]
    if not allow_P:
        starts = [np.concatenate([s[:n], [0.0]]) for s in starts]
    f = lambda z: cost(z[:n], z[n], Sigma_u, ybar0, Lz, prm)

    def j(z):
        gi, gp = grad(z[:n], z[n], Sigma_u, ybar0, Lz, prm)
        return np.concatenate([gi * allow_I, [gp * allow_P]])
    bnds = [(0, None if allow_I else 0)] * n + [(0, None if allow_P else 0)]
    res = []
    for z0 in starts:
        r = minimize(f, z0, jac=j, method='L-BFGS-B', bounds=bnds,
                     options=dict(maxiter=5000, ftol=1e-15, gtol=1e-11))
        res.append(r)
    vals = np.array([r.fun for r in res]); best = res[int(vals.argmin())]
    out = dict(iota=best.x[:n] * allow_I, P=float(best.x[n]) * allow_P, cost=float(best.fun))
    if diag:
        # distinct local solutions: cost differences above 1e-7
        u = np.unique(np.round(vals, 7))
        out['diag'] = dict(n_starts=len(res), n_distinct=int(len(u)), share_at_best=float((vals - vals.min() < 1e-7).mean()),
                           worst_minus_best=float(vals.max() - vals.min()),
                           max_proj_grad=float(proj_grad(best.x, j(best.x), allow_I, allow_P)))
    return out


def proj_grad(z, g, allow_I, allow_P):
    pg = np.where(z > 1e-12, g, np.minimum(g, 0))
    mask = np.array([allow_I] * (len(z) - 1) + [allow_P])
    return np.abs(pg[mask]).max() if mask.any() else 0.0


def critical_error(Sigma_u, ybar0, Lz, prm):
    """Corollary 2: source j is activated at the margin iff rho_j IC_j(0) > 2 alpha, with
    IC_j(0) = sum_i q(ybar_i, 0) (L Sigma_u e_j)_i^2 and q(., 0) the right limit.  Returns IC_j(0),
    the marginal threshold rho_j^dagger and the corresponding error s.d. 1/sqrt(rho_j^dagger)."""
    q0 = vm.q_hard(ybar0, np.zeros_like(ybar0))
    C = Lz @ Sigma_u
    IC = (q0[:, None] * C ** 2).sum(0)
    rho_star = 2 * prm['alpha'] / np.maximum(IC, 1e-300)
    return IC, rho_star, 1 / np.sqrt(rho_star)


def certified_rho(Sigma_u, ybar0, Lz, prm):
    """Proposition 3: for rho <= rho_bar, zero monitoring is optimal at every P >= 0."""
    c = vm.certificate(Lz @ Sigma_u, np.ones(len(ybar0)), prm['alpha'], ybar0)
    return 1.0 / c.max(), c


# ------------------------------------------------------------------ realised evaluation (LOYO and expanding window)
def realised_losses(u_t, Su, share, prm, policies, rng, nsim=400):
    """Realised second-stage loss + first-stage spending of each policy {name: (iota, P)} in a year
    with anomaly vector u_t, the attacker's residual xi integrated out, monitoring noise simulated."""
    n = len(share); Lz, Sig_theta, ybar0 = setup(Su, share, prm)
    Lam_s = prm['Lam'] * np.asarray(share)
    out = {}
    for name, (iota, P) in policies.items():
        c_real = Lam_s * np.exp(-prm['phi'] * u_t + prm['tau'] ** 2 / 2 - prm['beta'] * P) / prm['alpha']
        if name == 'perfect':
            y = np.log(Lam_s) - prm['phi'] * u_t + prm['tau'] ** 2 / 2 - prm['beta'] * P
            x = np.maximum(y, 0) / prm['alpha']
            out[name] = (c_real * np.exp(-prm['alpha'] * x)).sum() + x.sum() + prm['gamma'] * P
            continue
        prec = prm['rho'] * iota
        if prec.max() <= 0:
            x = np.maximum(ybar0 - prm['beta'] * P, 0) / prm['alpha']
            out[name] = (c_real * np.exp(-prm['alpha'] * x)).sum() + x.sum() + prm['gamma'] * P
            continue
        act = prec > 0
        Sz = vm.posterior_cov(Su, np.eye(n), np.full(n, prm['rho']), iota)
        Ha = np.eye(n)[act]
        K = Su @ Ha.T @ np.linalg.inv(Ha @ Su @ Ha.T + np.diag(1 / prec[act]))
        var_post = np.diag(Lz @ Sz @ Lz.T) + prm['tau'] ** 2
        s = u_t[act] + rng.standard_normal((nsim, act.sum())) / np.sqrt(prec[act])
        y = np.log(Lam_s) + (s @ K.T) * (-prm['phi']) + var_post / 2 - prm['beta'] * P
        x = np.maximum(y, 0) / prm['alpha']
        out[name] = float(((c_real * np.exp(-prm['alpha'] * x)).sum(1) + x.sum(1)).mean()) + iota.sum() + prm['gamma'] * P
    return out


def loyo(prod, share, prm, degree=2):
    """Leave-one-year-out: trend, covariance and policies estimated without the held-out year."""
    years = prod.index.values
    rows = []
    for t in years:
        others = years[years != t]
        u_all = anomalies(prod, others, degree)
        Su = u_all.loc[others].cov().values
        Lz, _, yb = setup(Su, share, prm)
        sHP = solve(Su, yb, Lz, prm, allow_I=False, effort='quick')
        threshold, _ = certified_rho(Su, yb, Lz, prm)
        # Proposition 3 applies at every P. Reuse the identical comparator
        # policies so independent solver tolerances cannot create a gain.
        if prm['rho'] <= threshold:
            sHI = dict(iota=np.zeros(len(share)), P=0.0,
                       cost=cost(np.zeros(len(share)), 0, Su, yb, Lz, prm))
            sHIP = sHP
        else:
            sHI = solve(Su, yb, Lz, prm, allow_P=False, effort='quick')
            sHIP = solve(Su, yb, Lz, prm, effort='quick')
        u_t = u_all.loc[t].values
        rng = np.random.default_rng(int(t))
        n = len(share)
        pol = {'H': (np.zeros(n), 0.0), 'perfect': (np.zeros(n), 0.0), 'HI': (sHI['iota'], 0.0),
               'HP': (np.zeros(n), sHP['P']), 'HIP': (sHIP['iota'], sHIP['P'])}
        L = realised_losses(u_t, Su, share, prm, pol, rng)
        D_perf = np.diag(Lz @ Su @ Lz.T)
        # per-exporter component of the perfect-information saving
        Lam_s = prm['Lam'] * np.asarray(share)
        c_real = Lam_s * np.exp(-prm['phi'] * u_t + prm['tau'] ** 2 / 2) / prm['alpha']
        x0 = np.maximum(yb, 0) / prm['alpha']; xp = np.maximum(np.log(Lam_s) - prm['phi'] * u_t + prm['tau'] ** 2 / 2, 0) / prm['alpha']
        comp = c_real * np.exp(-prm['alpha'] * x0) + x0 - c_real * np.exp(-prm['alpha'] * xp) - xp
        rows.append(dict(year=int(t), **{f'loss_{k}': v for k, v in L.items()},
                         rho_bar=float(threshold),
                         pred_perfect=float(vm.Psi(yb, D_perf).sum() / prm['alpha']),
                         pred_HI=float(cost(np.zeros(n), 0, Su, yb, Lz, prm) - sHI['cost']),
                         pred_HIP_vs_HP=float(sHP['cost'] - sHIP['cost']),
                         spend_HI=float(sHI['iota'].sum()), P_HP=sHP['P'], P_HIP=sHIP['P'],
                         **{f'comp_{e}': float(c) for e, c in zip(prod.columns, comp)},
                         **{f'u_{e}': float(v) for e, v in zip(prod.columns, u_t)}))
    return pd.DataFrame(rows)


def expanding(prod, share, prm, first=2010):
    """Expanding-window evaluation using earlier production data and caller-supplied export shares."""
    years = prod.index.values; rows = []
    for t in years[years >= first]:
        past = years[years < t]
        u_all = anomalies(prod.loc[years <= t], past, degree=1)
        Su = u_all.loc[past].cov().values
        Lz, _, yb = setup(Su, share, prm)
        sHI = solve(Su, yb, Lz, prm, allow_P=False, effort='quick')
        n = len(share)
        L = realised_losses(u_all.loc[t].values, Su, share, prm,
                            {'H': (np.zeros(n), 0.0), 'perfect': (np.zeros(n), 0.0), 'HI': (sHI['iota'], 0.0)},
                            np.random.default_rng(int(t)))
        rows.append(dict(year=int(t), **{f'loss_{k}': v for k, v in L.items()},
                         pred_perfect=float(vm.Psi(yb, np.diag(Lz @ Su @ Lz.T)).sum() / prm['alpha']),
                         pred_HI=float(cost(np.zeros(n), 0, Su, yb, Lz, prm) - sHI['cost']), spend_HI=float(sHI['iota'].sum())))
    return pd.DataFrame(rows)


def gaussian_benchmark(Su, share, prm, nsim=20000, seed=3):
    """Distribution of the perfect-information saving if anomalies were exactly N(0, Su): its simulated
    mean, median and 10/90% quantiles, for comparison with the realised held-out savings."""
    n = len(share); Lz, _, yb = setup(Su, share, prm)
    rng = np.random.default_rng(seed)
    u = rng.multivariate_normal(np.zeros(n), Su, nsim)
    Lam_s = prm['Lam'] * np.asarray(share)
    xi = rng.standard_normal((nsim, n)) * prm['tau']
    # saving conditional on u (xi integrated): matches realised_losses
    c = Lam_s * np.exp(-prm['phi'] * u + prm['tau'] ** 2 / 2) / prm['alpha']
    x0 = np.maximum(yb, 0) / prm['alpha']; xp = np.maximum(np.log(Lam_s) - prm['phi'] * u + prm['tau'] ** 2 / 2, 0) / prm['alpha']
    sav = (c * np.exp(-prm['alpha'] * x0) + x0 - c * np.exp(-prm['alpha'] * xp) - xp).sum(1)
    return dict(mean=float(sav.mean()), median=float(np.median(sav)), q10=float(np.quantile(sav, .1)),
                q90=float(np.quantile(sav, .9)), share_pos=float((sav > 1e-12).mean()))


# ------------------------------------------------------------------ diagnostics and bootstrap
def diagnostics(u):
    rows = []
    for c in u.columns:
        x = u[c].values
        rows.append(dict(exporter=c, sd=x.std(ddof=1), skew=stats.skew(x), exkurt=stats.kurtosis(x),
                         jb_p=stats.jarque_bera(x).pvalue, sw_p=stats.shapiro(x).pvalue,
                         ac1=np.corrcoef(x[:-1], x[1:])[0, 1], min=x.min(), year_min=int(u.index[x.argmin()])))
    return pd.DataFrame(rows)


def bootstrap(u, share, prm, B=200, seed=11, rhos=(100.0, 1000.0)):
    rng = np.random.default_rng(seed); T, n = u.shape
    out = []
    for b in range(B):
        Ub = u.values[rng.integers(0, T, T)]
        Su = np.cov(Ub.T)
        Lz, _, yb = setup(Su, share, prm)
        _, _, err = critical_error(Su, yb, Lz, prm)
        rb, _ = certified_rho(Su, yb, Lz, prm)
        row = dict(b=b, rho_bar=rb, **{f'err_{e}': v for e, v in zip(u.columns, err)})
        for r in rhos:
            pr = dict(prm, rho=r)
            s = solve(Su, yb, Lz, pr, allow_P=False, effort='quick', seed=b)
            for e, v in zip(u.columns, s['iota']):
                row[f'sel{int(r)}_{e}'] = float(v > 1e-6)
            row[f'spend{int(r)}'] = float(s['iota'].sum())
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ main
def run_market(prod, share, prm, tag, outdir, quick=False):
    u = anomalies(prod); Su = u.cov().values
    Lz, Sig_theta, ybar0 = setup(Su, share, prm)
    IC, rho_star, err_star = critical_error(Su, ybar0, Lz, prm)
    rho_bar, cert_c = certified_rho(Su, ybar0, Lz, prm)
    sol_HI = solve(Su, ybar0, Lz, prm, allow_P=False, diag=True)
    sol_HP = solve(Su, ybar0, Lz, prm, allow_I=False, diag=True)
    sol_HIP = solve(Su, ybar0, Lz, prm, diag=True)
    c_H = cost(np.zeros(len(share)), 0.0, Su, ybar0, Lz, prm)
    D_opt, _ = Delta_of(sol_HIP['iota'], Su, Lz, prm['rho'])
    ex = list(prod.columns)
    tab = pd.DataFrame(dict(exporter=ex, export_share=np.asarray(share), sd_u=np.sqrt(np.diag(Su)),
                            ybar0=ybar0, intel_centrality=IC, critical_rho=rho_star, critical_error_sd=err_star,
                            cert_coef_at_rho=prm['rho'] * cert_c, iota_HI=sol_HI['iota'], iota_HIP=sol_HIP['iota'],
                            learnable_var=np.diag(Lz @ Su @ Lz.T), Delta_HIP=D_opt))
    tab.to_csv(outdir / f'app_{tag}_exporters.csv', index=False)
    u.to_csv(outdir / f'app_{tag}_anomalies.csv')
    u.corr().to_csv(outdir / f'app_{tag}_corr.csv')
    diagnostics(u).to_csv(outdir / f'app_{tag}_diagnostics.csv', index=False)
    # monitoring-productivity sweep with spending, savings and gains
    sw = []
    for r in np.geomspace(10, 1e6, 21):
        pr = dict(prm, rho=float(r))
        sHI = solve(Su, ybar0, Lz, pr, allow_P=False, effort='quick' if quick else 'full')
        sHIP = solve(Su, ybar0, Lz, pr, effort='quick' if quick else 'full')
        sw.append(dict(rho=float(r), err_sd_unit=1 / np.sqrt(r), spend_HI=float(sHI['iota'].sum()),
                       saving_HI=float(c_H - sHI['cost']), spend_HIP=float(sHIP['iota'].sum()), P_HIP=sHIP['P'],
                       gain_HIP_vs_HP=float(sol_HP['cost'] - sHIP['cost']), n_monitored_HI=int((sHI['iota'] > 1e-6).sum()),
                       certified_zero=bool(r <= rho_bar),
                       **{f'iota_{e}': float(v) for e, v in zip(ex, sHI['iota'])}))
    pd.DataFrame(sw).to_csv(outdir / f'app_{tag}_rho_sweep.csv', index=False)
    # preemption-cost sweep
    gs = []
    for g in np.geomspace(0.25, 8, 21):
        pr = dict(prm, gamma=float(g))
        s = solve(Su, ybar0, Lz, pr, effort='quick' if quick else 'full')
        gs.append(dict(gamma=float(g), intel_total=float(s['iota'].sum()), P=s['P'], cost=s['cost']))
    pd.DataFrame(gs).to_csv(outdir / f'app_{tag}_gamma_sweep.csv', index=False)
    # (phi, rho) break-even map for the value of monitoring under H+I
    phis = np.array([1, 2, 3, 5, 7.5, 10, 15]); rhos = np.geomspace(10, 1e5, 13)
    bm = []
    for ph in phis:
        prp = dict(prm, phi=float(ph)); Lp, _, ybp = setup(Su, share, prp)
        rb, _ = certified_rho(Su, ybp, Lp, prp); _, rs, _ = critical_error(Su, ybp, Lp, prp)
        cHp = cost(np.zeros(len(share)), 0, Su, ybp, Lp, prp)
        for r in rhos:
            s = solve(Su, ybp, Lp, dict(prp, rho=float(r)), allow_P=False, effort='quick')
            bm.append(dict(phi=float(ph), rho=float(r), spend=float(s['iota'].sum()), saving=float(cHp - s['cost']),
                           saving_pct=float(100 * (cHp - s['cost']) / cHp), rho_bar=rb, rho_dagger_min=float(rs.min())))
    pd.DataFrame(bm).to_csv(outdir / f'app_{tag}_breakeven.csv', index=False)
    lo = loyo(prod, share, prm); lo.to_csv(outdir / f'app_{tag}_loyo.csv', index=False)
    ew = expanding(prod, share, prm); ew.to_csv(outdir / f'app_{tag}_expanding.csv', index=False)
    gb = gaussian_benchmark(Su, share, prm)
    bs = bootstrap(u, share, prm, B=60 if quick else 200); bs.to_csv(outdir / f'app_{tag}_bootstrap.csv', index=False)
    s_perf = lo.loss_H - lo.loss_perfect
    return dict(cost_H=float(c_H), cost_HI=sol_HI['cost'], cost_HP=sol_HP['cost'], cost_HIP=sol_HIP['cost'],
                P_HP=sol_HP['P'], P_HIP=sol_HIP['P'], intel_HI=float(sol_HI['iota'].sum()),
                intel_HIP=float(sol_HIP['iota'].sum()), rho_bar=float(rho_bar), rho_dagger_min=float(rho_star.min()),
                diag_HI=sol_HI['diag'], diag_HP=sol_HP['diag'], diag_HIP=sol_HIP['diag'],
                gaussian_benchmark=gb, loyo_mean_saving_perfect=float(s_perf.mean()),
                loyo_median_saving_perfect=float(s_perf.median()), loyo_mean_pred_perfect=float(lo.pred_perfect.mean()),
                T=int(len(u)), covered_share=float(np.asarray(share).sum()))


def main(psd_path, outdir, quick=False):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    piv = load(psd_path); prm = dict(BASE); summary = {}
    for com in EXP:
        t0 = time.time()
        prod, share = market(piv, com)
        summary[TAG[com]] = run_market(prod, share, prm, TAG[com], outdir, quick)
        summary[TAG[com]]['seconds'] = time.time() - t0
    json.dump(dict(params=prm, results=summary), open(outdir / 'app_summary.json', 'w'), indent=1)
    return summary


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1], sys.argv[2], '--quick' in sys.argv), indent=1))
