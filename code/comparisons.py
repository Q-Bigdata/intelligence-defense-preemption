"""Finite-threat bounds, joint curvature and calibration checks for Sections 5, 7 and 8."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import application as app
import vi_model as vm


def finite_bounds():
    # Table EC.2 design. Evaluate the bound separately from the SAA simulation.
    n, sigma, alpha = 3, 1.0, 1.0
    k0 = vm.kappa_max(sigma, n)
    rows = []
    for d in (0.1, 0.25, 0.5, 0.75, 0.9):
        k = vm.kappa_max(math.sqrt(sigma**2 - d), n)
        limit = n * (k0 - k) / alpha
        ceiling = n * d / (2 * alpha)
        for K in (5, 20, 80):
            if alpha * K * math.exp(k0) < n:
                raise ValueError("The no-information relaxed solution must be feasible")
            c = math.log(n / (alpha * K)) - k
            z = c / math.sqrt(d)
            gap = n * (c * norm.cdf(z) + math.sqrt(d) * norm.pdf(z)) / alpha
            lower = limit - gap
            if not (gap >= 0 and lower > ceiling):
                raise ArithmeticError("Check the finite-threat comparison")
            rows.append(dict(K=K, Delta=d, lower=lower, upper=limit, gap_bound=gap,
                             multi_ceiling=ceiling, margin=lower-ceiling))
    return pd.DataFrame(rows).sort_values(['K', 'Delta'])


def curvature():
    # Proposition 4. Evaluate the Hessian directly along ybar = D/2.
    rows = []
    for D in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        root = math.sqrt(D)
        d1, d2 = (1-D)**2, -2*(1-D)**3
        gyy = math.exp(D/2) * norm.cdf(-root)
        gyd = -norm.pdf(0)/(2*root)
        gd, gdd = -0.25, norm.pdf(0)/(4*root)
        cii = gdd*d1**2 + gd*d2
        det = gyy*cii - (gyd*d1)**2
        if not (cii > 0 and gyy > 0 and det < 0):
            raise ArithmeticError("Curvature check failed")
        rows.append(dict(D=D, iota=D/(1-D), P=1-D/2, C_ii=cii, C_PP=gyy,
                         scaled_determinant=D*det, limit=-1/(8*math.pi)))
    return rows


def comparison(piv):
    params = app.BASE
    prod, share = app.market(piv, 'Wheat')
    S = app.anomalies(prod).cov().values
    L, _, a = app.setup(S, share, params)
    alpha, beta, gamma = (params[k] for k in ('alpha', 'beta', 'gamma'))
    p0 = math.log(beta*np.exp(a).sum()/(alpha*gamma))/beta
    highest = (a-beta*p0).max()
    hp = app.cost(np.zeros(len(a)), p0, S, a, L, params)
    h = app.cost(np.zeros(len(a)), 0, S, a, L, params)
    spending = pd.Series(0.0, index=prod.columns)
    spending.loc[['Australia', 'Ukraine']] = [0.104, 0.118]
    feasible = app.cost(spending.values, 4.908, S, a, L, params)
    if not (p0 > 0 and highest < 0 and feasible < hp
            and abs(hp - gamma*(p0 + 1/beta)) < 1e-10):
        raise ArithmeticError("Wheat benchmark check failed")
    return dict(P0=p0, max_index=highest, cost_HP=hp, cost_H=h,
                cost_feasible=feasible, gain_vs_HP=hp-feasible,
                pct_vs_HP=100*(1-feasible/hp), pct_vs_H=100*(1-feasible/h))


def rolling(piv):
    """Re-select the eight largest exporters using only the preceding five years."""
    rows = []
    for com, tag in app.TAG.items():
        sub = piv[piv.Commodity_Description == com]
        for t in range(2010, 2025):
            history = sub[sub.Market_Year.between(t-5, t-1)]
            by_country = history.groupby('Country_Name').Exports
            avg = by_country.mean().sort_values(ascending=False)
            names = list(avg.head(8).index)
            # Keep random draws paired with the baseline when the membership agrees.
            if set(names) == set(app.EXP[com]):
                names = app.EXP[com]
            prod = sub[sub.Market_Year.between(app.Y0, t)].pivot(
                index='Market_Year', columns='Country_Name', values='Production')[names]
            if not ((by_country.count()[names] == 5).all() and (prod.values > 0).all()):
                raise ValueError(f"Incomplete panel for {tag} in {t}")
            share = avg[names] / history.groupby('Market_Year').Exports.sum().mean()
            r = app.expanding(prod, share, app.BASE, first=t).iloc[0]
            rows.append(dict(market=tag, year=t, saving=r.loss_H-r.loss_HI,
                             predicted=r.pred_HI, spend=r.spend_HI, exporters='|'.join(names)))
    return pd.DataFrame(rows)


def main(data, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    piv = app.load(data)
    bounds = finite_bounds()
    bounds.to_csv(out/'finite_bounds.csv', index=False)
    report = dict(min_margin=bounds.margin.min(), curvature=curvature(),
                  wheat=comparison(piv), rolling={})
    years = rolling(piv)
    years.to_csv(out/'rolling_shares.csv', index=False)
    for tag, frame in years.groupby('market'):
        report['rolling'][tag] = dict(mean=frame.saving.mean(), positive=int((frame.saving > 1e-9).sum()),
                                      active=int((frame.spend > 1e-8).sum()), years=len(frame))
    (out/'comparisons.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
