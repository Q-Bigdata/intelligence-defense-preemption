"""Sensitivity and robustness of the application (Table EC.6 and heterogeneous parameters).
Usage: python sensitivity.py <psd csv> <outdir>   (about 2 minutes)

Rows: one-at-a-time parameter changes; data and estimation variants (Ledoit-Wolf shrinkage, dropping
2003, dropping 2022-2024, linear detrending); and heterogeneous behavioural parameters (exporter-specific
phi_i or tau_i drawn as mean-one lognormal multiples of the baseline, 50 draws each).
"""
import sys, pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import application as A

SHORT = {'United States': 'US', 'European Union': 'EU'}


def evaluate(Su, share, prm, names, IC0=None, phi_vec=None, tau_vec=None):
    Lz, _, yb = A.setup(Su, share, prm, phi_vec, tau_vec)
    IC, _, _ = A.critical_error(Su, yb, Lz, prm)
    rb, _ = A.certified_rho(Su, yb, Lz, prm)
    cH = A.cost(np.zeros(len(share)), 0.0, Su, yb, Lz, prm)
    sHI = A.solve(Su, yb, Lz, prm, allow_P=False); sHP = A.solve(Su, yb, Lz, prm, allow_I=False)
    sHIP = A.solve(Su, yb, Lz, prm)
    mon = [SHORT.get(names[i], names[i]) for i in np.where(sHI['iota'] > 1e-6)[0]]
    return dict(saving_I_pct=100 * (cH - sHI['cost']) / cH, spend_HI=sHI['iota'].sum(),
                saving_P_pct=100 * (cH - sHP['cost']) / cH, saving_IP_pct=100 * (cH - sHIP['cost']) / cH,
                gain_IP_vs_P=sHP['cost'] - sHIP['cost'], spend_HIP=sHIP['iota'].sum(), P_HIP=sHIP['P'],
                rho_bar=rb, monitored=', '.join(mon) if mon else '--',
                top2_IC=', '.join(SHORT.get(names[i], names[i]) for i in np.argsort(-IC)[:2]),
                spearman_IC=np.nan if IC0 is None else spearmanr(IC, IC0).correlation, IC=IC)


def main(psd, outdir, ndraw=50):
    piv = A.load(psd); rows = []; het = []
    for com in A.EXP:
        mk = com.split(',')[0]
        prod, share = A.market(piv, com); names = list(prod.columns)
        u = A.anomalies(prod); Su = u.cov().values; base = dict(A.BASE)
        b0 = evaluate(Su, share, base, names); IC0 = b0.pop('IC')
        rows.append(dict(market=mk, group='baseline', variant='baseline', **b0))
        for par, vals in [('phi', [2.5, 10]), ('Lam', [5, 20]), ('tau', [0, 1.0]), ('rho', [25, 400, 1e4]),
                          ('alpha', [0.5, 2]), ('beta', [0.1, 0.5]), ('gamma', [0.5, 2])]:
            for v in vals:
                r = evaluate(Su, share, dict(base, **{par: v}), names, IC0); r.pop('IC')
                rows.append(dict(market=mk, group='parameter', variant=f'{par}={v:g}', **r))
        LW, delta = A.ledoit_wolf(u.values)
        data_var = [('Ledoit-Wolf shrinkage', LW)]
        keep = prod.index[prod.index != 2003]
        data_var.append(('drop 2003', A.anomalies(prod.loc[keep]).cov().values))
        keep = prod.index[prod.index <= 2021]
        data_var.append(('drop 2022-2024', A.anomalies(prod.loc[keep]).cov().values))
        data_var.append(('linear detrending', A.anomalies(prod, degree=1).cov().values))
        for lab, S in data_var:
            r = evaluate(S, share, base, names, IC0); r.pop('IC')
            if lab == 'Ledoit-Wolf shrinkage':
                r['LW_intensity'] = delta
            rows.append(dict(market=mk, group='data', variant=lab, **r))
        rng = np.random.default_rng(17)
        for which in ['phi', 'tau']:
            for d in range(ndraw):
                mult = np.exp(0.3 * rng.standard_normal(len(names)) - 0.045)
                kw = {'phi_vec': base['phi'] * mult} if which == 'phi' else {'tau_vec': base['tau'] * mult}
                r = evaluate(Su, share, base, names, IC0, **kw); r.pop('IC')
                het.append(dict(market=mk, which=which, draw=d, **r))
    df = pd.DataFrame(rows); hd = pd.DataFrame(het)
    out = pathlib.Path(outdir); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'app_sensitivity.csv', index=False); hd.to_csv(out / 'app_heterogeneous.csv', index=False)
    return df, hd


if __name__ == '__main__':
    df, hd = main(sys.argv[1], sys.argv[2])
    print(df.drop(columns=['spearman_IC']).round(3).to_string())
    print(hd.groupby(['market', 'which'])[['saving_I_pct', 'gain_IP_vs_P', 'spend_HI']].describe().round(3).T)
