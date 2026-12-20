"""Write the LaTeX tables of the electronic companion.
Usage: python make_tables.py <results folder> <tables outdir>"""
import sys, json, pathlib
import numpy as np
import pandas as pd

SHORT = {'United States': 'US', 'European Union': 'EU'}


def f(x, d=3):
    s = f"{x:.{d}f}"
    return s.replace('-', '$-$') if x < 0 and float(s) != 0 else s.lstrip('-') if float(s) == 0 else s


def sci(x):
    if x == 0:
        return '0'
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def verify_table(src):
    rows = json.load(open(src / 'verify_theory.json'))
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Numerical checks of the theory (code: \texttt{verify\_theory.py}). MC: Monte Carlo; FD: central finite differences; QUAD: quadrature; GRID: exhaustive grid; OPT: numerical optimization.}\label{tab:verify}",
             r"\begin{tabular}{p{11.6cm}lr}\toprule", r"Check & Method & Value \\ \midrule"]
    nice = [r"$G$ in \eqref{M-eq:G} vs.\ simulation, 28 $(\bar y,\Delta)$ pairs, $4\times10^5$ draws each: max $|z|$",
            r"\quad same: max relative error",
            r"$\min\Psi$ on an $801\times200$ grid of $\bar y\in[-8,8]$, $\Delta\in(0,8]$ (rounding level)",
            r"$\max\Psi/(\Delta/2)$ on the same grid (Proposition~\ref{M-prop:props}(a): $<1$; equals 1 to three decimals)",
            r"$\Psi$ nondecreasing in $\bar y$ on the grid", r"$\Psi$ increasing in $\Delta$ on the grid",
            r"$\partial\Psi/\partial\Delta=q/2$, 15 points: max absolute error",
            r"$\partial G/\partial\bar y=\eta$, 15 points: max absolute error",
            r"Identity \eqref{M-eq:dalpha}, 15 points: max absolute error",
            r"Integral representation \eqref{M-eq:Psiint}, 6 points: max absolute error",
            r"Convex part of $\Psi(\bar y,\cdot)$ ends at $\Delta=-2\bar y$ (4 values of $\bar y<0$; grid step $2\times10^{-4}$): max deviation",
            r"$\eta$ nonincreasing in $\Delta$ on a grid", r"$\eta$ nondecreasing in $\bar y$ on a grid",
            r"Hessian of $G$ (Proposition~\ref{M-prop:noncvx}), 12 points: max absolute error",
            r"$\max\det\nabla^2G$ on a $401\times400$ grid (Proposition~\ref{M-prop:noncvx}: $<0$; rounding level)",
            r"$\max_\Delta\bar y^\dagger(\Delta)-1/\pi$ on a grid (Proposition~\ref{M-prop:alpha})",
            r"$\arg\max_\Delta\bar y^\dagger(\Delta)-2/\pi$ (grid step $5\times10^{-4}$)",
            r"Full game ($n=4$, $k=3$, $J=2$, general $L$, $\Xi\neq0$, $P>0$), second-stage cost, $10^6$ draws: (simulation $-$ closed form)/s.e.",
            r"\quad same, value of intelligence: (simulation $-$ closed form)/s.e.",
            r"Gradient of $C$ (Theorems~\ref{M-thm:design}(a), \ref{M-thm:preempt}(a)) vs.\ finite differences: max absolute error",
            r"Variance target of Corollary~\ref{M-cor:target} (high-threat limit), 3 cases: max absolute error",
            r"Bound of Proposition~\ref{M-prop:cert}, 200 random designs: $\max(\VOI-\text{bound})$ ($\le0$)"]
    for r, txt in zip(rows, nice):
        v = r['value']
        if r['check'].endswith('(1 = yes)'):
            val = 'holds' if v == 1 else 'fails'
        elif abs(v) >= 1e-3 or v == 0:
            val = f(v, 3)
        else:
            val = sci(v)
        if 'E2E' in r['check']:
            txt += ' [' + r['note'].replace('simulated', 'sim.').replace('closed form', 'c.f.') + ']'
        lines.append(f"{txt} & {r['method']} & {val} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def robust_table(src):
    r = pd.DataFrame(json.load(open(src / 'robust_concentrated.json'))['rows'])
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Value of intelligence ($\alpha\cdot$VOI) against a single-target attacker ($n=3$, $\sigma^2=1$, $\alpha=1$). Finite $K$: sample-average approximation with 300 posterior draws, decisions optimized on 4{,}000 draws and evaluated on an independent set of 20{,}000; standard errors are across posterior draws, conditional on the inner samples. Limit: Proposition~\ref{M-prop:single}. Multi-front: Theorem~\ref{M-thm:voi} with $\bar y=\ln(\alpha K)+\sigma^2/2$.}\label{tab:robust}",
             r"\begin{tabular}{rrrrrrr}\toprule",
             r"$K$ & $\Delta$ & single-target & s.e. & limit $K\to\infty$ & multi-front & limit/multi-front \\ \midrule"]
    for _, x in r.iterrows():
        lines.append(f"{x.K:g} & {x.Delta:g} & {x.VOI_single:.3f} & {x.se:.3f} & {x.VOI_single_limit:.3f} & {x.VOI_multi:.3f} & {x.VOI_single_limit / x.VOI_multi:.2f} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def exporter_table(src):
    lines = [r"\begin{table}[h]\centering\footnotesize",
             r"\caption{Exporter-level results at baseline parameters. $\mathrm{IC}_j(0)$: intelligence centrality at zero spending; critical error $1/\sqrt{\rho_j^\dagger}$ (Corollary~\ref{M-cor:activate}) with a 90\% bootstrap interval (200 resamples of years); $c_j$: certificate coefficient $\rho\,\bar c_j/(2\alpha)$ of Proposition~\ref{M-prop:cert} at $\rho=100$; $\iota^{HI}$, $\iota^{HIP}$: optimal monitoring without and with preemption. All entries are computed from unrounded data.}\label{tab:exporters}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrlrrr}\toprule",
             r"Market & Exporter & Share & s.d.\ $u$ & $\bar y_i(0)$ & $\mathrm{IC}_j(0)$ & Critical error [90\% int.] & $c_j$ & $\iota^{HI}$ & $\iota^{HIP}$ \\ \midrule"]
    for tag, name in [('wheat', 'Wheat'), ('rice', 'Rice')]:
        t = pd.read_csv(src / 'app_out' / f'app_{tag}_exporters.csv')
        bs = pd.read_csv(src / 'app_out' / f'app_{tag}_bootstrap.csv')
        for k, x in t.iterrows():
            lo, hi = bs[f'err_{x.exporter}'].quantile([0.05, 0.95])
            lines.append(f"{name if k == 0 else ''} & {SHORT.get(x.exporter, x.exporter)} & {x.export_share:.3f} & {x.sd_u:.3f} & {f(x.ybar0, 2)} & {sci(x.intel_centrality)} & {x.critical_error_sd:.3f} [{lo:.3f}, {hi:.3f}] & {x.cert_coef_at_rho:.3f} & {x.iota_HI:.3f} & {x.iota_HIP:.3f} \\\\")
        if tag == 'wheat':
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def sens_table(src):
    s = pd.read_csv(src / 'app_out' / 'app_sensitivity.csv')
    pname = {'phi': r'\varphi', 'Lam': r'\lambda', 'tau': r'\tau', 'rho': r'\rho', 'alpha': r'\alpha', 'beta': r'\beta', 'gamma': r'\gamma'}

    def lab(v):
        if '=' in v:
            p, val = v.split('=')
            num = float(val)
            sval = f"{int(num):,}".replace(',', '{,}') if num >= 1000 and num.is_integer() else f"{num:g}"
            return f"${pname[p]}={sval}$"
        return v.replace('Ledoit-Wolf', 'Ledoit--Wolf').replace('2022-2024', '2022--2024')
    lines = [r"\begin{table}[p]\centering\footnotesize",
             r"\caption{Sensitivity and robustness. Savings are percentages of the hardening-only cost with monitoring (H+I), preemption (H+P), and both (H+I+P); ``gain'' is the cost reduction of H+I+P relative to H+P in levels; $\bar\rho$ is the certified productivity of Proposition~\ref{M-prop:cert}; ``monitored'' lists exporters monitored under H+I.}\label{tab:sens}",
             r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.92}",
             r"\begin{tabular}{llrrrrrrr>{\raggedright\arraybackslash}p{4.5cm}}\toprule",
             r"Market & Variant & H+I & H+P & H+I+P & Gain & $\iota^{HIP}$ & $P^{HIP}$ & $\bar\rho$ & Monitored (H+I) \\ \midrule"]
    prev = None
    for _, x in s.iterrows():
        if prev is not None and x.market != prev:
            lines.append(r"\midrule")
        prev = x.market
        lines.append(f"{x.market} & {lab(x.variant)} & {x.saving_I_pct:.1f} & {x.saving_P_pct:.1f} & {x.saving_IP_pct:.1f} & {x.gain_IP_vs_P:.3f} & {x.spend_HIP:.3f} & {x.P_HIP:.2f} & {x.rho_bar:.1f} & {x.monitored} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def loyo_table(src):
    ref_rho = json.loads((src / 'app_out' / 'app_summary.json').read_text())['params']['rho']
    lines = [r"\begin{table}[h]\centering\footnotesize",
             r"\caption{Out-of-sample evaluation. Realized savings are model cost differences at held-out harvest anomalies. Predicted savings are expectations under the corresponding fit. Both designs fix the exporter list and shares at 2020--2024 values. Leave-one-year-out uses 26 years and quadratic trends. The expanding window uses linear trends fitted on prior years for 2010--2024. Standard errors are in parentheses.}\label{tab:loyo}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lllrrrrr}\toprule",
             r"Market & Design & Policy vs.\ comparator & Realized mean & Median & Excl.\ 2003 & Predicted & Share $>0$ \\ \midrule"]
    for tag, name in [('wheat', 'Wheat'), ('rice', 'Rice')]:
        lo = pd.read_csv(src / 'app_out' / f'app_{tag}_loyo.csv')
        ew = pd.read_csv(src / 'app_out' / f'app_{tag}_expanding.csv')
        certified = lo.rho_bar >= ref_rho
        if not ((lo.loss_H[certified] == lo.loss_HI[certified]).all() and
                (lo.loss_HP[certified] == lo.loss_HIP[certified]).all()):
            raise ValueError("Certified zero-monitoring folds must reuse comparator policies")
        specs = [('LOYO', 'perfect monitoring vs.\\ H', lo, lo.loss_H - lo.loss_perfect, lo.pred_perfect),
                 ('LOYO', 'H+I vs.\\ H (net of spending)', lo, lo.loss_H - lo.loss_HI, lo.pred_HI),
                 ('LOYO', 'H+I+P vs.\\ H+P (net)', lo, lo.loss_HP - lo.loss_HIP, lo.pred_HIP_vs_HP),
                 ('expanding', 'perfect monitoring vs.\\ H', ew, ew.loss_H - ew.loss_perfect, ew.pred_perfect),
                 ('expanding', 'H+I vs.\\ H (net)', ew, ew.loss_H - ew.loss_HI, ew.pred_HI)]
        for k, (des, pol, d, x, pr) in enumerate(specs):
            ex = x[d.year != 2003]
            se = x.std() / np.sqrt(len(x)); se2 = ex.std() / np.sqrt(len(ex))
            lines.append(f"{name if k == 0 else ''} & {des} & {pol} & {f(x.mean(), 2)} ({se:.2f}) & {f(x.median(), 2)} & {f(ex.mean(), 2)} ({se2:.2f}) & {f(pr.mean(), 2)} & {(x > 1e-9).mean():.2f} \\\\")
        if tag == 'wheat':
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def diag_table(src):
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Production anomalies, 1999--2024: standard deviation, skewness, excess kurtosis, Jarque--Bera and Shapiro--Wilk $p$-values, first-order autocorrelation, and the year of the largest shortfall.}\label{tab:diag}",
             r"\begin{tabular}{llrrrrrrr}\toprule",
             r"Market & Exporter & s.d. & Skew. & Ex.\ kurt. & JB $p$ & SW $p$ & AC(1) & Min.\ (year) \\ \midrule"]
    for tag, name in [('wheat', 'Wheat'), ('rice', 'Rice')]:
        d = pd.read_csv(src / 'app_out' / f'app_{tag}_diagnostics.csv')
        for k, x in d.iterrows():
            lines.append(f"{name if k == 0 else ''} & {SHORT.get(x.exporter, x.exporter)} & {x.sd:.3f} & {f(x['skew'], 2)} & {f(x.exkurt, 2)} & {x.jb_p:.3f} & {x.sw_p:.3f} & {f(x.ac1, 2)} & {f(x['min'], 2)} ({x.year_min}) \\\\")
        if tag == 'wheat':
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def corr_table(src):
    c = pd.read_csv(src / 'app_out' / 'app_wheat_corr.csv', index_col=0)
    names = [SHORT.get(e, e) for e in c.columns]
    lines = [r"\begin{table}[h]\centering\small",
             r"\caption{Correlation matrix of wheat production anomalies, 1999--2024.}\label{tab:corr}",
             r"\begin{tabular}{l" + "r" * len(names) + r"}\toprule",
             " & " + " & ".join(names) + r" \\ \midrule"]
    for i, (e, row) in enumerate(c.iterrows()):
        lines.append(SHORT.get(e, e) + " & " + " & ".join(f(v, 2) if j <= i else '' for j, v in enumerate(row.values)) + r" \\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


def timing_table(src):
    t = json.load(open(src / 'extensions.json'))['timing']
    lines = [r"\begin{table}[h]\centering\small",
             fr"\caption{{Timing of preemption ($n={t['n']}$, $\bar y_0={t['ybar0']:g}$, $\alpha={t['alpha']:g}$, $\beta={t['beta']:g}$, $\gamma={t['gamma']:.3f}$; $2\times10^5$ draws). Value of intelligence when preemption is chosen before learning (reoptimized for each $\Delta$) and after learning, for independent targets and for targets driven by one common factor. Ex ante and ex post values are both estimated on the same $2\times10^5$ draws. The last column is the conditional value at the no-intelligence preemption level, $n\Psi(\bar y_0-\beta P^*(0),\Delta)/\alpha$.}}\label{{tab:timing}}",
             r"\begin{tabular}{rlrrrr}\toprule",
             r"$\Delta$ & Structure & Ex ante & $P$ (ex ante) & Ex post (s.e.) & Conditional at $P^*(0)$ \\ \midrule"]
    for r in t['rows']:
        cond = '' if r['structure'] != 'independent' else f"{r['VOI_cond_P0']:.3f}"
        lines.append(f"{r['Delta']:g} & {r['structure']} & {r['VOI_exante']:.3f} & {r['P_exante']:.2f} & {r['VOI_expost']:.3f} ({r['se_expost']:.3f}) & {cond} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    return "\n".join(lines)


if __name__ == '__main__':
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in [('tab_verify', verify_table), ('tab_robust', robust_table), ('tab_exporters', exporter_table),
                     ('tab_sensitivity', sens_table), ('tab_loyo', loyo_table), ('tab_diag', diag_table),
                     ('tab_corr', corr_table), ('tab_timing', timing_table)]:
        (out / f'{name}.tex').write_text(fn(src))
    print('tables written to', out)
