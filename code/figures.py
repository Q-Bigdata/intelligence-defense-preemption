"""
Figures for the manuscript.  Usage:
  python figures.py <folder with regime_map.npz, robust_concentrated.json, app_out/> <output folder>
"""
import sys, json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import vi_model as vm

W = 6.5  # text width of the manuscript (in)
C1, C2, C3, GREY = "#1f4e79", "#c55a11", "#548235", "#7f7f7f"


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left", "pdf.fonttype": 42})


def letter(ax, s, dx=-0.25):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def ybar_dagger(D):
    from scipy.optimize import brentq
    from scipy.stats import norm
    s = np.sqrt(D)
    k = lambda y: ((y - D / 2) * norm.cdf((y - D / 2) / s) + s * norm.pdf((y - D / 2) / s)) - y
    return brentq(k, 1e-9, 50)


def fig_theory(out):
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.3))
    yb = np.linspace(-4, 5, 400)
    ls = ["-", "--", ":"]
    for D, l in zip([0.25, 1.0, 4.0], ls):
        axs[0].plot(yb, vm.Psi(yb, D) / (D / 2), color=C1, ls=l, label=fr"$\Delta={D:g}$")
    # Monte Carlo check (single target, end-to-end)
    rng = np.random.default_rng(3)
    for yv in [-2, -1, 0, 1, 2, 3]:
        D = 1.0
        Y = yv - D / 2 + np.sqrt(D) * rng.standard_normal(200000)
        mc = (vm.g(yv) - vm.g(Y).mean()) / (D / 2)
        axs[0].plot(yv, mc, "o", ms=3.5, mfc="white", mec=C2, zorder=5)
    axs[0].set_xlabel(r"prior threat index $\bar y$")
    axs[0].set_ylabel(r"VOI / ceiling $\Delta/(2\alpha)$")
    axs[0].set_title("Approach to the ceiling")
    axs[0].legend(loc="lower right", handlelength=1.6, fontsize=7)
    axs[0].set_ylim(-0.03, 1.08)

    Ds = np.linspace(1e-4, 4, 300)
    for y, l, c in zip([-1.0, 0.0, 1.0], ls, [C2, GREY, C1]):
        axs[1].plot(Ds, vm.Psi(y, Ds), color=c, ls=l, label=fr"$\bar y={y:g}$")
    axs[1].plot(Ds, Ds / 2, color="k", lw=0.6, alpha=0.6)
    axs[1].set_xlabel(r"variance reduction $\Delta$")
    axs[1].set_ylabel(r"$\alpha\cdot$VOI")
    axs[1].set_title(r"Concave when $\bar y\geq 0$")
    axs[1].legend(loc="upper left")

    Dg = np.linspace(0.02, 6, 240)
    yd = np.array([ybar_dagger(D) for D in Dg])
    axs[2].fill_between(Dg, yd, 3, color=C1, alpha=0.15, lw=0)
    axs[2].fill_between(Dg, -2, yd, color=C2, alpha=0.15, lw=0)
    axs[2].plot(Dg, yd, color="k", lw=1)
    axs[2].axhline(1 / np.pi, color="k", lw=0.5, ls=":")
    axs[2].annotate(r"max $1/\pi$ at $\Delta=2/\pi$", (2 / np.pi, 1 / np.pi), xytext=(1.6, 0.75), fontsize=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5))
    axs[2].text(3.6, 1.8, "better hardening\nlowers VOI", ha="center", fontsize=7.5)
    axs[2].text(3.0, -1.1, "better hardening\nraises VOI", ha="center", fontsize=7.5)
    axs[2].set_xlim(0, 6); axs[2].set_ylim(-2, 3)
    axs[2].set_xlabel(r"variance reduction $\Delta$")
    axs[2].set_ylabel(r"prior threat index $\bar y$")
    axs[2].set_title(r"Sign of $\partial\,$VOI$/\partial\alpha$")
    for a, s in zip(axs, "abc"):
        letter(a, s)
    fig.tight_layout(w_pad=2.6)
    fig.savefig(out / "fig1_value_of_intelligence.png")
    plt.close(fig)


def fig_regime(src, out):
    d = np.load(src / "regime_map.npz")
    Bs, Rs, reg, I, P = d["Bs"], d["Rs"], d["regime"], d["I"], d["P"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
    from matplotlib.colors import ListedColormap
    cols = ["#d9d9d9", "#9dc3e6", "#f4b183", "#a9d18e"]
    cmap = ListedColormap(cols)
    axs[0].pcolormesh(Bs, Rs, reg, cmap=cmap, vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel(r"preemption breadth ratio $n\beta/(\alpha\gamma)$")
    axs[0].set_ylabel(r"intelligence productivity $\rho\sigma^4/(2\alpha)$")
    axs[0].set_title("Optimal portfolio")
    pos = {0: (0.5, 0.5, "harden\nonly"), 1: (0.5, 9.0, "intelligence\n+ harden"),
           2: (3.0, 1.3, "preempt only\n(no hardening\nat optimum)"), 3: (1.27, 9.5, "all\nthree")}
    for k, (x, y, lab) in pos.items():
        axs[0].text(x, y, lab, ha="center", va="center", fontsize=7 if k != 3 else 6.3)
    axs[0].set_yticks([0.25, 1, 4, 16]); axs[0].set_yticklabels(["0.25", "1", "4", "16"])
    a = np.argmin(np.abs(Rs - 4.0))
    axs[0].axhline(Rs[a], color="k", lw=0.6, ls="--")
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    ax2 = axs[1]
    ax2.plot(Bs, I[a], color=C1)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"preemption breadth ratio $n\beta/(\alpha\gamma)$")
    ax2.set_ylabel("intelligence per target", color=C1)
    ax3 = ax2.twinx()
    ax3.plot(Bs, P[a], color=C2, ls="--")
    ax3.set_ylabel("preemption $P$ (dashed)", color=C2)
    ax3.spines["right"].set_visible(True)
    for ax in (axs[0], ax2, ax3):
        ax.xaxis.set_major_locator(FixedLocator([0.25, 1, 4]))
        ax.xaxis.set_major_formatter(FixedFormatter(["0.25", "1", "4"]))
        ax.xaxis.set_minor_locator(NullLocator())
    axs[0].yaxis.set_minor_locator(NullLocator())
    ax2.set_title(fr"Slice at $\rho\sigma^4/(2\alpha)={Rs[a]:.1f}$")
    letter(axs[0], "a", dx=-0.34); letter(ax2, "b")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "fig2_regimes.png")
    plt.close(fig)


def fig_robust(src, out):
    J = json.load(open(src / "robust_concentrated.json"))
    r = pd.DataFrame(J["rows"]); lim = pd.DataFrame(J["limit_curve"])
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    mk = {5.0: "o", 20.0: "s", 80.0: "^"}; off = {5.0: -0.012, 20.0: 0.0, 80.0: 0.012}
    for K, g in r.groupby("K"):
        ax.errorbar(g.Delta + off[K], g.VOI_single, yerr=1.96 * g.se, fmt=mk[K], ms=3.2, color=C2, mfc="white",
                    capsize=1.5, lw=0.7, label=fr"single-target, $K={K:g}$ (SAA)")
    Dl = np.concatenate([np.linspace(0, 0.9, 46), 1 - np.geomspace(0.1, 1e-6, 60)])
    ax.plot(Dl, [vm.voi_single_limit(x, 3) for x in Dl], color=C2, lw=1.0, label=r"single-target, $K\to\infty$ (exact)")
    xs = np.linspace(0, 1, 101)
    ax.plot(xs, 3 * xs / 2, color=C1, lw=1.0, ls="--", label=r"multi-front ceiling $n\Delta/(2\alpha)$")
    ax.set_xlabel(r"variance reduction per target $\Delta$")
    ax.set_ylabel(r"$\alpha\cdot$VOI ($n=3$ targets)")
    ax.set_title("Single-target attacker")
    ax.legend(loc="upper left", fontsize=6.3)
    ax.set_ylim(-0.1, 3.8); ax.set_xlim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out / "fig3_robustness.png")
    plt.close(fig)


def fig_app(src, out, rho_base=100.0):
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.9))
    ax = axs[0, 0]
    offs = {"Ukraine": (5, -2), "Australia": (5, -6), "Russia": (5, -3), "Pakistan": (5, -2), "India": (-4, 6)}
    for tag, col, mk in [("wheat", C1, "o"), ("rice", C2, "s")]:
        t = pd.read_csv(src / "app_out" / f"app_{tag}_exporters.csv")
        bs = pd.read_csv(src / "app_out" / f"app_{tag}_bootstrap.csv")
        lo = np.array([bs[f"err_{e}"].quantile(0.05) for e in t.exporter]); hi = np.array([bs[f"err_{e}"].quantile(0.95) for e in t.exporter])
        ax.errorbar(t.export_share, t.critical_error_sd, yerr=[t.critical_error_sd - lo, hi - t.critical_error_sd], fmt=mk,
                    ms=3.5, color=col, lw=0.7, capsize=1.5, label=tag, zorder=3)
        for _, rr in t.iterrows():
            if rr.exporter in offs and not (tag == "wheat" and rr.exporter in ("India", "Pakistan")):
                ax.annotate(rr.exporter, (rr.export_share, rr.critical_error_sd), xytext=offs[rr.exporter],
                            textcoords="offset points", fontsize=6.8)
    ax.axhline(1 / np.sqrt(rho_base), color="k", lw=0.6, ls="--")
    ax.text(0.39, 0.085, "baseline error 0.10", fontsize=6.8, ha="right", va="top")
    ax.set_yscale("log"); ax.set_xlim(0, 0.40); ax.set_ylim(1e-3, 1.5)
    ax.set_xlabel("share of world exports, 2020–2024")
    ax.set_ylabel("critical forecast error (s.d.)")
    ax.set_title("Marginal activation thresholds")
    ax.legend(loc="lower right", fontsize=7)

    ax = axs[0, 1]
    for tag, col, ls in [("wheat", C1, "-"), ("rice", C2, "-")]:
        w = pd.read_csv(src / "app_out" / f"app_{tag}_rho_sweep.csv")
        base = json.load(open(src / "app_out" / "app_summary.json"))["results"][tag]["cost_H"]
        ax.plot(w.err_sd_unit, 100 * w.saving_HI / base, color=col, ls="-", label=f"{tag}: monitoring, no preemption")
        ax.plot(w.err_sd_unit, 100 * w.gain_HIP_vs_HP / base, color=col, ls=":", label=f"{tag}: added to preemption")
        rb = json.load(open(src / "app_out" / "app_summary.json"))["results"][tag]["rho_bar"]
        ax.axvline(1 / np.sqrt(rb), color=col, lw=0.6, ls="--")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("forecast error bought by\none unit of spending")
    ax.set_ylabel("saving (% of hardening-only cost)", fontsize=8)
    ax.set_title("Value of monitoring vs. accuracy")
    ax.set_ylim(-1, 38)
    lg = ax.legend(loc="upper left", fontsize=6.2, frameon=True, framealpha=1, edgecolor="none"); lg.set_zorder(5)

    ax = axs[1, 0]
    s = pd.read_csv(src / "app_out" / "app_wheat_gamma_sweep.csv")
    ax.plot(s.gamma, s.intel_total, color=C1)
    ax.set_xscale("log")
    ax2 = ax.twinx()
    ax2.plot(s.gamma, s.P, color=C2, ls="--")
    for a in (ax, ax2):
        a.xaxis.set_major_locator(FixedLocator([0.25, 1, 4]))
        a.xaxis.set_major_formatter(FixedFormatter(["0.25", "1", "4"]))
        a.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"unit cost of preemption $\gamma$")
    ax.set_ylabel("monitoring spending", color=C1)
    ax2.set_ylabel("preemption $P$ (dashed)", color=C2)
    ax2.spines["right"].set_visible(True)
    ax.set_title("Wheat: substitution")

    ax = axs[1, 1]
    for tag, col, mk in [("wheat", C1, "o"), ("rice", C2, "s")]:
        lo = pd.read_csv(src / "app_out" / f"app_{tag}_loyo.csv")
        ax.scatter(lo.pred_perfect, lo.loss_H - lo.loss_perfect, s=11, marker=mk, color=col, alpha=0.85, label=tag)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.08, 12); ax.set_ylim(0.01, 3000)
    ax.plot([0.08, 12], [0.08, 12], color="k", lw=0.6)
    wheat = pd.read_csv(src / "app_out" / "app_wheat_loyo.csv").set_index("year")
    event = wheat.loc[2003]
    ax.annotate("2003 (Ukraine)", (event.pred_perfect, event.loss_H - event.loss_perfect), xytext=(-62, -4), textcoords="offset points", fontsize=6.8)
    ax.set_xlabel("closed-form expected saving\n(held-out fit)")
    ax.set_ylabel("realised saving")
    ax.set_title("Held-out years: perfect monitoring")
    ax.legend(loc="lower right", fontsize=7)
    for a, s_ in zip(axs.ravel(), "abcd"):
        letter(a, s_, dx=-0.18 if s_ == "a" else -0.27)
    fig.tight_layout(w_pad=2.4, h_pad=1.6)
    fig.savefig(out / "fig4_application.png")
    plt.close(fig)


if __name__ == "__main__":
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig_theory(out)
    fig_regime(src, out)
    fig_robust(src, out)
    fig_app(src, out)
