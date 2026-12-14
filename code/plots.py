"""Report figures for the wave IBVP."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DPI = 300
BLUE = "#185FA5"
ORANGE = "#D85A30"
GREEN = "#187A55"
NAVY = "#1B3A5F"
MUTED = "#77736C"


def savefig(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()


def _axes():
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.grid(True, alpha=0.28)
    return fig, ax


def plot_error_profiles(x, err_taylor, err_copy, path):
    """Signed pointwise error: the two start-ups live on different scales."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharex=True)
    axes[0].plot(x, 1e6 * err_taylor, color=BLUE, lw=1.8)
    axes[0].axhline(0.0, color=MUTED, lw=0.8)
    axes[0].set_xlabel(r"$x$")
    axes[0].set_ylabel(r"$10^6\,(U_{\mathrm{Taylor}}-u)$")
    axes[0].set_title(r"Taylor error ($\times 10^{6}$)")
    axes[0].grid(True, alpha=0.28)
    axes[1].plot(x, 1e3 * err_copy, color=ORANGE, lw=1.8)
    axes[1].axhline(0.0, color=MUTED, lw=0.8)
    axes[1].set_xlabel(r"$x$")
    axes[1].set_ylabel(r"$10^3\,(U_{\mathrm{copy}}-u)$")
    axes[1].set_title(r"Copy error ($\times 10^{3}$)")
    axes[1].grid(True, alpha=0.28)
    fig.suptitle(r"Start-up error at $T=0.05$, $n=63$, $\Delta t=0.006$", y=1.02)
    fig.tight_layout()
    savefig(path)


def plot_spacetime(x, times, field, path, title, cmap="cividis", vlim=None,
                   cbar_label=r"$u_h$"):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    t = np.asarray(times)
    X, Tm = np.meshgrid(x, t)
    kw = dict(cmap=cmap, shading="auto")
    if vlim is not None:
        kw["vmin"], kw["vmax"] = vlim
    mesh = ax.pcolormesh(X, Tm, field, **kw)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.set_title(title)
    fig.colorbar(mesh, ax=ax, pad=0.03, label=cbar_label)
    savefig(path)


def plot_spacetime_pair(x, times, u_num, u_ex, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    t = np.asarray(times)
    X, Tm = np.meshgrid(x, t)
    m0 = axes[0].pcolormesh(X, Tm, u_num, cmap="cividis", shading="auto",
                            vmin=-1.0, vmax=1.0)
    err = u_num - u_ex
    emax = max(float(np.max(np.abs(err))), 1e-16)
    m1 = axes[1].pcolormesh(X, Tm, err, cmap="coolwarm", shading="auto",
                            vmin=-emax, vmax=emax)
    axes[0].set_title(r"$U_h(x,t)$, Taylor, $\nu=0.5$")
    axes[1].set_title(r"$U_h-u$ (largest at the nodes of $u$)")
    for ax in axes:
        ax.set_xlabel(r"$x$")
        ax.grid(False)
    axes[0].set_ylabel(r"$t$")
    fig.colorbar(m0, ax=axes[0], pad=0.03, fraction=0.046)
    fig.colorbar(m1, ax=axes[1], pad=0.03, fraction=0.046)
    fig.tight_layout()
    savefig(path)


def plot_error_surface(x, times, err, path):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    t = np.asarray(times)
    stride_t = max(len(t) // 80, 1)
    stride_x = max(len(x) // 40, 1)
    tt = t[::stride_t]
    xx = x[::stride_x]
    zz = err[::stride_t, ::stride_x]
    X, Tm = np.meshgrid(xx, tt)
    fig = plt.figure(figsize=(6.4, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Tm, zz, cmap="coolwarm", linewidth=0, antialiased=True,
                    rstride=1, cstride=1)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.set_zlabel(r"$U_h-u$", labelpad=6)
    ax.set_title(r"Signed error of the standing mode, $\nu=0.5$")
    ax.view_init(elev=24, azim=-135)
    fig.tight_layout()
    savefig(path)


from matplotlib.ticker import NullFormatter, ScalarFormatter


def _clean_log_xticks(ax, ticks, labels=None):
    ax.set_xticks(ticks)
    if labels is not None:
        ax.set_xticklabels(labels)
    else:
        ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_time_order(dts, err_taylor, err_copy, err_cn, path):
    fig, ax = _axes()
    ax.loglog(dts, err_taylor, "o-", color=BLUE, lw=1.7, label="leapfrog Taylor")
    ax.loglog(dts, err_copy, "s-", color=ORANGE, lw=1.7, label="leapfrog copy")
    ax.loglog(dts, err_cn, "^-", color=GREEN, lw=1.7, label="CN system")
    ref2 = err_taylor[0] * (dts / dts[0]) ** 2
    ref1 = err_copy[0] * (dts / dts[0])
    ax.loglog(dts, ref2, ":", color=MUTED, label=r"slope $2$")
    ax.loglog(dts, ref1, "--", color=MUTED, label=r"slope $1$")
    ticks = sorted(float(d) for d in dts)
    _clean_log_xticks(ax, ticks, [f"{d:g}" for d in ticks])
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"discrete $L^2$ vs semidiscrete")
    ax.set_title(r"Separated temporal order at frozen $n=63$")
    ax.legend(frameon=False, fontsize=8)
    savefig(path)


def plot_space_order(hs, err_lf_sep, err_h1_sep, err_cn_sep,
                     err_lf_diag, err_cn_diag, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.grid(True, alpha=0.28)
    ax.loglog(hs, err_lf_sep, "o-", color=BLUE, lw=1.9,
              label=r"separated LF $L^2$ ($\Delta t=2^{-14}$)")
    ax.loglog(hs, err_cn_sep, "s", mfc="none", mec=GREEN, mew=1.6, ms=7,
              label=r"separated CN $L^2$ ($\Delta t=2^{-14}$)")
    ax.loglog(hs, err_h1_sep, "d-", color=NAVY, lw=1.6,
              label=r"separated LF $H^1_h$ ($\approx \pi\,L^2$)")
    ax.loglog(hs, err_lf_diag, "^--", color=BLUE, alpha=0.65, lw=1.2,
              label=r"diagonal LF $L^2$ ($\nu=0.5$: $0.75\times$)")
    ax.loglog(hs, err_cn_diag, "v--", color=ORANGE, alpha=0.8, lw=1.2,
              label=r"diagonal CN $L^2$ ($\nu=0.5$: $1.50\times$)")
    ref = err_lf_sep[0] * (hs / hs[0]) ** 2
    ax.loglog(hs, ref, ":", color=MUTED, lw=1.2, label=r"slope $2$")
    inv_n = [int(round(1.0 / h)) for h in hs]
    order_idx = np.argsort(hs)
    _clean_log_xticks(
        ax,
        [float(hs[i]) for i in order_idx],
        [rf"$1/{inv_n[i]}$" for i in order_idx],
    )
    ax.set_xlabel(r"mesh spacing $h$")
    ax.set_ylabel(r"error vs continuous wave at $T=0.5$")
    ax.set_title(r"Separated spatial order vs diagonal $\nu=0.5$ contamination")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    savefig(path)


def plot_dispersion(theta, curves, cn_curve, markers, path):
    fig, ax = _axes()
    styles = {0.5: ("-", BLUE), 0.8: ("--", GREEN), 1.0: (":", ORANGE)}
    for nu, ratio in curves:
        ls, color = styles[float(nu)]
        ax.plot(theta, ratio, ls=ls, color=color, lw=1.8,
                label=rf"leapfrog $\nu={nu:g}$")
    ax.plot(theta, cn_curve, ls="-.", color="#7A3E9D", lw=1.6,
            label=r"CN $\nu=0.5$")
    th_m, r_m, k_m = markers
    ax.scatter(th_m, r_m, c=NAVY, s=28, zorder=3, label=r"Dirichlet $k$ on $n=63$")
    for th, r, k in zip(th_m, r_m, k_m):
        if int(k) not in (8, 16, 32):
            continue
        ax.annotate(rf"$k={int(k)}$", (th, r), textcoords="offset points",
                    xytext=(5, 7), fontsize=8, color=NAVY)
    ax.set_xlabel(r"$\theta=kh$")
    ax.set_ylabel(r"$c_{\mathrm{num}}/c$")
    ax.set_ylim(0.45, 1.05)
    ax.set_title(r"Numerical dispersion: leapfrog vs CN")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    savefig(path)


def plot_multimode(ks, measured_r, predicted_r, drifts, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    axes[0].plot(ks, predicted_r, "s--", color=MUTED, lw=1.5,
                 label="dispersion formula")
    axes[0].plot(ks, measured_r, "o-", color=ORANGE, lw=1.7,
                 label="zero-spacing measurement")
    axes[0].set_xlabel(r"mode $k$")
    axes[0].set_ylabel(r"$c_{\mathrm{num}}/c$")
    axes[0].set_ylim(0.90, 1.01)
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title(r"Phase speed falls with $k$")
    axes[1].semilogy(ks, np.maximum(drifts, 1e-18), "^--", color=BLUE, lw=1.5)
    axes[1].set_xlabel(r"mode $k$")
    axes[1].set_ylabel(r"relative energy drift")
    axes[1].grid(True, alpha=0.28)
    axes[1].set_title(r"Energy drift stays at round-off")
    fig.tight_layout()
    savefig(path)


def plot_nu_sweep(nus, lags, predicted, threshold, path):
    fig, ax = _axes()
    ax.plot(nus, lags, "o-", color=ORANGE, lw=1.7, label="measured $k=1$")
    ax.plot(nus, predicted, "s--", color=NAVY, lw=1.4, label="dispersion formula")
    ax.axhline(threshold, color=MUTED, ls="--", lw=1.2,
               label=r"threshold $10^{-4}$")
    ax.set_xlabel(r"$\nu$")
    ax.set_ylabel(r"last-zero lag at $T=4$, $n=63$")
    ax.set_title(r"Phase lag versus Courant number")
    ax.legend(frameon=False, fontsize=8)
    savefig(path)


def plot_energy(times, energy, energy_bad, cn_times, cn_energy,
                hs_e, gap_all, gap_bad, path):
    e0 = energy[0]
    rel = np.abs(energy - e0) / abs(e0)
    eb0 = energy_bad[0]
    rel_bad = np.abs(energy_bad - eb0) / abs(eb0)
    ec0 = cn_energy[0]
    rel_cn = np.abs(cn_energy - ec0) / abs(ec0)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    axes[0].semilogy(times[1:], np.maximum(rel, 1e-18), color=BLUE, lw=1.6,
                     label=r"LF all $n+1$ edges")
    axes[0].semilogy(cn_times, np.maximum(rel_cn, 1e-18), color=GREEN, lw=1.3,
                     ls="--", label=r"CN $\mathcal{E}^n_{\mathrm{CN}}$")
    axes[0].semilogy(times[1:], np.maximum(rel_bad, 1e-18), color=ORANGE, lw=1.4,
                     label=r"LF $j=0$ edge omitted")
    axes[0].set_xlabel(r"$t$")
    axes[0].set_ylabel(r"relative energy drift")
    axes[0].set_ylim(1e-18, 2e-1)
    axes[0].set_title(r"Conservation ($n=63$, $\nu=0.5$, $T=4$)")
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(frameon=False, fontsize=7.5, loc="center right")

    axes[1].loglog(hs_e, gap_all, "o-", color=BLUE, lw=1.8,
                   label=r"$|E^{1/2}-\pi^2/4|$ (all edges)")
    axes[1].loglog(hs_e, gap_bad, "s-", color=ORANGE, lw=1.8,
                   label=r"$|E^{1/2}_{\mathrm{no\,0}}-\pi^2/4|$ ($j=0$ omitted)")
    ref2 = gap_all[0] * (hs_e / hs_e[0]) ** 2
    ref1 = gap_bad[0] * (hs_e / hs_e[0])
    axes[1].loglog(hs_e, ref2, ":", color=MUTED, lw=1.2, label=r"slope $2$")
    axes[1].loglog(hs_e, ref1, "--", color=MUTED, lw=1.2, label=r"slope $1$")
    inv_n = [int(round(1.0 / h)) for h in hs_e]
    order_idx = np.argsort(hs_e)
    _clean_log_xticks(
        axes[1],
        [float(hs_e[i]) for i in order_idx],
        [rf"$1/{inv_n[i]}$" for i in order_idx],
    )
    axes[1].set_xlabel(r"mesh spacing $h$")
    axes[1].set_ylabel(r"initial energy error vs $\pi^2/4$")
    axes[1].set_title(r"Energy discretisation order ($\nu=0.5$)")
    axes[1].grid(True, alpha=0.28)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    savefig(path)


def plot_phase_vs_energy(Ts, phase_err, drifts, path):
    fig, ax1 = plt.subplots(figsize=(5.6, 3.6))
    ax1.plot(Ts, phase_err, "o-", color=ORANGE, lw=1.7, label="last-zero lag")
    ax1.set_xlabel(r"$T$")
    ax1.set_ylabel(r"last zero minus exact", color=ORANGE)
    ax1.tick_params(axis="y", labelcolor=ORANGE)
    ax1.grid(True, alpha=0.28)
    ax2 = ax1.twinx()
    ax2.semilogy(Ts, np.maximum(drifts, 1e-18), "s--", color=BLUE, lw=1.5,
                 label="energy drift")
    ax2.set_ylabel(r"relative energy drift", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax1.set_title(r"Phase lag grows; energy drift stays at round-off ($\nu=0.5$)")
    savefig(path)


def plot_cfl(t_lo, nrm_lo, t_hi, nrm_hi, t_cn, nrm_cn, path):
    fig, ax = _axes()
    ax.semilogy(t_lo, nrm_lo, color=BLUE, lw=1.7, label=r"leapfrog $\nu=0.99$")
    ax.semilogy(t_hi, nrm_hi, color=ORANGE, lw=1.7, label=r"leapfrog $\nu=1.01$")
    ax.semilogy(t_cn, nrm_cn, color=GREEN, lw=1.6, ls="--",
                label=r"CN $\nu=1.01$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"discrete $L^2$ of $U$")
    ax.set_title(r"High Dirichlet mode: CFL crossing vs CN")
    ax.legend(frameon=False)
    savefig(path)


def plot_cost(configs, matched, path):
    """Error versus measured wall-clock for every (scheme, nu) setting."""
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.grid(True, alpha=0.28, which="both")
    styles = [("leapfrog", 0.5, BLUE, "o"), ("leapfrog", 0.9, NAVY, "^"),
              ("cn", 0.5, GREEN, "s"), ("cn", 1.0, ORANGE, "D"),
              ("cn", 2.0, "#8E44AD", "v"), ("cn", 4.0, MUTED, "P")]
    for name, nu_t, col, mk in styles:
        pts = sorted((c for c in configs
                      if c["scheme"] == name and c["nu_target"] == nu_t),
                     key=lambda c: c["n"])
        t = np.array([c["time"] for c in pts])
        lo = t - np.array([c["time_min"] for c in pts])
        hi = np.array([c["time_max"] for c in pts]) - t
        e = np.array([c["linf"] for c in pts])
        label = ("leapfrog" if name == "leapfrog" else "CN") + \
            rf" $\nu\leq{nu_t:g}$"
        ax.errorbar(t, e, xerr=[lo, hi], fmt=mk + "-", color=col, ms=4,
                    lw=1.2, elinewidth=0.8, capsize=1.5, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xmin = ax.get_xlim()[0]
    for target in (1.0e-4, 1.0e-5):
        ax.axhline(target, color="k", ls=":", lw=1.0)
        ax.text(xmin, target * 1.15,
                rf" target $10^{{{int(round(np.log10(target)))}}}$",
                fontsize=7, va="bottom")
    ax.set_xlabel(r"solve-phase wall-clock (s), median with min/max bars")
    ax.set_ylabel(r"field $L^\infty$ error at $T=0.5$")
    ax.set_title(r"Cost versus accuracy, $T=0.5$")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    savefig(path)
