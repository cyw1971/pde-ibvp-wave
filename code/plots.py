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


def plot_snapshot(x, u, u_exact, path, title):
    fig, ax = _axes()
    ax.plot(x, u_exact, color=NAVY, lw=2.2, label="exact")
    ax.plot(x, u, color=ORANGE, lw=1.6, ls="--", label="leapfrog, Taylor")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u$")
    ax.set_title(title)
    ax.legend(frameon=False)
    savefig(path)


def plot_copy_vs_taylor(x, u_taylor, u_copy, u_exact, path):
    fig, ax = _axes()
    ax.plot(x, u_exact, color=NAVY, lw=2.2, label="exact")
    ax.plot(x, u_taylor, color=BLUE, lw=1.6, ls="--", label="Taylor start-up")
    ax.plot(x, u_copy, color=ORANGE, lw=1.5, label="copy start-up")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(x,0.05)$")
    ax.set_title(r"Start-up at $T=0.05$, $n=63$, $\Delta t=0.006$")
    ax.legend(frameon=False)
    savefig(path)


def plot_time_order(dts, err_taylor, err_copy, err_cn, path):
    fig, ax = _axes()
    ax.loglog(dts, err_taylor, "o-", color=BLUE, lw=1.7, label="leapfrog Taylor")
    ax.loglog(dts, err_copy, "s-", color=ORANGE, lw=1.7, label="leapfrog copy")
    ax.loglog(dts, err_cn, "^-", color=GREEN, lw=1.7, label="CN system")
    ref2 = err_taylor[0] * (dts / dts[0]) ** 2
    ref1 = err_copy[0] * (dts / dts[0])
    ax.loglog(dts, ref2, ":", color=MUTED, label=r"slope $2$")
    ax.loglog(dts, ref1, "--", color=MUTED, label=r"slope $1$")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(r"discrete $L^2$ vs semidiscrete")
    ax.set_title(r"Temporal order at fixed $n=63$")
    ax.legend(frameon=False, fontsize=8)
    savefig(path)


def plot_space_order(hs, err_lf, err_cn, path):
    fig, ax = _axes()
    ax.loglog(hs, err_lf, "o-", color=BLUE, lw=1.7, label=r"leapfrog, $\nu=0.5$")
    ax.loglog(hs, err_cn, "s-", color=GREEN, lw=1.7, label=r"CN, $\nu=0.5$")
    ref = err_lf[0] * (hs / hs[0]) ** 2
    ax.loglog(hs, ref, ":", color=MUTED, label=r"slope $2$")
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"discrete $L^2$ vs continuous wave")
    ax.set_title(r"Spatial order at fixed $\nu=0.5$")
    ax.legend(frameon=False)
    savefig(path)


def plot_energy(times, energy, path, title):
    e0 = energy[0]
    rel = np.abs(energy - e0) / abs(e0)
    fig, ax = _axes()
    ax.semilogy(times[1:], np.maximum(rel, 1e-18), color=BLUE, lw=1.7)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"relative energy drift")
    ax.set_title(title)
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


def plot_cost(ns, t_lf, t_cn, path):
    fig, ax = _axes()
    ax.loglog(ns, t_lf, "o-", color=BLUE, lw=1.7, label="leapfrog")
    ax.loglog(ns, t_cn, "s-", color=GREEN, lw=1.7, label="CN system")
    ax.set_xlabel(r"$n$ (interior nodes)")
    ax.set_ylabel(r"wall-clock (s)")
    ax.set_title(r"Solve-phase cost at $T=0.5$, $\nu=0.5$")
    ax.legend(frameon=False)
    savefig(path)
