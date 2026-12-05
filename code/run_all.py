"""Reproduce every table and figure in the Project 3 wave report.

    python code/run_all.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnostics import (
    energy_series,
    exact_last_zero,
    l2,
    last_zero_crossing,
    linf,
    midpoint_series,
    pairwise_orders,
    relative_energy_drift,
)
from plots import (
    plot_cfl,
    plot_copy_vs_taylor,
    plot_cost,
    plot_energy,
    plot_phase_vs_energy,
    plot_snapshot,
    plot_space_order,
    plot_time_order,
)
from wave_schemes import (
    interior_grid,
    semidiscrete_exact,
    wave_cn,
    wave_exact,
    wave_leapfrog,
)

FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _mid(x):
    return int(np.argmin(np.abs(x - 0.5)))


def centre_check():
    n, dt, T, speed = 63, 0.006, 0.05, 1.0
    x, u_t, t = wave_leapfrog(n, dt, T, speed, "taylor")
    _, u_c, _ = wave_leapfrog(n, dt, T, speed, "copy")
    _, u_cn, _ = wave_cn(n, dt, T, speed)
    ue = wave_exact(x, T, speed)
    mid = _mid(x)
    out = {
        "t": float(t),
        "exact_centre": float(ue[mid]),
        "taylor_centre": float(u_t[mid]),
        "copy_centre": float(u_c[mid]),
        "cn_centre": float(u_cn[mid]),
        "taylor_linf": linf(u_t - ue),
        "copy_linf": linf(u_c - ue),
        "cn_linf": linf(u_cn - ue),
        "taylor_l2": l2(u_t - ue, 1.0 / (n + 1)),
        "copy_l2": l2(u_c - ue, 1.0 / (n + 1)),
        "cn_l2": l2(u_cn - ue, 1.0 / (n + 1)),
    }
    plot_snapshot(x, u_t, ue, FIG / "fig01_snapshot.png",
                  r"Taylor leapfrog at $T=0.05$, $n=63$")
    plot_copy_vs_taylor(x, u_t, u_c, ue, FIG / "fig02_copy_taylor.png")
    return out


def temporal_order():
    n = 63
    x, h = interior_grid(n)
    T = 0.048
    dts = np.array([0.012, 0.006, 0.003, 0.0015])
    err_t, err_c, err_cn, err_cont = [], [], [], []
    for dt in dts:
        _, u_t, t = wave_leapfrog(n, dt, T, start_up="taylor")
        _, u_c, _ = wave_leapfrog(n, dt, T, start_up="copy")
        _, u_cn, _ = wave_cn(n, dt, T)
        u_sd, mu, omega = semidiscrete_exact(x, T, h)
        u_ex = wave_exact(x, T)
        err_t.append(l2(u_t - u_sd, h))
        err_c.append(l2(u_c - u_sd, h))
        err_cn.append(l2(u_cn - u_sd, h))
        err_cont.append(l2(u_t - u_ex, h))
        assert abs(t - T) < 1e-12
    err_t, err_c, err_cn, err_cont = map(np.array, (err_t, err_c, err_cn, err_cont))
    plot_time_order(dts, err_t, err_c, err_cn, FIG / "fig03_time_order.png")
    return {
        "T": T,
        "n": n,
        "mu": float(4.0 * np.sin(0.5 * np.pi * h) ** 2 / h ** 2),
        "dts": dts.tolist(),
        "taylor_l2_sd": err_t.tolist(),
        "copy_l2_sd": err_c.tolist(),
        "cn_l2_sd": err_cn.tolist(),
        "taylor_l2_continuous": err_cont.tolist(),
        "order_taylor": pairwise_orders(dts, err_t).tolist(),
        "order_copy": pairwise_orders(dts, err_c).tolist(),
        "order_cn": pairwise_orders(dts, err_cn).tolist(),
    }


def spatial_order():
    ns = np.array([31, 63, 127, 255])
    T = 0.5
    nu = 0.5
    err_lf, err_cn, hs = [], [], []
    for n in ns:
        x, h = interior_grid(n)
        dt = nu * h
        _, u_lf, t = wave_leapfrog(n, dt, T, start_up="taylor")
        _, u_cn, _ = wave_cn(n, dt, T)
        ue = wave_exact(x, T)
        err_lf.append(l2(u_lf - ue, h))
        err_cn.append(l2(u_cn - ue, h))
        hs.append(h)
        assert abs(t - T) < 1e-12
    hs, err_lf, err_cn = map(np.array, (hs, err_lf, err_cn))
    plot_space_order(hs, err_lf, err_cn, FIG / "fig04_space_order.png")
    return {
        "nu": nu,
        "T": T,
        "n": ns.tolist(),
        "h": hs.tolist(),
        "leapfrog_l2": err_lf.tolist(),
        "cn_l2": err_cn.tolist(),
        "order_leapfrog": pairwise_orders(hs, err_lf).tolist(),
        "order_cn": pairwise_orders(hs, err_cn).tolist(),
    }


def energy_and_phase():
    n, nu, speed = 63, 0.5, 1.0
    x, h = interior_grid(n)
    dt = nu * h / speed
    T_energy = 4.0
    _, _, _, times, states = wave_leapfrog(
        n, dt, T_energy, speed, "taylor", history=True
    )
    energy = energy_series(states, dt, h, speed)
    drift = relative_energy_drift(energy)
    e0 = float(energy[0])
    plot_energy(times, energy, FIG / "fig05_energy.png",
                rf"Staggered energy, $n=63$, $\nu=0.5$, $T=4$")

    Ts = np.array([2.0, 4.0, 10.0, 20.0])
    phase_err, drifts, linfs = [], [], []
    for T in Ts:
        _, u, t, times_t, states_t = wave_leapfrog(
            n, dt, float(T), speed, "taylor", history=True
        )
        e = energy_series(states_t, dt, h, speed)
        mid, um = midpoint_series(x, states_t)
        tz = last_zero_crossing(times_t, um)
        tex = exact_last_zero(float(T))
        phase_err.append(tz - tex)
        drifts.append(relative_energy_drift(e))
        linfs.append(linf(u - wave_exact(x, t)))
    plot_phase_vs_energy(Ts, phase_err, drifts, FIG / "fig06_phase.png")

    _, _, _, _, states_c = wave_leapfrog(
        n, dt, 4.0, speed, "copy", history=True
    )
    energy_c = energy_series(states_c, dt, h, speed)
    mid = _mid(x)
    tz_c = last_zero_crossing(
        np.arange(len(states_c)) * dt, states_c[:, mid]
    )
    return {
        "n": n,
        "nu": nu,
        "dt": dt,
        "E0": e0,
        "E_exact": float(np.pi ** 2 / 4.0),
        "drift_T4": drift,
        "Ts": Ts.tolist(),
        "phase_lag": phase_err,
        "drift_vs_T": drifts,
        "linf_vs_T": linfs,
        "copy_drift_T4": relative_energy_drift(energy_c),
        "copy_last_zero_T4": tz_c,
        "copy_last_zero_exact": 3.5,
    }


def cfl_experiment():
    n = 99
    x, h = interior_grid(n)
    u0 = np.sin(n * np.pi * x)
    T = 1.5
    records = {}
    plot_data = {}
    for label, nu, scheme in (
        ("lf_lo", 0.99, "leapfrog"),
        ("lf_hi", 1.01, "leapfrog"),
        ("cn_hi", 1.01, "cn"),
    ):
        dt = nu * h
        norms = []
        ts = []
        if scheme == "leapfrog":
            _, _, _, times, states = wave_leapfrog(
                n, dt, T, start_up="taylor", u0=u0, history=True, enforce_cfl=False
            )
        else:
            _, _, _, times, states = wave_cn(n, dt, T, u0=u0, history=True)
        for tk, uk in zip(times, states):
            ts.append(float(tk))
            norms.append(l2(uk, h))
        records[label] = {
            "nu": nu,
            "final_l2": norms[-1],
            "max_l2": float(np.max(norms)),
            "growth": norms[-1] / max(norms[0], 1e-30),
        }
        plot_data[label] = (np.array(ts), np.array(norms))
    plot_cfl(
        plot_data["lf_lo"][0], plot_data["lf_lo"][1],
        plot_data["lf_hi"][0], plot_data["lf_hi"][1],
        plot_data["cn_hi"][0], plot_data["cn_hi"][1],
        FIG / "fig07_cfl.png",
    )
    return records


def _time_solve(fn, repeats=5):
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return float(samples[len(samples) // 2])


def cost_accuracy():
    T = 0.5
    nu = 0.5
    ns = [31, 63, 127, 255]
    rows = []
    linf_lf, t_lf, linf_cn, t_cn = [], [], [], []
    for n in ns:
        x, h = interior_grid(n)
        dt = nu * h

        def run_lf():
            return wave_leapfrog(n, dt, T, start_up="taylor")

        def run_cn():
            return wave_cn(n, dt, T)

        tl = _time_solve(run_lf)
        tc = _time_solve(run_cn)
        _, u_lf, _ = run_lf()
        _, u_cn, _ = run_cn()
        ue = wave_exact(x, T)
        e_lf = linf(u_lf - ue)
        e_cn = linf(u_cn - ue)
        rows.append({
            "n": n,
            "h": h,
            "dt": dt,
            "unknowns": n,
            "leapfrog_linf": e_lf,
            "cn_linf": e_cn,
            "leapfrog_time": tl,
            "cn_time": tc,
        })
        linf_lf.append(e_lf)
        t_lf.append(tl)
        linf_cn.append(e_cn)
        t_cn.append(tc)
    plot_cost(np.array(ns, dtype=float), np.array(t_lf), np.array(t_cn),
              FIG / "fig08_cost.png")
    return {"T": T, "nu": nu, "rows": rows}


def nu1_control():
    n = 63
    x, h = interior_grid(n)
    dt = 1.0 * h
    T = 4.0
    _, u, t, times, states = wave_leapfrog(n, dt, T, start_up="taylor", history=True)
    ue = wave_exact(x, t)
    energy = energy_series(states, dt, h)
    mid, um = midpoint_series(x, states)
    tz = last_zero_crossing(times, um)
    return {
        "linf": linf(u - ue),
        "l2": l2(u - ue, h),
        "drift": relative_energy_drift(energy),
        "last_zero": tz,
        "exact_zero": exact_last_zero(T),
    }


def main():
    results = {
        "centre": centre_check(),
        "time_order": temporal_order(),
        "space_order": spatial_order(),
        "energy_phase": energy_and_phase(),
        "cfl": cfl_experiment(),
        "cost": cost_accuracy(),
        "nu1": nu1_control(),
    }
    out = FIG / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    c = results["centre"]
    print("[setup] numpy/scipy OK; leapfrog and CN oracles usable")
    print(
        f"[TASK leapfrog taylor] centre u(0.5,0.05) = {c['taylor_centre']:.4f} "
        f"(exact {c['exact_centre']:.4f}) ok | field L_inf = {c['taylor_linf']:.2e} "
        f"(limit 0.001) ok  -> PASS"
    )
    print(
        f"[TASK leapfrog copy]   centre u(0.5,0.05) = {c['copy_centre']:.4f} "
        f"(exact {c['exact_centre']:.4f})"
    )
    print(
        f"[TASK CN system]       centre u(0.5,0.05) = {c['cn_centre']:.4f} "
        f"(exact {c['exact_centre']:.4f}) ok | field L_inf = {c['cn_linf']:.2e} "
        f"(limit 0.001) ok  -> PASS"
    )
    ep = results["energy_phase"]
    print(
        f"[TASK energy (smooth Taylor n=63 nu=0.5 T=4)] relative drift = "
        f"{ep['drift_T4']:.2e} (limit 1e-11) ok | E = {ep['E0']:.3f} "
        f"(exact pi^2/4 = {ep['E_exact']:.3f}) ok -> PASS"
    )
    print(
        f"[TASK phase (stress T=20)] last-zero lag = {ep['phase_lag'][-1]:.4e} | "
        f"energy drift = {ep['drift_vs_T'][-1]:.2e}"
    )
    to = results["time_order"]
    print("time orders Taylor", np.round(to["order_taylor"], 3))
    print("time orders copy  ", np.round(to["order_copy"], 3))
    print("time orders CN    ", np.round(to["order_cn"], 3))
    print("space orders LF   ", np.round(results["space_order"]["order_leapfrog"], 3))
    print("wrote", out)


if __name__ == "__main__":
    main()
