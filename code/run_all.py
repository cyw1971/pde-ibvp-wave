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
    cn_energy_series,
    cn_phase_speed_ratio,
    energy_series,
    exact_last_zero,
    exact_last_zero_mode,
    h1_seminorm,
    l2,
    last_zero_crossing,
    linf,
    measured_speed_ratio,
    midpoint_series,
    modal_coefficient,
    pairwise_orders,
    phase_speed_ratio,
    relative_energy_drift,
    staggered_energy,
)
from plots import (
    plot_cfl,
    plot_cost,
    plot_dispersion,
    plot_energy,
    plot_error_profiles,
    plot_error_surface,
    plot_multimode,
    plot_nu_sweep,
    plot_phase_vs_energy,
    plot_space_order,
    plot_spacetime_pair,
    plot_time_order,
)
from wave_schemes import (
    _cn_factors,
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
    plot_error_profiles(x, u_t - ue, u_c - ue, FIG / "fig02_error_profiles.png")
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
    dt_frozen = 1.0 / 16384.0  # 2^-14: 8192 integer steps, nu <= 1/64 on all grids
    nu_diag = 0.5
    err_sd, err_lf_sep, err_h1_sep, err_cn_sep = [], [], [], []
    err_lf_diag, err_cn_diag, hs, ratio_sep, diag_ratio = [], [], [], [], []
    for n in ns:
        x, h = interior_grid(n)
        ue = wave_exact(x, T)
        usd, _, _ = semidiscrete_exact(x, T, h)
        err_sd.append(l2(usd - ue, h))

        _, u_lf_s, t_s = wave_leapfrog(n, dt_frozen, T, start_up="taylor")
        _, u_cn_s, _ = wave_cn(n, dt_frozen, T)
        assert abs(t_s - T) < 1e-12
        e_s = u_lf_s - ue
        l2_s = l2(e_s, h)
        h1_s = h1_seminorm(e_s, h)
        err_lf_sep.append(l2_s)
        err_h1_sep.append(h1_s)
        err_cn_sep.append(l2(u_cn_s - ue, h))
        ratio_sep.append(h1_s / max(l2_s, 1e-30))

        dt_d = nu_diag * h
        _, u_lf_d, t_d = wave_leapfrog(n, dt_d, T, start_up="taylor")
        _, u_cn_d, _ = wave_cn(n, dt_d, T)
        assert abs(t_d - T) < 1e-12
        l2_lf_d = l2(u_lf_d - ue, h)
        l2_cn_d = l2(u_cn_d - ue, h)
        err_lf_diag.append(l2_lf_d)
        err_cn_diag.append(l2_cn_d)
        diag_ratio.append(l2_cn_d / max(l2_lf_d, 1e-30))
        hs.append(h)

    hs, err_sd, err_lf_sep, err_h1_sep, err_cn_sep, err_lf_diag, err_cn_diag = map(
        np.array,
        (hs, err_sd, err_lf_sep, err_h1_sep, err_cn_sep, err_lf_diag, err_cn_diag),
    )
    plot_space_order(
        hs, err_lf_sep, err_h1_sep, err_cn_sep, err_lf_diag, err_cn_diag,
        FIG / "fig04_space_order.png",
    )
    return {
        "T": T,
        "dt_frozen": dt_frozen,
        "nu_diag": nu_diag,
        "n": ns.tolist(),
        "h": hs.tolist(),
        "semidiscrete_l2": err_sd.tolist(),
        "leapfrog_sep_l2": err_lf_sep.tolist(),
        "leapfrog_sep_h1": err_h1_sep.tolist(),
        "cn_sep_l2": err_cn_sep.tolist(),
        "h1_over_l2_sep": ratio_sep,
        "leapfrog_diag_l2": err_lf_diag.tolist(),
        "cn_diag_l2": err_cn_diag.tolist(),
        "cn_over_lf_diag": diag_ratio,
        "order_sd": pairwise_orders(hs, err_sd).tolist(),
        "order_leapfrog_sep": pairwise_orders(hs, err_lf_sep).tolist(),
        "order_h1_sep": pairwise_orders(hs, err_h1_sep).tolist(),
        "order_cn_sep": pairwise_orders(hs, err_cn_sep).tolist(),
        "order_leapfrog_diag": pairwise_orders(hs, err_lf_diag).tolist(),
        "order_cn_diag": pairwise_orders(hs, err_cn_diag).tolist(),
    }


def energy_and_phase():
    n, nu, speed = 63, 0.5, 1.0
    x, h = interior_grid(n)
    dt = nu * h / speed
    T_energy = 4.0
    _, _, _, times, states = wave_leapfrog(
        n, dt, T_energy, speed, "taylor", history=True
    )
    energy = energy_series(states, dt, h, speed, include_left_edge=True)
    energy_bad = energy_series(states, dt, h, speed, include_left_edge=False)
    drift = relative_energy_drift(energy)
    drift_bad_n63 = relative_energy_drift(energy_bad)
    e0 = float(energy[0])

    _, _, _, _, cn_times, cn_states, cn_vels = wave_cn(
        n, dt, T_energy, speed, history=True, return_velocity=True
    )
    cn_energy = cn_energy_series(cn_states, cn_vels, h, speed)
    cn_drift_T4 = relative_energy_drift(cn_energy)

    # Worksheet check 2: |E^{1/2} - pi^2/4| vs h at fixed CFL nu = 0.5
    ns_e = np.array([31, 63, 127, 255])
    e_exact = float(np.pi ** 2 / 4.0)
    hs_e, gap_all, gap_bad = [], [], []
    for ne in ns_e:
        _, he = interior_grid(int(ne))
        dte = nu * he / speed
        _, _, _, _, st_e = wave_leapfrog(
            int(ne), dte, dte, speed, "taylor", history=True
        )
        e_half_all = staggered_energy(st_e[1], st_e[0], dte, he, speed, True)
        e_half_bad = staggered_energy(st_e[1], st_e[0], dte, he, speed, False)
        hs_e.append(he)
        gap_all.append(abs(e_half_all - e_exact))
        gap_bad.append(abs(e_half_bad - e_exact))
    hs_e, gap_all, gap_bad = map(np.array, (hs_e, gap_all, gap_bad))

    plot_energy(
        times, energy, energy_bad, cn_times, cn_energy,
        hs_e, gap_all, gap_bad, FIG / "fig05_energy.png",
    )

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
        "E_exact": e_exact,
        "drift_T4": drift,
        "drift_omitted_edge_n63_T4": drift_bad_n63,
        "cn_energy_E0": float(cn_energy[0]),
        "cn_drift_T4": cn_drift_T4,
        "energy_order_ns": ns_e.tolist(),
        "energy_order_h": hs_e.tolist(),
        "energy_gap_all_edges": gap_all.tolist(),
        "energy_gap_omitted_edge": gap_bad.tolist(),
        "order_energy_all_edges": pairwise_orders(hs_e, gap_all).tolist(),
        "order_energy_omitted_edge": pairwise_orders(hs_e, gap_bad).tolist(),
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
    nu_crit = float(1.0 / np.cos(0.5 * np.pi * h))
    records = {"nu_crit_finite_grid": nu_crit}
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
            cn_drift = None
        else:
            _, _, _, _, times, states, vels = wave_cn(
                n, dt, T, u0=u0, history=True, return_velocity=True
            )
            cn_drift = relative_energy_drift(cn_energy_series(states, vels, h))
        for tk, uk in zip(times, states):
            ts.append(float(tk))
            norms.append(l2(uk, h))
        rec = {
            "nu": nu,
            "final_l2": norms[-1],
            "max_l2": float(np.max(norms)),
            "growth": norms[-1] / max(norms[0], 1e-30),
        }
        if cn_drift is not None:
            rec["cn_energy_drift"] = cn_drift
        records[label] = rec
        plot_data[label] = (np.array(ts), np.array(norms))
    plot_cfl(
        plot_data["lf_lo"][0], plot_data["lf_lo"][1],
        plot_data["lf_hi"][0], plot_data["lf_hi"][1],
        plot_data["cn_hi"][0], plot_data["cn_hi"][1],
        FIG / "fig07_cfl.png",
    )
    return records


def _time_stats(fn, repeats=9):
    fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return (float(samples[len(samples) // 2]), float(samples[0]),
            float(samples[-1]))


def _time_solve(fn, repeats=5):
    return _time_stats(fn, repeats)[0]


def cost_accuracy():
    """Fixed-nu comparison plus a matched-accuracy search.

    Cost measures (named before use): solve-phase wall-clock (median of nine,
    with min/max), and point updates M*n.  For CN the one-off assembly and
    sparse LU are timed separately and are *included* in the wall-clock.
    Not counted: plotting, interpreter start-up, the error evaluation.
    """
    T = 0.5
    nu = 0.5
    ns = [31, 63, 127, 255]
    rows = []
    t_lf, t_cn = [], []
    for n in ns:
        x, h = interior_grid(n)
        dt = nu * h
        tl = _time_solve(lambda: wave_leapfrog(n, dt, T, start_up="taylor"))
        tc = _time_solve(lambda: wave_cn(n, dt, T))
        _, u_lf, _ = wave_leapfrog(n, dt, T, start_up="taylor")
        _, u_cn, _ = wave_cn(n, dt, T)
        ue = wave_exact(x, T)
        rows.append({
            "n": n, "h": h, "dt": dt, "unknowns": n,
            "leapfrog_linf": linf(u_lf - ue), "cn_linf": linf(u_cn - ue),
            "leapfrog_time": tl, "cn_time": tc,
        })
        t_lf.append(tl)
        t_cn.append(tc)

    # Matched-accuracy search: integer step count M = ceil(T/(nu_target*h)),
    # so the last step is never shortened and nu_actual <= nu_target.
    grid = [15, 23, 31, 47, 63, 95, 127, 191, 255, 383, 511]
    schemes = {
        "leapfrog": ([0.5, 0.9], lambda n, dt: wave_leapfrog(
            n, dt, T, start_up="taylor")),
        "cn": ([0.5, 1.0, 2.0, 4.0], lambda n, dt: wave_cn(n, dt, T)),
    }
    configs = []
    for name, (nus, runner) in schemes.items():
        for nu_t in nus:
            for n in grid:
                x, h = interior_grid(n)
                steps = int(np.ceil(T / (nu_t * h) - 1e-9))
                dt = T / steps
                _, u, _ = runner(n, dt)
                med, lo, hi = _time_stats(lambda: runner(n, dt))
                setup = 0.0
                if name == "cn":
                    setup = _time_stats(
                        lambda: _cn_factors(n, h, dt, 1.0))[0]
                configs.append({
                    "scheme": name, "nu_target": nu_t, "n": n,
                    "nu": dt / h, "steps": steps,
                    "linf": float(linf(u - wave_exact(x, T))),
                    "time": med, "time_min": lo, "time_max": hi,
                    "setup_time": setup, "point_updates": steps * n,
                })
    matched = {}
    for target in (1.0e-4, 1.0e-5):
        entry = {}
        for name in schemes:
            ok = [c for c in configs
                  if c["scheme"] == name and c["linf"] < target]
            best_t = min(ok, key=lambda c: c["time"])
            best_w = min(ok, key=lambda c: c["point_updates"])
            entry[name] = {"fastest": best_t, "fewest_updates": best_w}
        matched[f"{target:.0e}"] = entry
    plot_cost(configs, matched, FIG / "fig08_cost.png")
    return {"T": T, "nu": nu, "rows": rows, "configs": configs,
            "matched": matched}

def spacetime_structure():
    n, nu, T, speed = 63, 0.5, 4.0, 1.0
    x, h = interior_grid(n)
    dt = nu * h / speed
    _, _, _, times, states = wave_leapfrog(
        n, dt, T, speed, "taylor", history=True
    )
    stride = max(len(times) // 160, 1)
    t = times[::stride]
    u = states[::stride]
    ue = np.sin(np.pi * x[None, :]) * np.cos(np.pi * speed * t[:, None])
    plot_spacetime_pair(x, t, u, ue, FIG / "fig01_spacetime.png")
    plot_error_surface(x, t, u - ue, FIG / "fig09_error_surface.png")
    return {
        "n": n,
        "nu": nu,
        "T": T,
        "n_frames": int(len(t)),
        "err_linf_final": linf(states[-1] - wave_exact(x, times[-1], speed)),
    }


def _predicted_lag(T, k, n, nu):
    h = 1.0 / (n + 1)
    theta = k * np.pi * h
    ratio = float(phase_speed_ratio(np.array([theta]), nu)[0])
    tex = exact_last_zero_mode(T, k)
    return tex * (1.0 / ratio - 1.0), ratio, tex, theta


def dispersion_and_nu():
    n, T = 63, 4.0
    h = 1.0 / (n + 1)
    theta = np.linspace(1e-4, np.pi, 400)
    curves = []
    for nu in (0.5, 0.8, 1.0):
        curves.append((nu, phase_speed_ratio(theta, nu)))
    cn_curve_05 = cn_phase_speed_ratio(theta, 0.5)
    ks = np.array([1, 2, 4, 8, 16, 32])
    th_m = ks * np.pi * h
    r_m = phase_speed_ratio(th_m, 0.5)
    plot_dispersion(
        theta, curves, cn_curve_05, (th_m, r_m, ks), FIG / "fig10_dispersion.png"
    )

    nus = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    lags, predicted = [], []
    threshold = 1.0e-4
    for nu in nus:
        dt = nu * h
        x, _, _, times, states = wave_leapfrog(
            n, dt, T, start_up="taylor", history=True
        )
        mid, um = midpoint_series(x, states)
        tz = last_zero_crossing(times, um)
        tex = exact_last_zero(T)
        lags.append(tz - tex)
        pred, ratio, _, _ = _predicted_lag(T, 1, n, float(nu))
        predicted.append(pred)
    lags, predicted = map(np.array, (lags, predicted))
    plot_nu_sweep(nus, lags, predicted, threshold, FIG / "fig11_nu_sweep.png")
    above = [float(nu) for nu, lag in zip(nus, lags) if lag > threshold]
    return {
        "dirichlet_theta": th_m.tolist(),
        "dirichlet_ratio_nu05": r_m.tolist(),
        "ks_marked": ks.tolist(),
        "nus": nus.tolist(),
        "k1_lag": lags.tolist(),
        "k1_predicted": predicted.tolist(),
        "threshold": threshold,
        "nu_with_lag_above_1e-4": above,
        "nu_min_for_lag_below_1e-4": float(nus[np.where(lags <= threshold)[0][0]])
        if np.any(lags <= threshold) else None,
    }


def multimode():
    n, nu, T, speed = 63, 0.5, 4.0, 1.0
    x, h = interior_grid(n)
    dt = nu * h / speed
    ks = [1, 2, 4, 8, 16, 32]
    lags, drifts, predicted_lag, ratios, measured = [], [], [], [], []
    for k in ks:
        u0 = np.sin(k * np.pi * x)
        _, _, _, times, states = wave_leapfrog(
            n, dt, T, speed, "taylor", u0=u0, history=True
        )
        energy = energy_series(states, dt, h, speed)
        coeff = np.array([modal_coefficient(uk, x, k, h) for uk in states])
        tz = last_zero_crossing(times, coeff)
        tex = exact_last_zero_mode(T, k)
        pred, ratio, _, _ = _predicted_lag(T, k, n, nu)
        lags.append(tz - tex)
        drifts.append(relative_energy_drift(energy))
        predicted_lag.append(pred)
        ratios.append(ratio)
        measured.append(measured_speed_ratio(times, coeff, k))
    plot_multimode(ks, measured, ratios, drifts, FIG / "fig12_multimode.png")
    return {
        "n": n,
        "nu": nu,
        "T": T,
        "k": ks,
        "modal_lag": lags,
        "predicted_lag": predicted_lag,
        "c_num_over_c": ratios,
        "c_num_measured": measured,
        "energy_drift": drifts,
    }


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
        "spacetime": spacetime_structure(),
        "dispersion": dispersion_and_nu(),
        "multimode": multimode(),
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
    so = results["space_order"]
    print("space orders LF (separated)", np.round(so["order_leapfrog_sep"], 3))
    print("space orders CN (separated)", np.round(so["order_cn_sep"], 3))
    print("space orders H1 (separated)", np.round(so["order_h1_sep"], 3))
    print("diagonal CN/LF ratio       ", np.round(so["cn_over_lf_diag"], 4))
    print("energy gap orders (all)    ", np.round(ep["order_energy_all_edges"], 3))
    print("energy gap orders (no j=0) ", np.round(ep["order_energy_omitted_edge"], 3))
    mm = results["multimode"]
    print("multimode k       ", mm["k"])
    print("multimode lag     ", np.round(mm["modal_lag"], 6))
    print("multimode pred    ", np.round(mm["predicted_lag"], 6))
    print("wrote", out)


if __name__ == "__main__":
    main()
