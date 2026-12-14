"""Unit checks for the two wave schemes."""
import numpy as np

from diagnostics import (
    cn_energy_series,
    energy_series,
    exact_last_zero_mode,
    h1_seminorm,
    l2,
    last_zero_crossing,
    linf,
    measured_speed_ratio,
    modal_coefficient,
    pairwise_orders,
    phase_speed_ratio,
    relative_energy_drift,
    staggered_energy,
)
from wave_schemes import (
    interior_grid,
    semidiscrete_exact,
    wave_cn,
    wave_exact,
    wave_leapfrog,
)


def test_centre_taylor():
    x, u, t = wave_leapfrog(63, 0.006, 0.05, start_up="taylor")
    ue = wave_exact(x, 0.05)
    mid = int(np.argmin(np.abs(x - 0.5)))
    assert abs(t - 0.05) < 1e-12
    assert abs(u[mid] - ue[mid]) < 5e-4
    assert linf(u - ue) < 1e-2


def test_copy_is_larger():
    x, u_t, _ = wave_leapfrog(63, 0.006, 0.05, start_up="taylor")
    _, u_c, _ = wave_leapfrog(63, 0.006, 0.05, start_up="copy")
    ue = wave_exact(x, 0.05)
    assert linf(u_c - ue) > 5 * linf(u_t - ue)


def test_cn_smooth():
    x, u, t = wave_cn(63, 0.006, 0.05)
    ue = wave_exact(x, 0.05)
    assert abs(t - 0.05) < 1e-12
    assert linf(u - ue) < 1e-3


def test_energy_drift():
    n = 63
    h = 1.0 / (n + 1)
    dt = 0.5 * h
    _, _, _, _, states = wave_leapfrog(n, dt, 4.0, start_up="taylor", history=True)
    energy = energy_series(states, dt, h)
    assert relative_energy_drift(energy) < 1e-11


def test_nu1_roundoff():
    n = 63
    h = 1.0 / (n + 1)
    x, u, t = wave_leapfrog(n, h, 2.0, start_up="taylor")
    assert linf(u - wave_exact(x, t)) < 1e-12


def test_dispersion_nu1_is_unity():
    theta = np.linspace(0.05, np.pi, 40)
    ratio = phase_speed_ratio(theta, 1.0)
    assert np.max(np.abs(ratio - 1.0)) < 1e-12


def test_h1_tracks_smooth_phase_error():
    n = 63
    h = 1.0 / (n + 1)
    x, h = interior_grid(n)
    _, u, t = wave_leapfrog(n, 0.5 * h, 0.5, start_up="taylor")
    e = u - wave_exact(x, t)
    ratio = h1_seminorm(e, h) / l2(e, h)
    assert 2.5 < ratio < 4.0


def test_even_mode_uses_modal_coeff():
    n, k, nu, T = 63, 2, 0.5, 4.0
    x, h = interior_grid(n)
    dt = nu * h
    u0 = np.sin(k * np.pi * x)
    _, _, _, times, states = wave_leapfrog(
        n, dt, T, start_up="taylor", u0=u0, history=True
    )
    mid = int(np.argmin(np.abs(x - 0.5)))
    assert np.max(np.abs(states[:, mid])) < 1e-12
    coeff = np.array([modal_coefficient(uk, x, k, h) for uk in states])
    tz = last_zero_crossing(times, coeff)
    assert np.isfinite(tz)
    assert abs(tz - exact_last_zero_mode(T, k)) < 0.02
    r_meas = measured_speed_ratio(times, coeff, k)
    theta = k * np.pi * h
    r_th = float(phase_speed_ratio(np.array([theta]), nu)[0])
    assert abs(r_meas - r_th) < 5e-4


def test_separated_spatial_vs_diagonal_ratio():
    ns = [31, 63, 127]
    T = 0.5
    dt_frozen = 1.0 / 16384.0
    hs, err_lf_s, err_cn_s, err_sd = [], [], [], []
    for n in ns:
        x, h = interior_grid(n)
        ue = wave_exact(x, T)
        usd, _, _ = semidiscrete_exact(x, T, h)
        _, u_lf, _ = wave_leapfrog(n, dt_frozen, T, start_up="taylor")
        _, u_cn, _ = wave_cn(n, dt_frozen, T)
        hs.append(h)
        err_sd.append(l2(usd - ue, h))
        err_lf_s.append(l2(u_lf - ue, h))
        err_cn_s.append(l2(u_cn - ue, h))
    # Separated spatial errors agree between LF, CN, and semidiscrete to < 0.2%
    assert abs(err_lf_s[-1] - err_cn_s[-1]) / err_lf_s[-1] < 2e-3
    assert abs(err_lf_s[-1] - err_sd[-1]) / err_sd[-1] < 2e-3
    assert np.min(pairwise_orders(hs, err_lf_s)) > 1.99
    # Diagonal nu = 0.5 splits CN / LF by (1 + 2 nu^2)/(1 - nu^2) = 2.0
    x, h = interior_grid(127)
    ue = wave_exact(x, T)
    _, u_lf_d, _ = wave_leapfrog(127, 0.5 * h, T, start_up="taylor")
    _, u_cn_d, _ = wave_cn(127, 0.5 * h, T)
    ratio = l2(u_cn_d - ue, h) / l2(u_lf_d - ue, h)
    assert abs(ratio - 2.0) < 5e-3


def test_cn_energy_conservation_above_cfl():
    n = 99
    x, h = interior_grid(n)
    u0 = np.sin(n * np.pi * x)
    _, _, _, _, _, states, vels = wave_cn(
        n, 1.01 * h, 1.5, u0=u0, history=True, return_velocity=True
    )
    e_cn = cn_energy_series(states, vels, h)
    assert relative_energy_drift(e_cn) < 1e-12


def test_energy_discretisation_order_and_left_edge():
    ns = [31, 63, 127, 255]
    e_ex = np.pi ** 2 / 4.0
    hs, g_all, g_bad = [], [], []
    for n in ns:
        _, h = interior_grid(n)
        dt = 0.5 * h
        _, _, _, _, st = wave_leapfrog(n, dt, dt, start_up="taylor", history=True)
        hs.append(h)
        g_all.append(abs(staggered_energy(st[1], st[0], dt, h, 1.0, True) - e_ex))
        g_bad.append(abs(staggered_energy(st[1], st[0], dt, h, 1.0, False) - e_ex))
    assert np.min(pairwise_orders(hs, g_all)) > 1.98
    assert 0.95 < pairwise_orders(hs, g_bad)[-1] < 1.05


def test_leapfrog_truncation_error_formula():
    """tau = ((dt)^2 - h^2)/12 * u_xxxx + O(dt^4 + h^4) for the exact solution."""
    x0, t0 = 0.3, 0.4
    for h, dt in ((1e-2, 5e-3), (5e-3, 2.5e-3), (5e-3, 5e-3 * 1.5)):
        u = lambda x, t: np.sin(np.pi * x) * np.cos(np.pi * t)
        tau = ((u(x0, t0 + dt) - 2 * u(x0, t0) + u(x0, t0 - dt)) / dt ** 2
               - (u(x0 + h, t0) - 2 * u(x0, t0) + u(x0 - h, t0)) / h ** 2)
        pred = (dt ** 2 - h ** 2) / 12.0 * np.pi ** 4 * u(x0, t0)
        assert abs(tau - pred) < 0.02 * abs(pred) + 1e-9


def test_zero_data_stays_zero():
    """Edge case: u0 = 0, v0 = 0 must give identically zero for both schemes."""
    n = 31
    _, h = interior_grid(n)
    zero = np.zeros(n)
    _, u_lf, _ = wave_leapfrog(n, 0.5 * h, 0.25, u0=zero)
    _, u_cn, _ = wave_cn(n, 0.5 * h, 0.25, u0=zero, v0=zero)
    assert np.max(np.abs(u_lf)) == 0.0
    assert np.max(np.abs(u_cn)) == 0.0


if __name__ == "__main__":
    for fn in (
        test_centre_taylor,
        test_copy_is_larger,
        test_cn_smooth,
        test_energy_drift,
        test_nu1_roundoff,
        test_dispersion_nu1_is_unity,
        test_h1_tracks_smooth_phase_error,
        test_even_mode_uses_modal_coeff,
        test_separated_spatial_vs_diagonal_ratio,
        test_cn_energy_conservation_above_cfl,
        test_energy_discretisation_order_and_left_edge,
        test_leapfrog_truncation_error_formula,
        test_zero_data_stays_zero,
    ):
        fn()
        print("ok", fn.__name__)
    print("ALL VALIDATION TESTS PASSED")
