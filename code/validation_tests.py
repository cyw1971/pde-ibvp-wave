"""Unit checks for the two wave schemes."""
import numpy as np

from diagnostics import energy_series, l2, linf, relative_energy_drift
from wave_schemes import interior_grid, wave_cn, wave_exact, wave_leapfrog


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


if __name__ == "__main__":
    for fn in (
        test_centre_taylor,
        test_copy_is_larger,
        test_cn_smooth,
        test_energy_drift,
        test_nu1_roundoff,
    ):
        fn()
        print("ok", fn.__name__)
    print("ALL VALIDATION TESTS PASSED")
