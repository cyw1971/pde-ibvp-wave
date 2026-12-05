"""Energy, phase, and error diagnostics for the Dirichlet wave."""
from __future__ import annotations

import numpy as np

from wave_schemes import spatial_laplacian


def l2(error, h):
    return float(np.sqrt(h * np.sum(error * error)))


def linf(error):
    return float(np.max(np.abs(error)))


def pad_dirichlet(u):
    return np.concatenate(([0.0], np.asarray(u, dtype=float), [0.0]))


def staggered_energy(u_next, u_cur, dt, h, c=1.0):
    """Worksheet energy at n+1/2: kinetic on interior nodes, potential on all edges."""
    un = pad_dirichlet(u_next)
    uc = pad_dirichlet(u_cur)
    kinetic = (un[1:-1] - uc[1:-1]) / dt
    d_next = (un[1:] - un[:-1]) / h
    d_cur = (uc[1:] - uc[:-1]) / h
    return float(0.5 * h * np.sum(kinetic * kinetic)
                 + 0.5 * c * c * h * np.sum(d_next * d_cur))


def energy_series(states, dt, h, c=1.0):
    return np.array([
        staggered_energy(states[k + 1], states[k], dt, h, c)
        for k in range(len(states) - 1)
    ])


def relative_energy_drift(energy):
    e0 = energy[0]
    return float(np.max(np.abs(energy - e0)) / abs(e0))


def pairwise_orders(scales, errors):
    scales = np.asarray(scales, dtype=float)
    errors = np.asarray(errors, dtype=float)
    return (np.log(errors[:-1]) - np.log(errors[1:])) / (
        np.log(scales[:-1]) - np.log(scales[1:])
    )


def last_zero_crossing(times, values, tmin=0.2):
    t = np.asarray(times, dtype=float)
    u = np.asarray(values, dtype=float)
    for i in range(len(u) - 2, -1, -1):
        if t[i] < tmin:
            break
        if u[i] * u[i + 1] <= 0.0:
            if u[i] == u[i + 1]:
                return float(t[i])
            w = u[i] / (u[i] - u[i + 1])
            return float(t[i] + w * (t[i + 1] - t[i]))
    return float("nan")


def exact_last_zero(t_final):
    k = int(np.floor((t_final - 0.5) + 1e-12))
    return 0.5 + k


def midpoint_series(x, states):
    mid = int(np.argmin(np.abs(x - 0.5)))
    return mid, states[:, mid]


def discrete_operator_energy(u, h, c=1.0):
    """(1/2) ||v||^2 + (1/2) (-c^2 U · D_xx U) h; used only as a check."""
    lap = spatial_laplacian(u)
    return float(-0.5 * c * c * h * np.dot(u, lap) / h ** 2)
