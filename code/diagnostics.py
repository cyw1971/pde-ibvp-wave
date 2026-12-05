"""Energy, phase, and error diagnostics for the Dirichlet wave."""
from __future__ import annotations

import numpy as np

from wave_schemes import spatial_laplacian


def l2(error, h):
    return float(np.sqrt(h * np.sum(error * error)))


def linf(error):
    return float(np.max(np.abs(error)))


def h1_seminorm(error, h):
    """Discrete H^1 seminorm of a Dirichlet interior vector."""
    e = pad_dirichlet(error)
    de = (e[1:] - e[:-1]) / h
    return float(np.sqrt(h * np.sum(de * de)))


def phase_speed_ratio(theta, nu):
    """c_num/c = 2 arcsin(ν sin(θ/2)) / (ν θ) on the resolved branch."""
    theta = np.asarray(theta, dtype=float)
    out = np.ones_like(theta)
    nz = np.abs(theta) > 1e-14
    arg = np.clip(nu * np.sin(0.5 * theta[nz]), -1.0, 1.0)
    out[nz] = 2.0 * np.arcsin(arg) / (nu * theta[nz])
    return out


def cn_phase_speed_ratio(theta, nu):
    """CN dispersion: c_num/c = 2 arctan(ν sin(θ/2)) / (ν θ)."""
    theta = np.asarray(theta, dtype=float)
    out = np.ones_like(theta)
    nz = np.abs(theta) > 1e-14
    out[nz] = 2.0 * np.arctan(nu * np.sin(0.5 * theta[nz])) / (nu * theta[nz])
    return out


def modal_coefficient(u, x, k, h):
    phi = np.sin(k * np.pi * x)
    denom = h * np.dot(phi, phi)
    return float(h * np.dot(u, phi) / denom)


def exact_last_zero_mode(t_final, k):
    half = 0.5 / k
    m = int(np.floor((t_final / half - 1.0) / 2.0 + 1e-12))
    return (2 * m + 1) * half


def pad_dirichlet(u):
    return np.concatenate(([0.0], np.asarray(u, dtype=float), [0.0]))


def staggered_energy(u_next, u_cur, dt, h, c=1.0, include_left_edge=True):
    """Worksheet energy at n+1/2: kinetic on interior nodes, potential on all edges."""
    un = pad_dirichlet(u_next)
    uc = pad_dirichlet(u_cur)
    kinetic = (un[1:-1] - uc[1:-1]) / dt
    d_next = (un[1:] - un[:-1]) / h
    d_cur = (uc[1:] - uc[:-1]) / h
    if not include_left_edge:
        d_next = d_next[1:]
        d_cur = d_cur[1:]
    return float(0.5 * h * np.sum(kinetic * kinetic)
                 + 0.5 * c * c * h * np.sum(d_next * d_cur))


def energy_series(states, dt, h, c=1.0, include_left_edge=True):
    return np.array([
        staggered_energy(states[k + 1], states[k], dt, h, c, include_left_edge)
        for k in range(len(states) - 1)
    ])


def cn_system_energy(u, v, h, c=1.0):
    """Exact conserved discrete energy of CN on (U, V): 1/2 ||V||_{L^2_h}^2 + c^2/2 |U|_{H^1_h}^2."""
    v = np.asarray(v, dtype=float)
    kin = 0.5 * h * float(np.dot(v, v))
    pot = 0.5 * (c ** 2) * (h1_seminorm(u, h) ** 2)
    return float(kin + pot)


def cn_energy_series(states, velocities, h, c=1.0):
    return np.array([
        cn_system_energy(uk, vk, h, c)
        for uk, vk in zip(states, velocities)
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


def zero_crossing_times(times, values):
    t = np.asarray(times, dtype=float)
    u = np.asarray(values, dtype=float)
    zeros = []
    for i in range(len(u) - 1):
        if u[i] * u[i + 1] <= 0.0 and u[i] != u[i + 1]:
            w = u[i] / (u[i] - u[i + 1])
            zeros.append(t[i] + w * (t[i + 1] - t[i]))
    return np.array(zeros, dtype=float)


def measured_speed_ratio(times, coeff, k):
    """c_num/c from median spacing of modal-coefficient zeros."""
    zeros = zero_crossing_times(times, coeff)
    if zeros.size < 3:
        return float("nan")
    spacing = float(np.median(np.diff(zeros)))
    return 1.0 / (k * spacing)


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
