"""Two justified schemes for u_tt = c^2 u_xx with homogeneous Dirichlet data.

Scheme A: leapfrog with Taylor or copy start-up and an unequal last step.
Scheme B: Crank--Nicolson on the first-order system (U, V) = (u, u_t).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized


def interior_grid(n):
    """Interior nodes x_j = j h, j = 1..n, h = 1/(n+1)."""
    h = 1.0 / (n + 1)
    x = np.arange(1, n + 1, dtype=float) * h
    return x, h


def wave_exact(x, t, speed=1.0):
    return np.sin(np.pi * x) * np.cos(np.pi * speed * t)


def wave_mode_exact(x, t, k=1, speed=1.0):
    return np.sin(k * np.pi * x) * np.cos(k * np.pi * speed * t)


def semidiscrete_exact(x, t, h, speed=1.0):
    """Same-grid modal solution of U'' = c^2 D_xx U for U(0) = sin(pi x), U'(0) = 0.

    The discrete Laplacian eigenvalue is -mu with
        mu = 4 sin^2(pi h / 2) / h^2,
    so the oscillation frequency is c * sqrt(mu).
    """
    mu = 4.0 * np.sin(0.5 * np.pi * h) ** 2 / h ** 2
    omega = speed * np.sqrt(mu)
    return np.sin(np.pi * x) * np.cos(omega * t), mu, omega


def spatial_laplacian(u):
    """u_{j-1} - 2 u_j + u_{j+1} with zero Dirichlet neighbours."""
    u_left = np.concatenate(([0.0], u[:-1]))
    u_right = np.concatenate((u[1:], [0.0]))
    return u_left - 2.0 * u + u_right


def _end_tol(final_time):
    return 8.0 * np.finfo(float).eps * max(abs(final_time), np.finfo(float).tiny)


def leapfrog_wave_step(u_previous, u_current, courant):
    lap = spatial_laplacian(u_current)
    return 2.0 * u_current - u_previous + courant ** 2 * lap


def wave_leapfrog(
    n,
    dt,
    final_time,
    speed=1.0,
    start_up="taylor",
    u0=None,
    history=False,
    enforce_cfl=True,
):
    """Leapfrog IBVP. Returns (x, u, t) or (x, u, t, times, states) if history."""
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if not np.isfinite(final_time) or final_time < 0.0:
        raise ValueError(f"final_time must be finite and nonnegative, got {final_time!r}")
    x, h = interior_grid(n)
    if u0 is None:
        u_init = np.sin(np.pi * x)
    else:
        u_init = np.asarray(u0, dtype=float).copy()
        if u_init.shape != (n,):
            raise ValueError("u0 must have shape (n,)")

    times = [0.0]
    states = [u_init.copy()]
    remaining = final_time - 0.0
    if remaining <= _end_tol(final_time):
        if history:
            return x, u_init, 0.0, np.array(times), np.array(states)
        return x, u_init, 0.0

    first = min(dt, remaining)
    c_first = speed * first / h
    if enforce_cfl and abs(c_first) > 1.0 + 1e-14:
        raise ValueError("wave CFL |c| <= 1 violated on the first step")
    if start_up == "copy":
        u = u_init.copy()
    elif start_up == "taylor":
        u = u_init + 0.5 * c_first * c_first * spatial_laplacian(u_init)
    else:
        raise ValueError(f"unknown start_up {start_up!r}")
    u_prev = u_init
    t = first
    prev_step = first
    times.append(t)
    states.append(u.copy())

    while True:
        remaining = final_time - t
        if remaining <= _end_tol(final_time):
            break
        step = min(dt, remaining)
        c = speed * step / h
        if enforce_cfl and abs(c) > 1.0 + 1e-14:
            raise ValueError("wave CFL |c| <= 1 violated on the executed step")
        if abs(step - prev_step) > 1e-14:
            u_next = (
                u
                + (step / prev_step) * (u - u_prev)
                + 0.5 * speed ** 2 * step * (prev_step + step) * spatial_laplacian(u) / h ** 2
            )
        else:
            u_next = leapfrog_wave_step(u_prev, u, c)
        t_new = t + step
        if t_new <= t:
            raise RuntimeError(f"time advancement stalled at t={t!r}")
        u_prev, u = u, u_next
        t = t_new
        prev_step = step
        times.append(t)
        states.append(u.copy())

    if history:
        return x, u, t, np.asarray(times), np.asarray(states)
    return x, u, t


def _cn_factors(n, h, dt, speed):
    e = np.ones(n)
    lap = diags([e[1:], -2.0 * e, e[:-1]], [-1, 0, 1], format="csc")
    L = (speed ** 2 / h ** 2) * lap
    ident = eye(n, format="csc")
    A = ident - (dt ** 2 / 4.0) * L
    B = ident + (dt ** 2 / 4.0) * L
    return factorized(A), B, L


def wave_cn(
    n,
    dt,
    final_time,
    speed=1.0,
    u0=None,
    v0=None,
    history=False,
    return_velocity=False,
):
    """Crank--Nicolson on u_t = v, v_t = c^2 u_xx. One-step, no leapfrog start-up.

    With L_h the discrete c^2 d^2/dx^2 operator,
        (I - dt^2/4 L_h) U^{n+1} = (I + dt^2/4 L_h) U^n + dt V^n,
        V^{n+1} = 2 (U^{n+1} - U^n)/dt - V^n.
    The last step rebuilds the factors if s != dt.
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if not np.isfinite(final_time) or final_time < 0.0:
        raise ValueError(f"final_time must be finite and nonnegative, got {final_time!r}")
    x, h = interior_grid(n)
    u = np.sin(np.pi * x) if u0 is None else np.asarray(u0, dtype=float).copy()
    v = np.zeros(n) if v0 is None else np.asarray(v0, dtype=float).copy()
    times = [0.0]
    states = [u.copy()]
    velocities = [v.copy()]
    t = 0.0
    solve, B, _L = _cn_factors(n, h, dt, speed)
    cached_dt = dt

    def step_once(u, v, step):
        nonlocal solve, B, cached_dt
        if abs(step - cached_dt) > 1e-14:
            solve, B, _ = _cn_factors(n, h, step, speed)
            cached_dt = step
        u_new = solve(B @ u + step * v)
        v_new = 2.0 * (u_new - u) / step - v
        return u_new, v_new

    while True:
        remaining = final_time - t
        if remaining <= _end_tol(final_time):
            break
        step = min(dt, remaining)
        u, v = step_once(u, v, step)
        t_new = t + step
        if t_new <= t:
            raise RuntimeError(f"time advancement stalled at t={t!r}")
        t = t_new
        times.append(t)
        states.append(u.copy())
        velocities.append(v.copy())

    if history and return_velocity:
        return x, u, v, t, np.asarray(times), np.asarray(states), np.asarray(velocities)
    if history:
        return x, u, t, np.asarray(times), np.asarray(states)
    if return_velocity:
        return x, u, v, t
    return x, u, t
