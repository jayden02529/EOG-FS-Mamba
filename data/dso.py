"""Numba kernels from the strict-prefix velocity-gated detrending probe."""

import numpy as np
from numba import njit


@njit(cache=True)
def causal_online_scale_huber(
    x, fs, tau_std_s=60.0, init_std=150.0, init_weight_s=2.0, huber_k=2.5, variable_step=True,
):
    """Preserve the scalar operation order used in the DSO probe."""
    n, c = x.shape
    alpha_min = 1.0 / max(tau_std_s * fs, 1.0)
    t0 = max(1.0, init_weight_s * fs)
    out = np.empty((n, c), dtype=np.float32)
    var = np.full(c, init_std * init_std, dtype=np.float64)
    for i in range(n):
        alpha = max(1.0 / (i + t0), alpha_min) if variable_step else alpha_min
        for j in range(c):
            val = float(x[i, j])
            std = np.sqrt(max(var[j], 1e-6))
            lim = huber_k * std
            eff = val
            if eff > lim:
                eff = lim
            elif eff < -lim:
                eff = -lim
            var[j] = (1.0 - alpha) * var[j] + alpha * eff * eff
            out[i, j] = np.float32(val / np.sqrt(max(var[j], 1e-6)))
    return out


@njit(cache=True)
def velocity_gated_dso(
    x, fs, f_leak, theta, tau_slope_s=5.0, tau_noise_s=10.0, blink_guard=True, slope_clip_uv_s=200.0,
):
    """Estimate drift with the probe's DSO observer (mode_id == 0)."""
    n, c = x.shape
    dt = 1.0 / fs
    alpha_leak = 1.0 - np.exp(-2.0 * np.pi * f_leak * dt)
    alpha_slope_min = 1.0 / max(tau_slope_s * fs, 1.0)
    t0_slope = 0.5 * fs
    alpha_noise_min = 1.0 / max(tau_noise_s * fs, 1.0)
    t0_noise = 1.0 * fs
    alpha_y_min = 1.0 / max(60.0 * fs, 1.0)
    t0_y = 2.0 * fs
    cooldown_len = int(round(0.25 * fs))

    out = np.empty((n, c), dtype=np.float32)
    b = np.empty(c, dtype=np.float64)
    slope = np.zeros(c, dtype=np.float64)
    r_var = np.full(c, 2.5 * 2.5, dtype=np.float64)
    y_var = np.full(c, 150.0 * 150.0, dtype=np.float64)
    cooldown = np.zeros(c, dtype=np.int32)
    fix_count = np.zeros(c, dtype=np.float64)

    for j in range(c):
        b[j] = float(x[0, j])
        out[0, j] = 0.0

    for i in range(1, n):
        a_n = max(1.0 / (i + t0_noise), alpha_noise_min)
        a_y = max(1.0 / (i + t0_y), alpha_y_min)
        for j in range(c):
            xi = float(x[i, j])
            dx = xi - float(x[i - 1, j])
            r = dx - slope[j] * dt
            r_abs = abs(r)

            r_std = np.sqrt(max(r_var[j], 0.25))
            r_eff = min(r_abs, 2.0 * r_std)
            r_var[j] = (1.0 - a_n) * r_var[j] + a_n * r_eff * r_eff

            thresh = theta * r_std
            ratio = r_abs / max(thresh, 1e-6)
            w_fix = 1.0 / (1.0 + ratio * ratio * ratio * ratio)

            if blink_guard:
                if r_abs > max(3.5 * thresh, 12.0):
                    cooldown[j] = cooldown_len
                elif cooldown[j] > 0:
                    cooldown[j] -= 1
                leak_gate = 0.0 if cooldown[j] > 0 else w_fix
                slope_gate = 0.0 if cooldown[j] > 0 else w_fix
            else:
                leak_gate = w_fix
                slope_gate = w_fix

            fix_count[j] += slope_gate
            a_s = max(1.0 / (fix_count[j] + t0_slope), alpha_slope_min) * slope_gate
            raw_s = dx / dt
            if raw_s > slope_clip_uv_s:
                raw_s = slope_clip_uv_s
            elif raw_s < -slope_clip_uv_s:
                raw_s = -slope_clip_uv_s
            slope[j] = (1.0 - a_s) * slope[j] + a_s * raw_s

            b_pred = b[j] + slope[j] * dt
            y_pred = xi - b_pred
            y_std = np.sqrt(max(y_var[j], 100.0))
            lim = 2.5 * y_std
            y_clip = y_pred
            if y_clip > lim:
                y_clip = lim
            elif y_clip < -lim:
                y_clip = -lim

            b[j] = b_pred + alpha_leak * leak_gate * y_clip
            y = xi - b[j]

            y_eff = y
            if y_eff > lim:
                y_eff = lim
            elif y_eff < -lim:
                y_eff = -lim
            y_var[j] = (1.0 - a_y) * y_var[j] + a_y * y_eff * y_eff

            out[i, j] = np.float32(y)
    return out


@njit(cache=True)
def causal_blink_cooldown_mask(
    x, fs, theta=3.5, tau_slope_s=5.0, tau_noise_s=10.0, slope_clip_uv_s=200.0,
):
    """Strictly causal blink/artifact cooldown mask matching velocity_gated_dso."""
    n, c = x.shape
    dt = 1.0 / fs
    alpha_slope_min = 1.0 / max(tau_slope_s * fs, 1.0)
    t0_slope = 0.5 * fs
    alpha_noise_min = 1.0 / max(tau_noise_s * fs, 1.0)
    t0_noise = 1.0 * fs
    cooldown_len = int(round(0.25 * fs))

    frozen = np.zeros((n, c), dtype=np.bool_)
    slope = np.zeros(c, dtype=np.float64)
    r_var = np.full(c, 2.5 * 2.5, dtype=np.float64)
    cooldown = np.zeros(c, dtype=np.int32)
    fix_count = np.zeros(c, dtype=np.float64)

    for i in range(1, n):
        a_n = max(1.0 / (i + t0_noise), alpha_noise_min)
        for j in range(c):
            xi = float(x[i, j])
            dx = xi - float(x[i - 1, j])
            r = dx - slope[j] * dt
            r_abs = abs(r)

            r_std = np.sqrt(max(r_var[j], 0.25))
            r_eff = min(r_abs, 2.0 * r_std)
            r_var[j] = (1.0 - a_n) * r_var[j] + a_n * r_eff * r_eff

            thresh = theta * r_std
            ratio = r_abs / max(thresh, 1e-6)
            w_fix = 1.0 / (1.0 + ratio * ratio * ratio * ratio)

            if r_abs > max(3.5 * thresh, 12.0):
                cooldown[j] = cooldown_len
            elif cooldown[j] > 0:
                cooldown[j] -= 1

            if cooldown[j] > 0:
                frozen[i, j] = True
                slope_gate = 0.0
            else:
                slope_gate = w_fix

            fix_count[j] += slope_gate
            a_s = max(1.0 / (fix_count[j] + t0_slope), alpha_slope_min) * slope_gate
            raw_s = dx / dt
            if raw_s > slope_clip_uv_s:
                raw_s = slope_clip_uv_s
            elif raw_s < -slope_clip_uv_s:
                raw_s = -slope_clip_uv_s
            slope[j] = (1.0 - a_s) * slope[j] + a_s * raw_s

    return frozen


@njit(cache=True)
def causal_online_scale_std_frozen(
    x, fs, freeze_mask, tau_std_s=60.0, init_std=150.0, init_weight_s=2.0, huber_k=2.5, variable_step=True,
):
    """Causal Huber running std that freezes variance updates during blink cooldown."""
    n, c = x.shape
    alpha_min = 1.0 / max(tau_std_s * fs, 1.0)
    t0 = max(1.0, init_weight_s * fs)
    stds = np.empty((n, c), dtype=np.float32)
    var = np.full(c, init_std * init_std, dtype=np.float64)
    eff_count = np.zeros(c, dtype=np.float64)
    for i in range(n):
        for j in range(c):
            if not freeze_mask[i, j]:
                alpha = max(1.0 / (eff_count[j] + t0), alpha_min) if variable_step else alpha_min
                eff_count[j] += 1.0
                val = float(x[i, j])
                std = np.sqrt(max(var[j], 1e-6))
                lim = huber_k * std
                eff = val
                if eff > lim:
                    eff = lim
                elif eff < -lim:
                    eff = -lim
                var[j] = (1.0 - alpha) * var[j] + alpha * eff * eff
            stds[i, j] = np.float32(np.sqrt(max(var[j], 1e-6)))
    return stds

