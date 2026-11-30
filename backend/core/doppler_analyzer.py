import numpy as np
from scipy.optimize import least_squares


def flyby_frequency(times_s, emitted_hz, beta, closest_arrival_s, timescale_s):
    """Exact arrival-time curve for a stationary receiver and a rectilinear source.

    beta is source speed / sound speed. The timescale is closest range / source speed.
    """
    y = (np.asarray(times_s) - closest_arrival_s) / timescale_s + beta
    emission = (y - beta * np.sqrt(y * y + 1 - beta * beta)) / (1 - beta * beta)
    return emitted_hz / (1 + beta * emission / np.hypot(emission, 1))


def _rmse(observed, predicted) -> float:
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def fit_track(times, frequencies, bin_hz, sound_speed):
    span = times[-1] - times[0]
    middle = times - times[0]
    constant = _rmse(frequencies, frequencies.mean())
    linear = _rmse(frequencies, np.polyval(np.polyfit(middle, frequencies, 1), middle))
    edge_count = max(3, len(times) // 8)
    high = float(np.median(frequencies[:edge_count]))
    low = float(np.median(frequencies[-edge_count:]))
    result = {
        "status": "tonal_only",
        "observed_edge_drop_hz": high - low,
        "stationary_rmse_hz": constant,
        "linear_rmse_hz": linear,
        "flyby": None,
    }
    if len(times) < 16 or high - low < max(3 * bin_hz, 0.012 * high):
        return result
    result["status"] = "descending_tone"
    # Bound the transition to the observed interval. Short segments can be
    # monotonically descending while offering no evidence of flyby curvature.
    minimum = [max(1.0, low * 0.5), 0.001, span * 0.10, max(0.05, span * 0.025)]
    maximum = [high * 1.2, 0.9, span * 0.90, span * 2]
    scale = max(bin_hz / 2, 0.25)
    beta_guess = np.clip((high - low) / (high + low), 0.005, 0.8)
    stride = max(1, len(times) // 400)
    fit_t, fit_f = middle[::stride], frequencies[::stride]
    fits = [
        least_squares(
            lambda params: flyby_frequency(fit_t, *params) - fit_f,
            [np.mean([high, low]), beta_guess, span * fraction, max(0.06, span / 6)],
            bounds=(minimum, maximum), loss="soft_l1", f_scale=scale,
            x_scale="jac", max_nfev=100,
        )
        for fraction in (0.25, 0.5, 0.75)
    ]
    completed = [fit for fit in fits if fit.success]
    if not completed:
        return result
    params = min(completed, key=lambda fit: fit.cost).x
    predicted = flyby_frequency(middle, *params)
    rmse = _rmse(frequencies, predicted)
    emitted, beta, center, timescale = params
    better_than_linear = rmse < 0.75 * linear and linear - rmse > 0.25 * bin_hz
    well_fit = rmse <= max(bin_hz, 0.12 * (high - low)) and rmse < 0.5 * constant
    constrained = center > timescale * 0.6 and span - center > timescale * 0.6
    feasible_speed = 0.002 < beta < 0.899
    if better_than_linear and well_fit and constrained and feasible_speed:
        result["status"] = "doppler_like"
    result["flyby"] = {
        "model": "constant_frequency_rectilinear_retarded_v1",
        "rmse_hz": rmse,
        "emitted_hz": float(emitted),
        "source_speed_m_s": float(beta * sound_speed),
        "timescale_s": float(timescale),
        "closest_approach_arrival_s": float(times[0] + center),
        "predicted_hz": predicted.round(5).tolist(),
    }
    return result
