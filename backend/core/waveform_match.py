from math import gcd

import numpy as np
from scipy.signal import correlate, resample_poly

MATCH_RATE = 4_000
MIN_RMS = 1e-4


def match_signal(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    factor = gcd(MATCH_RATE, sample_rate)
    wave = resample_poly(samples, MATCH_RATE // factor, sample_rate // factor)
    # Reduce slowly varying and tonal energy while preserving the sample origin.
    return wave - .85 * np.r_[wave[0], wave[:-1]]


def waveform_stats(left, right) -> tuple[bool, bool, float | None]:
    a = left - np.mean(left, dtype=np.float64)
    b = right - np.mean(right, dtype=np.float64)
    a_energy = np.dot(a, a)
    b_energy = np.dot(b, b)
    a_active = bool(a_energy >= len(a) * MIN_RMS**2)
    b_active = bool(b_energy >= len(b) * MIN_RMS**2)
    score = float(np.clip(np.dot(a, b) / np.sqrt(a_energy * b_energy), -1, 1)) if a_active and b_active else None
    return a_active, b_active, score


def find_waveform_peak(template, signal, first, last, *, minimum_score, minimum_margin):
    """Find a distinctive normalized correlation peak over inclusive start indices."""
    size = len(template)
    low, high = max(first, 0), min(last, len(signal) - size)
    if low > high:
        return None
    center = template.astype(np.float64)
    center -= center.mean()
    energy = np.dot(center, center)
    if energy < size * MIN_RMS**2:
        return None
    search = np.asarray(signal[low:high + size], dtype=np.float64)
    sums = np.r_[0.0, np.cumsum(search)]
    squares = np.r_[0.0, np.cumsum(search**2)]
    variance = squares[size:] - squares[:-size] - (sums[size:] - sums[:-size])**2 / size
    covariances = correlate(search, center, mode="valid", method="fft")
    denominator = np.sqrt(np.maximum(0, variance) * energy)
    active = variance >= size * MIN_RMS**2
    scores = np.divide(covariances, denominator, out=np.full_like(covariances, -1.0), where=active)
    best = int(np.argmax(scores))
    score = float(np.clip(scores[best], -1, 1))
    if score < minimum_score:
        return None
    guard = round(.008 * MATCH_RATE)
    alternatives = np.r_[scores[:max(0, best - guard)], scores[best + guard + 1:]]
    if alternatives.size and score - np.max(alternatives) < minimum_margin:
        return None
    return low + best, score
