from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from .adsb_loader import Receiver, Track

MAX_GAP_S = 15.0
MAX_RANGE_M = 25_000.0
MIN_COVERAGE = 0.9


def ecef(positions):
    lat, lon, alt = np.asarray(positions).T
    lat, lon = np.radians(lat), np.radians(lon)
    a, eccentricity_squared = 6_378_137, 0.00669437999014
    radius = a / np.sqrt(1 - eccentricity_squared * np.sin(lat)**2)
    return np.stack([
        (radius + alt) * np.cos(lat) * np.cos(lon),
        (radius + alt) * np.cos(lat) * np.sin(lon),
        (radius * (1 - eccentricity_squared) + alt) * np.sin(lat),
    ], axis=-1)


@dataclass
class _ArrivalSegment:
    emitted_s: np.ndarray
    arrival_s: np.ndarray
    position: PchipInterpolator
    velocity: PchipInterpolator
    sound_speed: float

    def _range(self, emission):
        return np.linalg.norm(self.position(emission), axis=-1)

    def _radial(self, emission, distance):
        projected = np.sum(self.position(emission) * self.velocity(emission), axis=-1)
        return np.divide(projected, distance, out=np.zeros_like(distance), where=distance > 0)

    def ratios(self, times):
        interval = (times >= self.arrival_s[0]) & (times <= self.arrival_s[-1])
        mask = np.flatnonzero(interval)
        if not mask.size:
            return mask, np.array([])
        # Invert arrival time in bulk, then refine with Newton updates on the
        # monotone propagation map. A bracketed solve handles slow convergence.
        time = times[mask]
        lower = np.clip(np.searchsorted(self.arrival_s, time) - 1, 0, len(self.arrival_s) - 2)
        emission = np.interp(time, self.arrival_s, self.emitted_s)
        for _ in range(4):
            distance = self._range(emission)
            error = emission + distance / self.sound_speed - time
            emission = np.clip(
                emission - error / (1 + self._radial(emission, distance) / self.sound_speed),
                self.emitted_s[lower], self.emitted_s[lower + 1],
            )
        error = np.abs(emission + self._range(emission) / self.sound_speed - time)
        for index in np.flatnonzero(error > 1e-5):
            bracket = self.emitted_s[lower[index]:lower[index] + 2]
            emission[index] = brentq(
                lambda t: t + self._range(t) / self.sound_speed - time[index], *bracket,
            )
        distance = self._range(emission)
        usable = (distance >= 1) & (distance <= MAX_RANGE_M)
        radial = self._radial(emission[usable], distance[usable])
        return mask[usable], 1 / (1 + radial / self.sound_speed)


def _speed_upper_bound(path: PchipInterpolator) -> float:
    # Each coordinate's velocity is quadratic within an interpolation interval.
    # Bounds at the knots and the interior vertex give a conservative norm bound.
    a, b, c = path.derivative().c
    duration = np.diff(path.x)[:, None]
    vertex = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a != 0)
    vertex = np.clip(vertex, 0, duration)
    end = a * duration**2 + b * duration + c
    interior = a * vertex**2 + b * vertex + c
    coordinate_bound = np.maximum.reduce([np.abs(c), np.abs(end), np.abs(interior)])
    return float(np.max(np.linalg.norm(coordinate_bound, axis=1)))


def _segments(track: Track, receiver: Receiver, sound_speed: float, duration_s: float):
    clock = receiver.start_epoch_s
    guard = 2 * MAX_GAP_S + receiver.clock_uncertainty_s
    first = np.searchsorted(track.utc_s, clock - MAX_RANGE_M / sound_speed - guard)
    last = np.searchsorted(track.utc_s, clock + duration_s + guard, side="right")
    if last - first < 4:
        return
    receiver_xyz = ecef([receiver.latitude, receiver.longitude, receiver.altitude_m])
    relative = ecef(track.positions[first:last]) - receiver_xyz
    distance = np.linalg.norm(relative, axis=1)
    emitted = track.utc_s[first:last] - clock
    step = np.diff(emitted)
    rate = np.linalg.norm(np.diff(relative, axis=0), axis=1) / step
    speed_limit = sound_speed * 0.95
    splits = np.flatnonzero((step > MAX_GAP_S) | (rate >= speed_limit)) + 1
    for indices in np.split(np.arange(len(emitted)), splits):
        if len(indices) < 4 or np.min(distance[indices]) > MAX_RANGE_M + speed_limit * MAX_GAP_S / 2:
            continue
        times = emitted[indices]
        path = PchipInterpolator(times, relative[indices], axis=0, extrapolate=False)
        if _speed_upper_bound(path) >= speed_limit:
            continue
        yield _ArrivalSegment(times, times + distance[indices] / sound_speed, path, path.derivative(), sound_speed)


def prepare_tracks(tracks, receiver, sound_speed, duration_s):
    return [list(_segments(track, receiver, sound_speed, duration_s)) for track in tracks]


def _score_shape(times, frequencies, segments, bin_hz, offset):
    prediction = np.full(times.shape, np.nan)
    shifted_times = times + offset
    for segment in segments:
        mask, ratios = segment.ratios(shifted_times)
        overlap = ~np.isnan(prediction[mask])
        prediction[mask] = np.where(overlap, np.inf, ratios)
    usable = np.isfinite(prediction)
    coverage = float(usable.mean())
    detail = {"offset_s": offset, "coverage_fraction": coverage, "status": "insufficient_coverage"}
    if usable.sum() < 12 or coverage < MIN_COVERAGE:
        return detail, None
    ratios, observed = prediction[usable], frequencies[usable]
    f0 = float(np.dot(observed, ratios) / np.dot(ratios, ratios))
    predicted = f0 * ratios
    rmse = float(np.sqrt(np.mean((predicted - observed)**2)))
    flat = float(np.std(observed))
    span = float(np.percentile(observed, 90) - np.percentile(observed, 10))
    tolerance = max(1.5 * bin_hz, 0.10 * span)
    detail.update({
        "status": "consistent" if rmse <= tolerance and rmse < 0.6 * flat else "shape_mismatch",
        "rmse_hz": rmse,
        "stationary_rmse_hz": flat,
        "tolerance_hz": tolerance,
        "estimated_emitted_hz": f0,
    })
    return detail, (times[usable], predicted)


def compare(times, frequencies, prepared_tracks, bin_hz, clock_uncertainty_s=0.0):
    offsets = [0.0]
    if clock_uncertainty_s:
        offsets.extend(factor * clock_uncertainty_s for factor in (-0.5, 0.5, -1, 1))
    ranks = {"consistent": 0, "clock_sensitive": 1, "shape_mismatch": 2, "insufficient_coverage": 3}
    comparisons = []
    for index, segments in enumerate(prepared_tracks, start=1):
        if not segments:
            continue
        results = [_score_shape(times, frequencies, segments, bin_hz, offset) for offset in offsets]
        available = [(score, curve) for score, curve in results if curve is not None]
        if not available:
            continue
        display, curve = available[0]
        scores = [score for score, _ in results]
        statuses = {score["status"] for score in scores}
        if len(statuses) == 1:
            status = statuses.pop()
        elif "consistent" in statuses:
            status = "clock_sensitive"
        else:
            status = "insufficient_coverage"
        comparisons.append(({
            "track_reference": f"Track {index}",
            **display,
            "status": status,
            "nominal_status": scores[0]["status"],
            "clock_sensitivity": sorted(scores, key=lambda score: score["offset_s"]),
        }, curve))
    comparisons.sort(key=lambda item: (ranks[item[0]["status"]], item[0]["rmse_hz"]))
    if comparisons:
        best, (curve_times, predicted) = comparisons[0]
        best["times_s"] = curve_times.round(6).tolist()
        best["predicted_hz"] = predicted.round(5).tolist()
    return [summary for summary, _ in comparisons]
