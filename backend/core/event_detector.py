from dataclasses import dataclass, field
from math import log

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .config import AnalysisConfig
from .spectrogram import Spectrum


@dataclass
class TonalTrack:
    frames: list[int] = field(default_factory=list)
    frequencies: list[float] = field(default_factory=list)
    levels: list[float] = field(default_factory=list)
    prominences: list[float] = field(default_factory=list)

    def append(self, frame, peak):
        frequency, level, prominence = peak
        self.frames.append(frame)
        self.frequencies.append(float(frequency))
        self.levels.append(float(level))
        self.prominences.append(float(prominence))


def _frame_peaks(levels, lower, upper, bin_hz, config):
    peaks, properties = find_peaks(
        levels, height=config.min_peak_dbfs, prominence=config.min_prominence_db,
        distance=3, wlen=25,
    )
    in_band = (peaks >= lower) & (peaks < upper)
    peaks, prominence = peaks[in_band], properties["prominences"][in_band]
    # Reject periodic-Hann sidelobes around much stronger nearby peaks.
    stronger_neighbor = (
        (np.abs(peaks[:, None] - peaks) <= 12)
        & (levels[peaks][None, :] - levels[peaks][:, None] >= 32)
    ).any(axis=1)
    valid = np.flatnonzero(~stronger_neighbor)
    rank = valid[np.argsort(-levels[peaks[valid]], kind="stable")[:config.max_peaks_per_frame]]
    peaks, prominence = peaks[rank], prominence[rank]
    left, center, right = levels[peaks - 1], levels[peaks], levels[peaks + 1]
    offsets = np.clip(0.5 * (left - right) / (left - 2 * center + right), -0.5, 0.5)
    return list(zip((peaks + offsets) * bin_hz, center, prominence))


def _qualifying(track, config):
    span = track.frames[-1] - track.frames[0] + 1
    return ((span - 1) * config.hop_length / config.sample_rate >= config.min_track_seconds
            and len(track.frames) / span >= 0.7)


def track_tones(spectrum: Spectrum, config: AnalysisConfig) -> tuple[list[TonalTrack], int]:
    freqs = spectrum.frequencies_hz
    lower, upper = np.searchsorted(freqs, [config.min_hz, config.max_hz], side="left")
    bin_hz = freqs[1]
    step_hz = config.max_drift_hz_per_s * config.hop_length / config.sample_rate
    band_start, band_stop = max(0, lower - 12), min(len(freqs), upper + 12)
    active, finished = [], []
    for frame, levels in enumerate(spectrum.dbfs[band_start:band_stop].T):
        peaks = _frame_peaks(levels, lower - band_start, upper - band_start, bin_hz, config)
        peaks = [(f + band_start * bin_hz, level, prominence) for f, level, prominence in peaks]
        remaining = []
        for track in active:
            if frame - track.frames[-1] <= config.max_gap_frames + 1:
                remaining.append(track)
            elif _qualifying(track, config):
                finished.append(track)
        active = remaining
        used = set()
        if active and peaks:
            costs = np.full((len(active), len(peaks)), 1e6)
            peak_frequencies = np.array([peak[0] for peak in peaks])
            for row, track in enumerate(active):
                gap = frame - track.frames[-1]
                last = track.frequencies[-1]
                slope = 0.0
                if len(track.frames) > 1:
                    anchor = max(0, len(track.frames) - 5)
                    slope = ((last - track.frequencies[anchor])
                             / (track.frames[-1] - track.frames[anchor]))
                delta = np.abs(peak_frequencies - (last + gap * slope))
                gate = bin_hz + step_hz * gap
                valid = np.abs(peak_frequencies - last) <= gate
                costs[row, valid] = delta[valid] / gate + 0.05 * (gap - 1)
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                if costs[row, column] < 1e6:
                    active[row].append(frame, peaks[column])
                    used.add(column)
        for index, peak in enumerate(peaks):
            if index not in used:
                track = TonalTrack()
                track.append(frame, peak)
                active.append(track)
    finished.extend(track for track in active if _qualifying(track, config))
    # Favor sustained, prominent ridges while returning the selected set in time order.
    finished.sort(key=lambda t: -(log(len(t.frames)) * np.median(t.prominences) + np.median(t.levels)))
    selected = sorted(finished[:config.max_tracks], key=lambda t: (t.frames[0], t.frequencies[0]))
    return selected, len(finished)
