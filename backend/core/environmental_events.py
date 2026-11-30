import csv
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .audio_extractor import sha256_file
from .clock import AudioClock
from .spectrogram import Spectrum

MAX_EVENT_BYTES = 256 * 1024
MAX_WINDOW_S = 3.0
BANDS_HZ = (70, 125, 250, 500, 1000, 2000, 4000, 6500, 7800)
EVENT_TYPES = {"train_horn", "vehicle_horn", "bell", "industrial_signal", "impact", "other"}
FIELDS = ("event_id", "event_type", "arrival_utc_s", "uncertainty_s")


@dataclass(frozen=True)
class LoggedEvent:
    kind: str
    arrival_epoch_s: float
    uncertainty_s: float


@dataclass
class Onsets:
    times_s: np.ndarray
    strengths_db: np.ndarray
    coverage_s: tuple[float, float] | None
    window_uncertainty_s: float
    threshold_db: float


def load_event_log(path: Path) -> tuple[list[LoggedEvent], str]:
    if path.stat().st_size > MAX_EVENT_BYTES:
        raise ValueError("The event-log CSV exceeds 256 KiB.")
    identifiers, events = set(), []
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            fields = rows.fieldnames or []
            if not set(FIELDS).issubset(fields) or len(set(fields)) != len(fields):
                raise ValueError("Event-log CSV needs unique columns " + ", ".join(FIELDS) + ".")
            for number, row in enumerate(rows, start=2):
                if number > 1001:
                    raise ValueError("Event-log CSV is limited to 1,000 rows.")
                identifier = (row["event_id"] or "").strip()
                event_type = (row["event_type"] or "").strip()
                try:
                    instant, uncertainty = float(row["arrival_utc_s"]), float(row["uncertainty_s"])
                    if not (identifier and identifier not in identifiers and event_type in EVENT_TYPES
                            and isfinite(instant) and abs(instant) < 1e11
                            and 0 <= uncertainty <= 30):
                        raise ValueError
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid event identifier, type, arrival time or uncertainty in row {number}.") from exc
                identifiers.add(identifier)
                events.append(LoggedEvent(event_type, instant, uncertainty))
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Event-log data must be a UTF-8 CSV.") from exc
    if not events:
        raise ValueError("Supply at least one event in the event log.")
    return events, sha256_file(path)


def detect_onsets(spectrum: Spectrum, window_s: float, hop_s: float) -> Onsets:
    """Find broadband positive spectral flux before comparing any reference times."""
    lag = max(1, round(0.064 / hop_s))
    resolution = window_s / 2 + lag * hop_s / 2
    bands = []
    for low, high in zip(BANDS_HZ, BANDS_HZ[1:]):
        mask = (spectrum.frequencies_hz >= low) & (spectrum.frequencies_hz < high)
        if mask.sum() >= 3:
            bands.append(np.percentile(spectrum.dbfs[mask], 65, axis=0))
    if len(bands) < 4 or len(spectrum.times_s) < lag + 3:
        return Onsets(np.array([]), np.array([]), None, resolution, 3.5)

    levels = np.maximum(bands, -85.0)
    changes = np.maximum(0, levels[:, lag:] - levels[:, :-lag])
    flux = np.median(changes, axis=0)
    flux[np.max(levels[:, lag:], axis=0) < -75] = 0
    center = np.median(flux)
    threshold = float(max(3.5, center + 6 * np.median(np.abs(flux - center))))
    peaks, _ = find_peaks(flux, height=threshold, prominence=2.0, distance=max(1, .24 / hop_s))
    times = spectrum.times_s[lag:] - lag * hop_s / 2
    # Endpoint scores have no flanking frames and cannot be returned as peaks.
    return Onsets(
        times[peaks], flux[peaks], (float(times[1]), float(times[-2])), resolution, threshold,
    )


def verify_events(onsets: Onsets, events: list[LoggedEvent], source_hash: str | None,
                  clock: AudioClock | None) -> dict:
    comparisons = []
    matches = Counter()
    start_epoch = clock.start_epoch_s if clock else None
    for index, event in enumerate(events, start=1):
        expected = event.arrival_epoch_s - start_epoch
        radius = event.uncertainty_s + clock.clock_uncertainty_s + onsets.window_uncertainty_s
        start, end = expected - radius, expected + radius
        entry = {
            "event_reference": f"Event {index}",
            "event_type": event.kind,
            "status": "insufficient_coverage",
            "candidate_onset_ids": [],
            "logged_uncertainty_s": event.uncertainty_s,
        }
        if onsets.coverage_s and onsets.coverage_s[0] <= start <= end <= onsets.coverage_s[1]:
            entry["expected_arrival_s"] = round(expected, 6)
            entry["search_window_s"] = [round(start, 6), round(end, 6)]
            if 2 * radius > MAX_WINDOW_S:
                entry["status"] = "window_too_wide"
            else:
                nearby = np.flatnonzero((onsets.times_s >= start) & (onsets.times_s <= end))
                identifiers = [f"A{candidate + 1:02d}" for candidate in nearby]
                entry["candidate_onset_ids"] = identifiers
                entry["status"] = "no_onset_observed"
                matches.update(identifiers)
        comparisons.append(entry)

    for entry in comparisons:
        identifiers = entry["candidate_onset_ids"]
        if len(identifiers) == 1 and matches[identifiers[0]] == 1:
            entry["status"] = "timing_consistent"
            candidate = int(identifiers[0][1:]) - 1
            entry["onset_minus_expected_s"] = round(
                float(onsets.times_s[candidate]) - entry["expected_arrival_s"], 6,
            )
        elif identifiers:
            entry["status"] = "ambiguous_overlap"
    counts = Counter(entry["status"] for entry in comparisons)
    status = "not_supplied"
    if source_hash:
        status = "insufficient_coverage_or_precision"
        if counts["timing_consistent"]:
            status = "timing_agreement_found"
        elif counts["ambiguous_overlap"]:
            status = "ambiguous_overlap"
        elif counts["no_onset_observed"]:
            status = "no_matching_onset"
    return {
        "status": status,
        "event_log_sha256": source_hash,
        "clock_uncertainty_s": clock.clock_uncertainty_s if clock else None,
        "maximum_search_window_s": MAX_WINDOW_S,
        "onset_detector": {
            "method": "broadband_positive_spectral_flux_v1",
            "threshold_db": onsets.threshold_db,
            "time_uncertainty_s": onsets.window_uncertainty_s,
            "coverage_s": onsets.coverage_s,
        },
        "onsets": [{
            "id": f"A{index:02d}", "time_s": round(float(time), 6),
            "strength_db": round(float(strength), 4),
        } for index, (time, strength) in enumerate(zip(onsets.times_s, onsets.strengths_db), start=1)],
        "outcome_counts": dict(counts),
        "comparisons": comparisons,
    }
