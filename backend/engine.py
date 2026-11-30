from dataclasses import asdict, dataclass
from functools import cache
from importlib.metadata import version
from math import isfinite
from pathlib import Path
import platform

import numpy as np

from . import __version__
from .aircraft.adsb_loader import MAX_POSITION_AGE_S, Receiver, load_flight_input
from .aircraft.flight_matcher import (
    MAX_GAP_S,
    MAX_RANGE_M,
    MIN_COVERAGE,
    compare,
    prepare_tracks,
)
from .core.audio_extractor import decode, tool_versions
from .core.clock import AudioClock
from .core.config import AnalysisConfig
from .core.doppler_analyzer import fit_track
from .core.environmental_events import detect_onsets, load_event_log, verify_events
from .core.event_detector import track_tones
from .core.provenance import scan_provenance
from .core.reference_audio import compare_reference
from .core.repeated_audio import find_repeated_audio
from .core.spectrogram import Spectrum, make_spectrum
from .core.waveform_match import match_signal

LIMITATIONS = [
    "This acoustic proof of concept cannot determine whether media is authentic, synthesized, "
    "or altered. Its thresholds and fit errors are uncalibrated for authenticity decisions.",
    "Tonal ridges can come from vehicles, aircraft, birds, machinery, music, or synthesis. "
    "Broadband sources such as wind can be present without a detectable ridge.",
    "The flyby model assumes constant emitted frequency, straight-line motion, a fixed receiver, "
    "and uniform still air. Partial tracks, variable pitch, and propagation can bias estimates.",
    "Only the selected stream and channel are analyzed. Video checks use stream timing metadata "
    "and do not examine frames, lip motion, or visual source trajectories.",
    "A flight shape agreement depends on the supplied track, clock, receiver position, and "
    "propagation model. Coverage gaps or missing flights can leave the comparison inconclusive.",
    "Timing agreement links a detected broadband onset to a supplied arrival window. Other "
    "sources can produce a coincident onset, and many audible events have weak or gradual attacks.",
    "Background level steps and repeated waveforms can arise from real scenes, playback, or production. "
    "They are review indicators. Broad synthetic-audio detection remains unvalidated.",
    "Reference comparison assumes a trusted version of the same recording with shared audio "
    "and a nearly correct relative offset. It cannot resolve evidence without a reliable alignment.",
    "Digital amplitude in dBFS is relative to the decoded signal. Sound pressure level would "
    "require a calibrated microphone and recording chain.",
]


@dataclass
class Analysis:
    report: dict
    samples: np.ndarray
    spectrum: Spectrum
    config: AnalysisConfig


def analyze(
    path: Path | str,
    *,
    config: AnalysisConfig | None = None,
    stream_index: int | None = None,
    channel: int = 0,
    extract_to: Path | None = None,
    flight_csv: Path | None = None,
    receiver: Receiver | None = None,
    event_csv: Path | None = None,
    event_clock: AudioClock | None = None,
    reference: Path | str | None = None,
    reference_offset_s: float = 0.0,
) -> Analysis:
    """Analyze a recording locally and return a deterministic, JSON-ready evidence report."""
    if (flight_csv is None) != (receiver is None):
        raise ValueError("Supply both the flight-track CSV and known receiver details.")
    if event_clock is not None and event_csv is None:
        raise ValueError("Supply an event-log CSV to use an event clock.")
    if not isfinite(reference_offset_s) or abs(reference_offset_s) > 300:
        raise ValueError("Reference offset must be between -300 and 300 seconds.")
    if reference is None and reference_offset_s:
        raise ValueError("Supply a reference recording to use a reference offset.")
    if (
        extract_to is not None
        and reference is not None
        and Path(extract_to).resolve() == Path(reference).resolve()
    ):
        raise ValueError("Choose an extraction path distinct from the reference.")
    if event_csv is not None:
        receiver_clock = (
            AudioClock(receiver.audio_start_utc, receiver.clock_uncertainty_s)
            if receiver
            else None
        )
        if (
            receiver_clock
            and event_clock
            and (
                receiver_clock.start_epoch_s != event_clock.start_epoch_s
                or receiver_clock.clock_uncertainty_s != event_clock.clock_uncertainty_s
            )
        ):
            raise ValueError(
                "Flight and event comparisons must use the same recording clock."
            )
        event_clock = event_clock or receiver_clock
        if event_clock is None:
            raise ValueError(
                "Supply the first-sample recording clock with the event log."
            )
        events, event_hash = load_event_log(Path(event_csv))
    else:
        events, event_hash = [], None
    config = config or AnalysisConfig()
    flight = load_flight_input(Path(flight_csv)) if flight_csv is not None else None
    samples, media = decode(Path(path), config, stream_index, channel, extract_to)
    duration_s = len(samples) / config.sample_rate
    prepared = (
        prepare_tracks(flight.tracks, receiver, config.speed_of_sound_m_s, duration_s)
        if flight
        else []
    )
    spectrum = make_spectrum(samples, config)

    @cache
    def comparison_wave():
        return match_signal(samples, config.sample_rate)

    tracks, detected_count = track_tones(spectrum, config)
    bin_hz = config.sample_rate / config.n_fft
    candidates = []
    for number, track in enumerate(tracks, start=1):
        times = spectrum.times_s[track.frames]
        frequencies = np.asarray(track.frequencies)
        motion = fit_track(times, frequencies, bin_hz, config.speed_of_sound_m_s)
        matches = []
        if flight and motion["status"] != "tonal_only":
            matches = compare(
                times, frequencies, prepared, bin_hz, receiver.clock_uncertainty_s
            )
        candidates.append(
            {
                "id": f"T{number:02d}",
                "kind": "tonal_trajectory",
                "source_attribution": "unclassified",
                "start_s": float(times[0]),
                "end_s": float(times[-1]),
                "median_frequency_hz": float(np.median(frequencies)),
                "median_level_dbfs": float(np.median(track.levels)),
                "median_peak_prominence_db": float(np.median(track.prominences)),
                "frame_coverage_fraction": len(times)
                / (track.frames[-1] - track.frames[0] + 1),
                "times_s": times.round(6).tolist(),
                "frequency_hz": frequencies.round(5).tolist(),
                "motion": motion,
                "flight_comparisons": matches,
            }
        )
    observations = scan_provenance(spectrum, media)
    observations.extend(find_repeated_audio(spectrum, comparison_wave))
    reference_result = {"status": "not_supplied"}
    if reference is not None:
        reference_samples, reference_metadata = decode(Path(reference), config)
        reference_result, differences = compare_reference(
            comparison_wave(),
            match_signal(reference_samples, config.sample_rate),
            reference_metadata,
            reference_offset_s,
        )
        observations.extend(differences)
    timing = any(item["kind"].startswith("audio_video_") for item in observations)
    matches = [match for item in candidates for match in item["flight_comparisons"]]
    consistent = sum(match["status"] == "consistent" for match in matches)
    clock_sensitive = sum(match["status"] == "clock_sensitive" for match in matches)
    flight_status = "not_supplied"
    if flight:
        flight_status = "insufficient_coverage_or_candidates"
        if consistent:
            flight_status = "consistent_shape_found"
        elif clock_sensitive:
            flight_status = "clock_sensitive_shape"
        elif any(match["status"] == "shape_mismatch" for match in matches):
            flight_status = "no_consistent_shape_found"
    window_s = config.n_fft / config.sample_rate
    hop_s = config.hop_length / config.sample_rate
    onsets = detect_onsets(spectrum, window_s, hop_s)
    assessment = {
        "authenticity": "inconclusive",
        "audio_manipulation": (
            "review_indicators" if observations else "insufficient_evidence"
        ),
        "audio_video_consistency": (
            "review_indicators" if timing else "insufficient_evidence"
        ),
        "confidence": "uncalibrated",
    }
    if not media["video_streams"]:
        assessment["audio_video_consistency"] = "not_applicable"
    report = {
        "schema_version": "1.2",
        "engine_version": __version__,
        "software": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "librosa")},
            **tool_versions(),
        },
        "settings": asdict(config),
        "media": media,
        "signal": {
            "duration_s": duration_s,
            "samples": len(samples),
            "peak_amplitude_fs": float(np.max(np.abs(samples))),
            "rms_amplitude_fs": float(
                np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
            ),
            "spectrogram": {
                "window": "periodic_hann",
                "window_s": window_s,
                "hop_s": hop_s,
                "bin_hz": bin_hz,
                "scale": "coherent_gain_corrected_sinusoidal_peak_dbfs",
                "time_origin": "first_decoded_audio_sample",
            },
        },
        "assessment": assessment,
        "candidate_counts": {
            "detected": detected_count,
            "reported": len(candidates),
            "doppler_like": sum(
                item["motion"]["status"] == "doppler_like" for item in candidates
            ),
        },
        "candidates": candidates,
        "flight_verification": {
            "status": flight_status,
            "flight_csv_sha256": flight.sha256 if flight else None,
            "input_format": flight.input_format if flight else None,
            "input_quality": flight.counts if flight else None,
            "clock_uncertainty_s": receiver.clock_uncertainty_s if receiver else None,
            "usable_flight_count": sum(bool(segments) for segments in prepared),
            "comparisons": len(matches),
            "consistent_shapes": consistent,
            "clock_sensitive_shapes": clock_sensitive,
            "distinct_consistent_tracks": len(
                {
                    match["track_reference"]
                    for match in matches
                    if match["status"] == "consistent"
                }
            ),
            "model": "wgs84_ecef_pchip_trajectory_retarded",
            "opensky_maximum_position_age_s": MAX_POSITION_AGE_S,
            "maximum_input_gap_s": MAX_GAP_S,
            "maximum_range_m": MAX_RANGE_M,
            "minimum_candidate_coverage_fraction": MIN_COVERAGE,
        },
        "event_verification": verify_events(onsets, events, event_hash, event_clock),
        "reference_comparison": reference_result,
        "observations": observations,
        "limitations": LIMITATIONS,
    }
    return Analysis(report, samples, spectrum, config)
