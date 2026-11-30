"""Check real flyover geometry against the DLR RECORD 139 microphone signals."""

import argparse
import csv
from datetime import UTC, datetime
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.io import wavfile

from backend.aircraft.adsb_loader import Receiver
from backend.core.audio_extractor import sha256_file
from backend.core.config import AnalysisConfig
from backend.engine import analyze
from backend.reports import json_report, write_artifacts

from .download import DLR_DOI, DLR_MD5

COMPUTATIONAL_EPOCH = 1_704_067_200
CLOCK_CONTROL_OFFSET_S = .75
WGS84_A = 6_378_137.0
WGS84_E2 = 0.00669437999014


def local_geodetic(points):
    """Embed the public Cartesian geometry at a fictitious WGS84 origin."""
    east, north, up = np.asarray(points).T
    x, y, z = WGS84_A + up, east, north
    horizontal = np.hypot(x, y)
    latitude = np.arctan2(z, horizontal * (1 - WGS84_E2))
    for _ in range(6):
        radius = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(latitude)**2)
        latitude = np.arctan2(z + WGS84_E2 * radius * np.sin(latitude), horizontal)
    height = horizontal / np.cos(latitude) - radius
    return np.stack([np.degrees(latitude), np.degrees(np.arctan2(y, x)), height], axis=-1)


def _receiver(location, relative_epoch):
    timestamp = datetime.fromtimestamp(COMPUTATIONAL_EPOCH + relative_epoch, UTC).isoformat(timespec="microseconds")
    latitude, longitude, altitude = (float(value) for value in local_geodetic(location))
    return Receiver(latitude, longitude, altitude, timestamp)


def _flight_csv(path, times, trajectory):
    # Include the exact published endpoints. Interpolate positions and velocities
    # between the three independent anchors without extending the support.
    positions = local_geodetic(trajectory(times))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["flight_id", "timestamp_utc_s", "latitude", "longitude", "altitude_m"])
        for time, position in zip(times, positions):
            writer.writerow(["DLR-RECORD-139", f"{COMPUTATIONAL_EPOCH + time:.7f}",
                             *(f"{coordinate:.11f}" for coordinate in position)])


def _summarize(report, index, condition):
    candidates = report["candidates"]
    comparisons = [(candidate, match) for candidate in candidates for match in candidate["flight_comparisons"]]
    fits = [(candidate, match) for candidate, match in comparisons if match["status"] == "consistent"]
    selected = min(fits or comparisons, key=lambda item: item[1]["rmse_hz"], default=None)
    best = None
    if selected:
        candidate, match = selected
        model = candidate["motion"]["flyby"]
        best = {
            "status": match["status"], "coverage_fraction": match["coverage_fraction"],
            "rmse_hz": match["rmse_hz"], "stationary_rmse_hz": match["stationary_rmse_hz"],
            "reported_motion": candidate["motion"]["status"], "candidate_id": candidate["id"],
            "median_hz": candidate["median_frequency_hz"],
            "candidate_time_s": [candidate["start_s"], candidate["end_s"]],
            "flyby_fit_speed_m_s": model["source_speed_m_s"] if model else None,
        }
    return {
        "microphone_index_zero_based": index, "condition": condition, "duration_s": report["signal"]["duration_s"],
        "audio_sha256": report["media"]["sha256"], "candidate_counts": report["candidate_counts"],
        "flight_verification": report["flight_verification"], "best_usable_comparison": best,
    }


def run(data_dir, destination):
    import h5py

    source = data_dir / "dlr" / "REC139.h5"
    with source.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != DLR_MD5:
            raise ValueError("The DLR recording differs from the publisher's checksum.")
    folder = data_dir / "dlr" / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as dataset:
        microphones = dataset["MetaData/ArrayAttributes/microphonePositionsM"][:]
        channels = [int(index) for index in np.argsort(np.linalg.norm(microphones, axis=1))[:3]]
        capture = dataset["MicrophoneData/microphoneDataPa"]
        rate = int(capture.attrs["sampleRateHz"])
        speed_of_sound = float(dataset["MeasurementData/speedOfSoundMPerS"][0])
        groups = [dataset[f"Trajectories/Trajectory{angle:03}"] for angle in (60, 90, 120)]
        times = np.array([group["ReferenceSample"][()] / rate for group in groups])
        positions = np.array([group["ReferencePosition"][:] for group in groups])
        velocities = np.array([group["ReferenceVelocity"][:] for group in groups])
        signals = {index: capture[index, :] for index in channels}
    if not (np.all(np.diff(times) > 0) and np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))):
        raise ValueError("The published trajectory anchors are invalid.")
    derived = CubicHermiteSpline(times, positions, velocities, extrapolate=False)
    model_times = np.unique(np.r_[np.linspace(times[0], times[-1], 26), times])
    csv_path = folder / "rec139-model.csv"
    _flight_csv(csv_path, model_times, derived)

    # Restrict the supported-window experiment to arrival times bracketed by all
    # three selected microphones, using geometry only and no acoustic fit scores.
    range_at_ends = np.linalg.norm(positions[[0, -1], None, :] - microphones[channels][None, :, :], axis=2)
    arrival = times[[0, -1], None] + range_at_ends / speed_of_sound
    first = int(np.ceil((float(np.max(arrival[0])) + .01) * rate))
    last = int(np.floor((float(np.min(arrival[1])) - .01) * rate))
    if not 0 <= first < last <= len(signals[channels[0]]):
        raise ValueError("The published audio does not cover the derived arrival interval.")
    pa_per_fs = 1.05 * max(float(np.max(np.abs(signal))) for signal in signals.values())
    config = AnalysisConfig(speed_of_sound_m_s=speed_of_sound)
    condition_cases = []
    for index in channels:
        full = folder / f"mic-{index}-full.wav"
        cropped = folder / f"mic-{index}-supported.wav"
        wavfile.write(full, rate, np.asarray(signals[index] / pa_per_fs, dtype=np.float32))
        wavfile.write(cropped, rate, np.asarray(signals[index][first:last] / pa_per_fs, dtype=np.float32))
        for case, audio, relative_start in (
            ("full_nominal", full, 0.0),
            ("supported_window_nominal", cropped, first / rate),
            ("supported_window_shifted_clock", cropped, first / rate + CLOCK_CONTROL_OFFSET_S),
        ):
            analysis = analyze(audio, config=config, flight_csv=csv_path,
                               receiver=_receiver(microphones[index], relative_start))
            condition_cases.append(_summarize(analysis.report, index, case))
            if case == "supported_window_nominal" and index == channels[0]:
                artifacts = destination / "dlr-central-mic"
                artifacts.mkdir(exist_ok=True)
                write_artifacts(analysis, artifacts)

    chord = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    measured_speed = np.linalg.norm(velocities, axis=1)
    implied_emission = chord / ((measured_speed[:-1] + measured_speed[1:]) / 2)
    sample_deltas = np.diff(times)
    arrival_deltas = implied_emission + np.diff(np.linalg.norm(positions, axis=1)) / speed_of_sound
    report = {
        "source_doi": DLR_DOI, "source_sha256": sha256_file(source), "source_publisher_md5": DLR_MD5,
        "independent_flyovers": 1, "microphone_indices_zero_based": channels,
        "source_sample_rate_hz": rate, "sound_speed_m_s": speed_of_sound,
        "source_speed_at_anchors_m_s": measured_speed.tolist(),
        "reported_waypoint_count": len(times), "interpolated_input_position_count": len(model_times),
        "waypoint_sample_times_s": times.tolist(), "arrival_crop_original_clock_s": [first / rate, last / rate],
        "timing_diagnostics": {
            "reference_sample_deltas_s": sample_deltas.tolist(),
            "implied_emission_deltas_from_geometry_s": implied_emission.tolist(),
            "implied_arrival_deltas_from_geometry_s": arrival_deltas.tolist(),
            "interpretation": "Publishers' reference samples were treated as source-time coordinates. "
                              "Sample deltas are closer to geometry-based emission deltas before acoustic scoring.",
        },
        "wrong_clock_shift_s": CLOCK_CONTROL_OFFSET_S,
        "waveform_normalization_pa_per_full_scale": pa_per_fs,
        "engine_version": analysis.report["engine_version"], "software": analysis.report["software"],
        "settings": analysis.report["settings"], "cases": condition_cases,
    }
    (destination / "dlr-metrics.json").write_text(json_report(report), encoding="utf-8", newline="\n")
    print(f"Saved DLR results for {len(channels)} microphones from one independent flyover", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--out", type=Path, default=Path("results/milestone-5"))
    args = parser.parse_args()
    run(args.data_dir, args.out)


if __name__ == "__main__":
    main()
