import csv
from dataclasses import replace
import shutil

import numpy as np
import pytest

from backend.aircraft.adsb_loader import Receiver, load_flight_input
from backend.core.clock import AudioClock
from backend.core.environmental_events import LoggedEvent, Onsets, load_event_log, verify_events
from backend.engine import analyze
from backend.reports import json_report
from sample_data.generate import START_EPOCH, verification_demo_inputs

FFMPEG = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg and ffprobe required",
)


@pytest.fixture
def control(tmp_path):
    return verification_demo_inputs(tmp_path)


def test_opensky_uses_position_time_and_records_rejections(tmp_path):
    path = tmp_path / "states.csv"
    rows = [
        [100 + step, "a1b2c3", 0, step / 1000, 500, 99.75 + step, "false"]
        for step in range(0, 10, 2)
    ]
    rows.extend([
        [109, "A1B2C3", 0, .008, 500, 107.75, "false"],  # retained state repeats the same fix
        [122, "a1b2c3", 0, .001, 500, 103, "false"],
        [111, "a1b2c3", 0, .001, 500, 121, "false"],
        [103, "a1b2c3", 0, .001, 500, 103, "true"],
        [106, "a1b2c3", 0, .001, "", 106, "false"],
        [101, "a1b2c3", 0, .001, 500, 99.75, "false"],  # conflicting position at one time
    ])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "icao24", "lat", "lon", "geoaltitude", "lastposupdate", "onground"])
        writer.writerows(rows)
    result = load_flight_input(path)
    assert result.input_format == "opensky_state_vectors_data4"
    assert result.counts == {
        "input_rows": 11, "duplicates": 1, "stale_or_future_rows": 2, "ground_rows": 1,
        "invalid_rows": 1, "conflicting_timestamps": 1, "short_track_samples": 0,
        "usable_position_samples": 4,
    }
    assert result.tracks[0].utc_s.tolist() == [101.75, 103.75, 105.75, 107.75]


@FFMPEG
def test_sparse_opensky_match_and_clock_sensitivity(control):
    recording, tracks, details, events = control
    receiver = Receiver(**details)
    fixed = analyze(recording, flight_csv=tracks, receiver=receiver, event_csv=events).report
    matched = fixed["flight_verification"]
    assert matched["status"] == "consistent_shape_found"
    assert matched["distinct_consistent_tracks"] == 1 and matched["consistent_shapes"] >= 2
    assert matched["input_quality"]["usable_position_samples"] == 13
    best = fixed["candidates"][0]["flight_comparisons"][0]
    assert best["rmse_hz"] < .15
    assert best["coverage_fraction"] >= .9
    assert fixed["event_verification"]["outcome_counts"] == {"timing_consistent": 2}
    assert len(fixed["event_verification"]["onsets"]) == 3
    for private_value in ("a1b2c3", "generated-event-1", "2025-01-01", "latitude", "longitude"):
        assert private_value not in json_report(fixed)

    unsteady = replace(receiver, audio_start_utc="2025-01-01T00:00:04Z", clock_uncertainty_s=4)
    shifted = analyze(recording, flight_csv=tracks, receiver=unsteady).report
    assert shifted["flight_verification"]["status"] == "clock_sensitive_shape"
    details = shifted["candidates"][0]["flight_comparisons"][0]
    assert details["nominal_status"] == "shape_mismatch"
    assert [point["offset_s"] for point in details["clock_sensitivity"]] == [-4, -2, 0, 2, 4]
    assert details["clock_sensitivity"][0]["status"] == "consistent"


@FFMPEG
def test_gap_and_stale_export_do_not_create_a_mismatch(control, tmp_path):
    recording, tracks, details, _ = control
    source = tracks.read_text().splitlines()
    gap = tmp_path / "gap.csv"
    gap.write_text("\n".join(source[:5] + source[-1:]) + "\n")
    receiver = Receiver(**details)
    result = analyze(recording, flight_csv=gap, receiver=receiver).report["flight_verification"]
    assert result["status"] == "insufficient_coverage_or_candidates"
    stale = tmp_path / "stale.csv"
    with stale.open("w", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(source[0].split(","))
        for row in source[1:]:
            parts = row.split(",")
            parts[0] = str(int(parts[0]) + 30)
            writer.writerow(parts)
    result = analyze(recording, flight_csv=stale, receiver=receiver).report["flight_verification"]
    assert result["status"] == "insufficient_coverage_or_candidates"
    assert result["input_quality"]["stale_or_future_rows"] == 13


def test_event_window_overlap_missing_onset_and_coverage():
    clock = AudioClock("2025-01-01T00:00:00Z")
    onsets = Onsets(np.array([2.01, 4.05, 4.55, 9.0]), np.full(4, 6.0), (.3, 11.7), .16, 3.5)
    logged = [
        LoggedEvent("bell", START_EPOCH + 2, .2),
        LoggedEvent("impact", START_EPOCH + 2.1, .15),
        LoggedEvent("impact", START_EPOCH + 4.3, .2),
        LoggedEvent("train_horn", START_EPOCH + 6.7, .1),
        LoggedEvent("impact", START_EPOCH + .4, .1),
        LoggedEvent("bell", START_EPOCH + 8, 2),
    ]
    result = verify_events(onsets, logged, "test-hash", clock)
    assert [entry["status"] for entry in result["comparisons"]] == [
        "ambiguous_overlap", "ambiguous_overlap", "ambiguous_overlap",
        "no_onset_observed", "insufficient_coverage", "window_too_wide",
    ]
    assert result["status"] == "ambiguous_overlap"
    assert result["comparisons"][2]["candidate_onset_ids"] == ["A02", "A03"]
    assert "expected_arrival_s" not in result["comparisons"][4]


@FFMPEG
def test_event_only_analysis_and_clock_validation(control):
    combined, tracks, details, events = control
    event_only = combined.with_name("synthetic_events.wav")
    clock = AudioClock(details["audio_start_utc"])
    report = analyze(event_only, event_csv=events, event_clock=clock).report
    assert report["flight_verification"]["status"] == "not_supplied"
    assert report["event_verification"]["status"] == "timing_agreement_found"
    assert report["assessment"]["authenticity"] == "inconclusive"
    with pytest.raises(ValueError, match="recording clock with the event log"):
        analyze(event_only, event_csv=events)
    with pytest.raises(ValueError, match="same recording clock"):
        analyze(combined, flight_csv=tracks, receiver=Receiver(**details), event_csv=events,
                event_clock=replace(clock, clock_uncertainty_s=1))


def test_event_csv_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("event_id,event_type,arrival_utc_s,uncertainty_s\n"
                    "repeat,bell,1000,0.1\nrepeat,bell,1001,0.1\n")
    with pytest.raises(ValueError, match="row 3"):
        load_event_log(path)
