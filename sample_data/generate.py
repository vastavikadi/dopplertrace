"""Create deterministic synthetic controls and flight-track data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read, write
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16_000
DURATION = 16
START_EPOCH = 1_735_689_600
TRUE_FREQUENCY = 560
TRUE_SPEED = 86
TRUE_RANGE = 440
SOUND_SPEED = 343
LOGGED_ARRIVALS = ((3.2, "bell"), (11.6, "industrial_signal"))
UNLOGGED_ARRIVAL = 6.4
REPEAT_SOURCE_S = 2.21
REPLACEMENT_START_S = 9.37
REPLACEMENT_DURATION_S = 3.5


def _wav(path, signal):
    write(path, SAMPLE_RATE, np.rint(np.clip(signal, -1, 1) * 32767).astype(np.int16))


def demo_inputs(output: Path):
    """Generate phase in emission time and independently encode trajectory points as CSV."""
    output.mkdir(parents=True, exist_ok=True)
    time = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE
    emission = np.arange(-8 * SAMPLE_RATE, 24 * SAMPLE_RATE) / SAMPLE_RATE
    center = 8 - TRUE_RANGE / SOUND_SPEED
    distance = np.hypot((emission - center) * TRUE_SPEED, TRUE_RANGE)
    arrival = emission + distance / SOUND_SPEED
    phase_time = np.interp(time, arrival, emission)
    rng = np.random.default_rng(9724)
    tone = 0.23 * np.sin(2 * np.pi * TRUE_FREQUENCY * phase_time)
    harmonic = 0.06 * np.sin(4 * np.pi * TRUE_FREQUENCY * phase_time + .18)
    bed = 0.012 * rng.normal(size=len(time))
    recording = output / "synthetic_flyby.wav"
    _wav(recording, tone + harmonic + bed)

    flight_csv = output / "synthetic_flights.csv"
    with flight_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["flight_id", "timestamp_utc_s", "latitude", "longitude", "altitude_m"])
        for relative_s in np.arange(-5, 19.5, .5):
            longitude = np.degrees((relative_s - center) * TRUE_SPEED / (6_378_137 + TRUE_RANGE))
            writer.writerow(["SIMULATED", START_EPOCH + relative_s, 0, f"{longitude:.10f}", TRUE_RANGE])
    receiver = {
        "latitude": 0, "longitude": 0, "altitude_m": 0,
        "audio_start_utc": "2025-01-01T00:00:00Z",
    }
    return recording, flight_csv, receiver


def verification_demo_inputs(output: Path):
    """Provide a simulated OpenSky export and a separate timing reference."""
    recording, normalized, receiver = demo_inputs(output)
    track_csv = output / "synthetic_opensky.csv"
    with normalized.open(newline="", encoding="utf-8") as source, track_csv.open(
        "w", newline="", encoding="utf-8",
    ) as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["time", "icao24", "lat", "lon", "geoaltitude", "lastposupdate", "onground"])
        for index, row in enumerate(csv.DictReader(source)):
            if index % 4 == 0:
                timestamp = float(row["timestamp_utc_s"])
                writer.writerow([int(timestamp), "a1b2c3", row["latitude"], row["longitude"],
                                 row["altitude_m"], timestamp, "false"])

    _, original = read(recording)
    time = np.arange(len(original)) / SAMPLE_RATE
    rng = np.random.default_rng(1153)
    arrivals = sorted([instant for instant, _ in LOGGED_ARRIVALS] + [UNLOGGED_ARRIVAL])
    transients = np.zeros_like(time)
    for arrival in arrivals:
        frame = round(arrival * SAMPLE_RATE)
        duration = round(0.16 * SAMPLE_RATE)
        pulse = rng.uniform(-1, 1, size=duration) * np.exp(-np.arange(duration) / (0.05 * SAMPLE_RATE))
        transients[frame:frame + duration] += 0.46 * pulse
    event_only = output / "synthetic_events.wav"
    _wav(event_only, transients + 0.01 * rng.normal(size=len(time)))
    combined = output / "synthetic_verification.wav"
    _wav(combined, transients + original / 32768)

    events = output / "synthetic_event_log.csv"
    with events.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["event_id", "event_type", "arrival_utc_s", "uncertainty_s"])
        for index, (arrival, event_type) in enumerate(LOGGED_ARRIVALS, start=1):
            writer.writerow([f"generated-event-{index}", event_type, START_EPOCH + arrival, .06])
    return combined, track_csv, receiver, events


def manipulation_demo_inputs(output: Path):
    """Create a continuous reference and an alternate version with a copied interval."""
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5429)
    times = np.arange(18 * SAMPLE_RATE) / SAMPLE_RATE
    clean = np.zeros_like(times)
    for low, high in ((160, 410), (570, 980), (1080, 1720), (2200, 3600)):
        noise = sosfilt(butter(5, [low, high], btype="bandpass", fs=SAMPLE_RATE, output="sos"),
                        rng.normal(size=len(times)))
        keys = np.arange(0, 18.5, .25)
        clean += noise * np.interp(times, keys, rng.uniform(.12, 1.0, len(keys))) * .12
    reference = output / "synthetic_reference.wav"
    _wav(reference, clean)
    source, start, length = (round(value * SAMPLE_RATE) for value in (
        REPEAT_SOURCE_S, REPLACEMENT_START_S, REPLACEMENT_DURATION_S,
    ))
    copy = clean.copy()
    copy[start:start + length] = .83 * clean[source:source + length]
    edited = output / "synthetic_replacement.wav"
    _wav(edited, copy)
    return edited, reference


def generate(output: Path):
    _, _, receiver, _ = verification_demo_inputs(output)
    manipulation_demo_inputs(output)
    (output / "synthetic_receiver.json").write_text(json.dumps(receiver, indent=2) + "\n", encoding="utf-8")
    (output / "synthetic_clock.json").write_text(
        json.dumps({"audio_start_utc": receiver["audio_start_utc"]}, indent=2) + "\n", encoding="utf-8",
    )
    time = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE
    rng = np.random.default_rng(9725)
    noise = rng.normal(size=len(time))
    _wav(output / "stationary_tone.wav", 0.25 * np.sin(2 * np.pi * 625 * time) + .012 * noise)
    _wav(output / "linear_chirp.wav", .22 * np.sin(2 * np.pi * (730 * time - 8 * time**2)) + .012 * noise)
    _wav(output / "silence.wav", np.zeros_like(time))
    before = sosfilt(butter(6, [120, 270], btype="bandpass", fs=SAMPLE_RATE, output="sos"), noise)
    after = sosfilt(butter(6, [1250, 2200], btype="bandpass", fs=SAMPLE_RATE, output="sos"), noise)
    _wav(output / "background_splice.wav", 0.35 * np.where(time < 8, before, after))
    _wav(output / "background_level_step.wav", noise * np.where(time < 8, .016, .09))
    truth = {
        "synthetic_flyby.wav": {
            "emitted_hz": TRUE_FREQUENCY, "source_speed_m_s": TRUE_SPEED,
            "closest_range_m": TRUE_RANGE, "closest_approach_arrival_s": 8,
        },
        "stationary_tone.wav": {"emitted_hz": 625, "source_speed_m_s": 0},
        "linear_chirp.wav": {"start_hz": 730, "slope_hz_per_s": -16, "physical_motion": False},
        "silence.wav": {"tones": 0},
        "background_splice.wav": {"splice_s": 8},
        "background_level_step.wav": {"level_step_s": 8},
        "synthetic_replacement.wav": {
            "copied_from_s": REPEAT_SOURCE_S, "replacement_start_s": REPLACEMENT_START_S,
            "replacement_duration_s": REPLACEMENT_DURATION_S,
        },
        "synthetic_events.wav": {"logged_arrivals_s": dict(LOGGED_ARRIVALS), "unlogged_arrival_s": UNLOGGED_ARRIVAL},
    }
    (output / "ground_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("sample_data/generated"))
    generate(parser.parse_args().out)
