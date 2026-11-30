"""Benchmark audio paired with measured speech airflow under controlled timing changes."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from math import gcd
from pathlib import Path
from statistics import median
from struct import unpack_from
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from .airflow_inputs import DISTANCES, ORAL_ARCHIVE, ORAL_SHA1, ORAL_URL, entries, fetch_optical
from .download import fetch


RATE = 250
AUDIO_RATE = 16_000
SHIFTS_MS = (40, 80, 160, 320)
GUARD = 125


@dataclass
class Recording:
    identifier: str
    speaker: str
    speech: np.ndarray
    airflow: np.ndarray


def waveform_features(payload):
    rate, values = wavfile.read(BytesIO(payload))
    if values.ndim != 1:
        raise ValueError("Expected a mono publisher audio track.")
    divisor = gcd(rate, AUDIO_RATE)
    samples = signal.resample_poly(values.astype(float), AUDIO_RATE // divisor, rate // divisor)
    band = signal.sosfilt(signal.butter(3, (1000, 6000), fs=AUDIO_RATE, btype="bandpass", output="sos"), samples)
    width = AUDIO_RATE // RATE
    usable = len(samples) // width * width
    full_rms = np.sqrt(np.mean(samples[:usable].reshape(-1, width)**2, axis=1))
    band_rms = np.sqrt(np.mean(band[:usable].reshape(-1, width)**2, axis=1))
    onset = np.maximum(np.gradient(gaussian_filter1d(band_rms, 2)), 0)
    return np.column_stack((gaussian_filter1d(full_rms, 2), gaussian_filter1d(onset, 2))), len(values), rate


def oral_values(payload):
    # Phonedit WSIG uses unpadded RIFF chunks and an unsigned 12-bit signal in 16-bit words.
    if payload[:4] != b"RIFF" or payload[8:12] != b"WSIG":
        raise ValueError("Unsupported oral airflow header.")
    pos, oral = 12, False
    while pos + 8 <= len(payload):
        tag, length = unpack_from("<4sI", payload, pos)
        pos += 8
        if pos + length > len(payload):
            break
        if tag == b"sdsc":
            oral = payload[pos + 4:pos + 7] == b"oaf"
        if tag == b"data" and oral and length % 2 == 0:
            values = np.frombuffer(payload, dtype="<u2", count=length // 2, offset=pos)
            if values.size and values.max() <= 4095:
                return values.astype(float)
            break
        pos += length
    raise ValueError("Missing or unsupported oral airflow data chunk.")


def load_oral(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha1").hexdigest() != ORAL_SHA1:
            raise ValueError("The Speech Aerodynamics archive disagrees with the publisher checksum.")
    records, excluded = [], []
    with ZipFile(path) as archive:
        lookup = {member.casefold(): member for member in archive.namelist()}
        for member in sorted(lookup):
            if not member.endswith(".dab"):
                continue
            audio = lookup.get(member[:-4] + ".wav")
            if not audio:
                excluded.append([lookup[member], "missing microphone track"])
                continue
            try:
                speech, audio_count, audio_rate = waveform_features(archive.read(audio))
                flow = oral_values(archive.read(lookup[member]))
                # Two export formats are present, with 8:1 and 4:1 sample counts.
                factor = {16_000: 8, 25_000: 4}.get(audio_rate)
                if factor is None or abs(len(flow) * factor - audio_count) > 2 * factor:
                    raise ValueError("Oral airflow and microphone durations disagree.")
                reduced = signal.resample_poly(flow, factor, audio_rate // RATE)
                dynamics = np.abs(np.gradient(gaussian_filter1d(reduced, 3)))
                length = min(len(speech), len(dynamics))
                if length <= 2 * GUARD + RATE // 2 or np.ptp(dynamics[:length]) == 0:
                    raise ValueError("Insufficient changing airflow over the common interval.")
            except ValueError as error:
                excluded.append([lookup[member], str(error)])
                continue
            records.append(Recording(audio, "/".join(audio.split("/")[:2]), speech[:length], dynamics[:length, None]))
    return records, excluded


def load_optical(root):
    records, excluded = [], []
    for title, rate, files in entries(root):
        local = [root / file["name"] for file in files]
        for path, file in zip(local, files, strict=True):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path.name}. Run with --fetch.")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() != file["md5"]:
                    raise ValueError(f"The cached file disagrees with the OSF checksum for {path.name}.")
        speech, _, _ = waveform_features(local[0].read_bytes())
        arcs = []
        for path in local[1:]:
            with Image.open(path) as image:
                values = np.asarray(image.convert("L"))
            # Time runs across the image. The arc spread suppresses uniform changes.
            spread = np.percentile(values, 95, axis=0) - np.median(values, axis=0)
            arcs.append(gaussian_filter1d(spread, 3))
        length = min(len(speech), *(len(arc) for arc in arcs))
        if (rate != RATE or max(abs(len(arc) - len(speech)) for arc in arcs) > RATE // 20
                or length <= 2 * GUARD + RATE // 2 or any(np.ptp(arc) == 0 for arc in arcs)):
            excluded.append([title, "Airflow times or usable signal do not match the published audio."])
            continue
        records.append(Recording(title, title.split("_")[0], speech[:length], np.stack([arc[:length] for arc in arcs], axis=1)))
    return records, excluded


def normalized(values):
    centered = values - values.mean(axis=0)
    return centered / np.maximum(np.sqrt(np.sum(centered**2, axis=0)), 1e-15)


def score(record, speech, lags, shift=0):
    """Compare the same interior time interval across all test conditions."""
    end = len(record.speech) - GUARD
    source = normalized(speech[GUARD + shift:end + shift])
    features = [
        normalized(record.airflow[GUARD + lag:end + lag, column])
        for column, lag in enumerate(lags)
    ]
    return float(np.mean(np.column_stack(features).T @ source))


def lag_profile(tables, distances, delays):
    """Find the best nondecreasing travel delays on training speakers."""
    from itertools import combinations_with_replacement

    options = combinations_with_replacement(range(len(delays)), distances)
    chosen = max(options, key=lambda option: sum(tables[side, i] for side, i in enumerate(option)))
    return tuple(delays[index] for index in chosen)


def train_tables(records, delays):
    per_speaker = defaultdict(list)
    for record in records:
        columns = record.airflow.shape[1]
        end = len(record.speech) - GUARD
        speech = normalized(record.speech[GUARD:end])
        coefficients = []
        for delay in delays:
            flow = normalized(record.airflow[GUARD + delay:end + delay])
            coefficients.append(flow.T @ speech)
        per_speaker[record.speaker].append(np.stack(coefficients, axis=1))
    return {speaker: np.mean(rows, axis=0) for speaker, rows in per_speaker.items()}


def rate(cases, condition):
    paired = [(row["speaker"], row["aligned"] - row[condition]) for row in cases if condition in row]
    if not paired:
        return None
    speakers = sorted({speaker for speaker, _ in paired})
    values = np.array([value for _, value in paired])
    wins = (values > 1e-10).astype(float) + .5 * (np.abs(values) <= 1e-10)
    buckets = [wins[[group == speaker for group, _ in paired]] for speaker in speakers]
    draws = np.random.default_rng(804).integers(len(buckets), size=(4000, len(buckets)))
    totals = np.array([bucket.sum() for bucket in buckets])
    sizes = np.array([len(bucket) for bucket in buckets])
    bootstrap = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {
        "pairs": len(wins), "speakers": len(speakers), "wins_with_half_ties": float(wins.sum()),
        "paired_win_rate": float(wins.mean()),
        "speaker_cluster_bootstrap_95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        "median_score_difference": float(median(values)),
    }


def evaluate(records, delays, *, retakes=False):
    if len({row.speaker for row in records}) < 2:
        raise ValueError("Need multiple speakers for held-out scoring.")
    tables = train_tables(records, delays)
    results = {}
    for index, method in enumerate(("speech_energy", "acoustic_onsets")):
        cases = []
        for record in records:
            training = np.mean([row[:, :, index] for person, row in tables.items() if person != record.speaker], axis=0)
            lags = lag_profile(training, record.airflow.shape[1], delays)
            original = record.speech[:, index]
            row = {"recording": record.identifier, "speaker": record.speaker,
                   "lags_ms": [lag * 1000 // RATE for lag in lags],
                   "aligned": score(record, original, lags)}
            for offset in SHIFTS_MS:
                for sign in (-1, 1):
                    shift = sign * offset
                    row[f"shift_{shift:+d}ms"] = score(record, original, lags, shift * RATE // 1000)
            if retakes:
                alternatives = [item for item in records if item.speaker == record.speaker and item is not record]
                if alternatives:
                    other = min(alternatives, key=lambda item: (abs(len(item.speech) - len(original)), item.identifier))
                    replaced = np.interp(np.linspace(0, len(other.speech) - 1, len(original)),
                                         np.arange(len(other.speech)), other.speech[:, index])
                    row["retake"] = score(record, replaced, lags)
                    row["retake_recording"] = other.identifier
            if len(lags) > 1:
                row["reversed_delays"] = score(record, original, lags[::-1])
            cases.append(row)
        conditions = [f"shift_{offset:+d}ms" for offset in (*(-n for n in SHIFTS_MS), *SHIFTS_MS)]
        results[method] = {"cases": cases, "metrics": {
            condition: rate(cases, condition) for condition in (*conditions, "retake", "reversed_delays")
            if any(condition in row for row in cases)
        }}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data/airflow"))
    parser.add_argument("--out", type=Path, default=Path("results/airflow"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(ORAL_URL, args.data_dir / ORAL_ARCHIVE, 260_000_000)
        fetch_optical(args.data_dir / "optical")
    oral, oral_exclusions = load_oral(args.data_dir / ORAL_ARCHIVE)
    optical, optical_exclusions = load_optical(args.data_dir / "optical")
    report = {
        "oral_flow": {"source": "https://doi.org/10.34847/nkl.bfdfot0f", "excluded": oral_exclusions,
                      "results": evaluate(oral, range(-8, 21, 2))},
        "off_face_optical_flow": {"source": "https://osf.io/yt3h8/", "distances_cm": DISTANCES,
                                   "excluded": optical_exclusions, "results": evaluate(optical, range(0, 101, 5), retakes=True)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, data in report.items():
        cases = data["results"]["acoustic_onsets"]["cases"]
        print(f"{name}: {len(cases)} recordings across {len({case['speaker'] for case in cases})} speakers")


if __name__ == "__main__":
    main()
