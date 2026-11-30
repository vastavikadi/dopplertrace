"""Measure candidate coverage in audible-aircraft and background recordings."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scipy.io import wavfile

from backend.core.audio_extractor import sha256_file
from backend.engine import analyze
from backend.reports import json_report

from .archive import RangeReader, cache_audio_member
from .download import fetch
from .scoring import clustered_rate

DOI = "https://doi.org/10.5281/zenodo.10215080"
BASE = "https://zenodo.org/records/10215080/files/"
METADATA_MD5 = "aabd99b1b2efe0895e212232bca07e46"
ARCHIVE_SIZE = 1_169_017_090
CLIP_SECONDS = 10
PER_CLASS = 18


def select(metadata, members):
    with metadata.open(encoding="utf-8-sig", newline="") as source:
        published = list(csv.DictReader(source))
    by_name = {}
    for member in sorted(members):
        if member.startswith("audio/") and member.endswith(".wav"):
            name = PurePosixPath(member).name
            if name in by_name:
                raise ValueError(f"Duplicate filename in the public archive: {name}")
            by_name[name] = member
    chosen = []
    for label in ("0", "1"):
        sessions = defaultdict(list)
        for row in published:
            if row["train-test"] != "test" or row["class"] != label:
                continue
            label_start, duration, file_length = (float(row[key]) for key in ("offset", "duration", "file_length"))
            path = by_name.get(row["filename"])
            if path is None or duration < CLIP_SECONDS or label_start < 0 or label_start + duration > file_length + .05:
                continue
            if Path(row["filename"]).name != row["filename"] or not row["filename"].endswith(".wav"):
                raise ValueError("Unexpected AeroSonicDB filename.")
            sessions[row["session"]].append({
                "published_filename": row["filename"], "archive_path": path, "session": row["session"],
                "case_class": "aircraft_audible" if label == "1" else "background",
                "time_bucket": (row["date"], row["location"], row["time"][:2], int(row["time"][3:5]) // 5),
                "aircraft_id": row["hex_id"] if label == "1" else None,
                "clip_start_s": min(file_length - CLIP_SECONDS, label_start + (duration - CLIP_SECONDS) / 2),
            })
        queues = [deque(sorted(sessions[name], key=lambda item: hashlib.sha256(
            ("dopplertrace-v0.4:" + item["published_filename"]).encode()).digest())) for name in sorted(sessions)]
        buckets, aircraft, count = set(), set(), 0
        while count < PER_CLASS and any(queues):
            for queue in queues:
                while queue:
                    item = queue.popleft()
                    if item["time_bucket"] in buckets or (item["aircraft_id"] and item["aircraft_id"] in aircraft):
                        continue
                    buckets.add(item.pop("time_bucket"))
                    aircraft.add(item.pop("aircraft_id"))
                    chosen.append(item)
                    count += 1
                    break
                if count == PER_CLASS:
                    break
        if count != PER_CLASS:
            raise ValueError(f"Too few suitable AeroSonicDB test clips for class {label}.")
    return chosen


def download(root):
    metadata = root / "sample_meta.csv"
    fetch(BASE + "sample_meta.csv?download=1", metadata, 1_000_000, md5=METADATA_MD5)
    with ZipFile(RangeReader(BASE + "audio.zip?download=1", ARCHIVE_SIZE)) as archive:
        selected = select(metadata, set(archive.namelist()))
        for index, item in enumerate(selected, start=1):
            original = root / "audio" / item["published_filename"]
            cache_audio_member(archive, item["archive_path"], original, 12_000_000)
            if index % 9 == 0:
                print(f"AeroSonicDB: {index}/{len(selected)} clips ready", flush=True)
    (root / "selected.json").write_text(json_report(selected), encoding="utf-8", newline="\n")


def run_case(payload):
    root, item = payload
    original = root / "audio" / item["published_filename"]
    rate, source = wavfile.read(original)
    first = round(item["clip_start_s"] * rate)
    stop = first + rate * CLIP_SECONDS
    if first < 0 or stop > len(source):
        raise ValueError(f"The published event interval is outside {original.name}.")
    destination = root / "prepared" / original.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(destination, rate, source[first:stop])
    report = analyze(destination).report
    return {
        **item, "source_sha256": sha256_file(original), "excerpt_sha256": report["media"]["sha256"],
        "engine_version": report["engine_version"], "settings": report["settings"], "software": report["software"],
        "clip_start_s": first / rate, "clip_end_s": stop / rate,
        "tonal_candidates": report["candidate_counts"]["reported"],
        "doppler_like_candidates": report["candidate_counts"]["doppler_like"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--out", type=Path, default=Path("results/milestone-5"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    root = args.data_dir / "aerosonic"
    if args.fetch:
        download(root)
    selected = json.loads((root / "selected.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        cases = list(workers.map(run_case, [(root, item) for item in selected], chunksize=3))
    summaries = {}
    for label in ("background", "aircraft_audible"):
        rows = [row for row in cases if row["case_class"] == label]
        summaries[label] = {
            "sessions": len({row["session"] for row in rows}),
            "tonal_candidate_rate": clustered_rate(rows, lambda row: row["tonal_candidates"] > 0, "session"),
            "doppler_like_candidate_rate": clustered_rate(rows, lambda row: row["doppler_like_candidates"] > 0, "session"),
        }
    summary = {
        "source_doi": DOI, "metadata_sha256": sha256_file(root / "sample_meta.csv"),
        "description": "Ten-second annotated test-set excerpts. Tonal coverage measures unclassified candidates.",
        "engine_version": cases[0]["engine_version"], "settings": cases[0]["settings"], "software": cases[0]["software"],
        "results": summaries,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "aerosonic-cases.json").write_text(json_report(cases), encoding="utf-8", newline="\n")
    (args.out / "aerosonic-metrics.json").write_text(json_report(summary), encoding="utf-8", newline="\n")
    print(f"Saved AeroSonicDB metrics for {len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()
