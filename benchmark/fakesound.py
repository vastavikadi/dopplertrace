"""Fetch and score published FakeSound examples with explicit edit intervals."""

import argparse
from base64 import b64decode
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from backend.engine import analyze
from backend.reports import json_report

from .archive import RangeReader, cache_audio_member
from .download import fetch
from .scoring import IOU_THRESHOLD, clustered_rate, score_indicators

HF_REVISION = "eaaa804190778055f5cdbdb2fd700fe0db5b07b3"
REPOSITORY = "https://huggingface.co/datasets/ZeyuXie/FakeSound"
ARCHIVE_SIZE = 986_570_159
PROTOCOL = {
    "easy": "27932c67e7a9fd480da06fc753c495726f4b4163",
    "hard": "b2ff7060d57c2bfeada753dc4673ecf7f1e83dda",
    "zeroshot": "9a3be7fd0a82aa6dfc21db3f505703d8649a6fe3",
}
PICK_PER_SPLIT = 12


def protocol_rows(path, blob):
    raw = b64decode(json.loads(path.read_text(encoding="utf-8"))["content"])
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if digest != blob:
        raise ValueError("FakeSound metadata does not match the pinned Git blob.")
    return json.loads(raw)["audios"]


def select_clip_rows(protocol_rows_by_split, archive_paths):
    selected, parents = [], set()
    for split, rows in protocol_rows_by_split.items():
        choices = []
        for row in rows:
            clip = row["audio_id"]
            interval = tuple(float(value) for value in row["onset_offset"].split("_"))
            if interval == (0, 0):
                continue
            if not (len(interval) == 2 and 0 <= interval[0] < interval[1] <= 10):
                raise ValueError("Unexpected FakeSound edit interval.")
            parts = clip.rsplit("_", 2)
            if len(parts) != 3 or not re.fullmatch(r"[\w-]{11}", parts[0]):
                raise ValueError("Unexpected FakeSound audio identifier.")
            if parts[1:] != row["onset_offset"].split("_") or PurePosixPath(row["filepath"]).stem != clip:
                raise ValueError("FakeSound annotation and filename disagree.")
            archive_path = f"FakeSound/audio_data/{split}/{clip}.wav"
            if archive_path in archive_paths:
                choices.append({
                    "split": split, "source_id": parts[0], "clip": clip,
                    "truth_interval_s": list(interval), "archive_path": archive_path,
                })
        choices.sort(key=lambda item: hashlib.sha256(("dopplertrace-v0.4:" + item["clip"]).encode()).digest())
        count = 0
        for item in choices:
            if item["source_id"] in parents:
                continue
            parents.add(item["source_id"])
            selected.append(item)
            count += 1
            if count == PICK_PER_SPLIT:
                break
        if count != PICK_PER_SPLIT:
            raise ValueError(f"The FakeSound archive has too few matching clips in {split}.")
    return selected


def download(data_dir):
    root = data_dir / "fakesound"
    protocols = {}
    for split, blob in PROTOCOL.items():
        path = root / f"{split}-git-blob.json"
        fetch("https://api.github.com/repos/FakeSoundData/FakeSound/git/blobs/" + blob, path, 300_000)
        protocols[split] = protocol_rows(path, blob)
    url = f"{REPOSITORY}/resolve/{HF_REVISION}/FakeSound.zip"
    with ZipFile(RangeReader(url, ARCHIVE_SIZE)) as archive:
        selected = select_clip_rows(protocols, set(archive.namelist()))
        for index, item in enumerate(selected, start=1):
            destination = root / item["split"] / (item["clip"] + ".wav")
            cache_audio_member(archive, item["archive_path"], destination, 2_000_000)
            if index % PICK_PER_SPLIT == 0:
                print(f"FakeSound: {index}/{len(selected)} clips ready", flush=True)
    (root / "selected.json").write_text(json_report(selected), encoding="utf-8", newline="\n")


def run_case(args):
    root, item = args
    path = root / item["split"] / (item["clip"] + ".wav")
    report = analyze(path).report
    if abs(report["signal"]["duration_s"] - 10) > .005:
        raise ValueError(f"Unexpected duration for {path.name}.")
    return {
        **item, "sha256": report["media"]["sha256"], "engine_version": report["engine_version"],
        "software": report["software"], "settings": report["settings"],
        "observations": report["observations"],
        **score_indicators(report["observations"], item["truth_interval_s"], use_reference=False),
    }


def run(data_dir, destination, workers):
    root = data_dir / "fakesound"
    selected = json.loads((root / "selected.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(run_case, [(root, row) for row in selected], chunksize=3))
    results = {}
    for split in (*PROTOCOL, "all"):
        cases = rows if split == "all" else [row for row in rows if row["split"] == split]
        results[split] = {
            "alert_rate": clustered_rate(cases, lambda row: row["alert"], "source_id"),
            "localized_rate": clustered_rate(cases, lambda row: row["localized"], "source_id"),
        }
    summary = {
        "source": REPOSITORY, "hf_revision": HF_REVISION, "protocol_git_blobs": PROTOCOL,
        "engine_version": rows[0]["engine_version"], "software": rows[0]["software"],
        "settings": rows[0]["settings"], "localization_iou_threshold": IOU_THRESHOLD,
        "description": "Positive-only public subset. Selection uses edit-interval metadata and archive membership.",
        "results": results,
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "fakesound-cases.json").write_text(json_report(rows), encoding="utf-8", newline="\n")
    (destination / "fakesound-metrics.json").write_text(json_report(summary), encoding="utf-8", newline="\n")
    print(f"Saved FakeSound metrics for {len(rows)} cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--out", type=Path, default=Path("results/milestone-5"))
    parser.add_argument("--fetch", action="store_true", help="Fetch the fixed set before running offline analysis")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.fetch:
        download(args.data_dir)
    run(args.data_dir, args.out, args.workers)


if __name__ == "__main__":
    main()
