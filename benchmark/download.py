"""Download the official public inputs for the DopplerTrace validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ESC_CATEGORIES = (
    "airplane", "helicopter", "train", "engine", "siren", "car_horn",
    "wind", "rain", "crackling_fire", "chirping_birds", "clock_tick", "vacuum_cleaner",
)
ESC_REPO = "https://github.com/karolpiczak/ESC-50"
ESC_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
DLR_DOI = "https://doi.org/10.5281/zenodo.20494053"
DLR_URL = "https://zenodo.org/records/20494053/files/REC139.h5?download=1"
DLR_MD5 = "1fb08d67965550d26d5b35abaf71f3f3"


def fetch(url, target, max_bytes, *, md5=None):
    target = Path(target)
    if target.is_file() and target.stat().st_size:
        if md5 is None:
            return
        with target.open("rb") as file:
            if hashlib.file_digest(file, "md5").hexdigest() == md5:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        pending = None
        try:
            with urlopen(Request(url, headers={"User-Agent": "DopplerTrace-research/0.4"}), timeout=55) as source:
                with NamedTemporaryFile(dir=target.parent, prefix="download-", delete=False) as destination:
                    pending = Path(destination.name)
                    total = 0
                    checksum = hashlib.md5(usedforsecurity=False) if md5 else None
                    while chunk := source.read(1024 * 1024):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Published file exceeds the expected limit for {target.name}.")
                        if checksum:
                            checksum.update(chunk)
                        destination.write(chunk)
            if total == 0 or (checksum and checksum.hexdigest() != md5):
                raise ValueError(f"Download failed the size or checksum check for {target.name}.")
            pending.replace(target)
            return
        except HTTPError as error:
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


def select_esc(metadata):
    with metadata.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    selected, used = [], set()
    for fold in range(1, 6):
        for category in ESC_CATEGORIES:
            choices = sorted(
                (row for row in rows if row["category"] == category and int(row["fold"]) == fold),
                key=lambda row: row["filename"],
            )
            chosen = next(row for row in choices if row["src_file"] not in used)
            used.add(chosen["src_file"])
            selected.append(chosen)
    return selected


def download_esc(root, revision=ESC_REVISION):
    directory = root / "esc50"
    revision_file = directory / "revision.txt"
    if len(revision) != 40 or any(character not in "0123456789abcdef" for character in revision):
        raise ValueError("Supply a 40-character ESC-50 Git revision.")
    if revision_file.is_file() and revision != revision_file.read_text(encoding="ascii").strip():
        raise ValueError("Use a fresh data directory for a different ESC-50 revision.")
    base = "https://raw.githubusercontent.com/karolpiczak/ESC-50/" + revision
    metadata = directory / "esc50.csv"
    fetch(base + "/meta/esc50.csv", metadata, 2_000_000)
    fetch(base + "/LICENSE", directory / "LICENSE", 2_000_000)
    revision_file.write_text(revision + "\n", encoding="ascii")
    selected = select_esc(metadata)

    def download(row):
        name = row["filename"]
        if Path(name).name != name or not name.endswith(".wav"):
            raise ValueError("Unexpected filename in ESC-50 metadata.")
        fetch(base + "/audio/" + name, directory / "audio" / name, 1_000_000)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for count, _ in enumerate(workers.map(download, selected), start=1):
            if count % 15 == 0:
                print(f"ESC-50: {count}/{len(selected)} clips ready", flush=True)
    print(f"ESC-50 revision {revision}", flush=True)


def download_dlr(root):
    target = root / "dlr" / "REC139.h5"
    fetch(DLR_URL, target, 350_000_000, md5=DLR_MD5)
    print(f"DLR RECORD 139: verified {target.stat().st_size:,} bytes against the publisher checksum", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=("esc50", "dlr"))
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--esc-revision", default=ESC_REVISION)
    args = parser.parse_args()
    for dataset in args.datasets:
        if dataset == "esc50":
            download_esc(args.data_dir, args.esc_revision)
        elif dataset == "dlr":
            download_dlr(args.data_dir)


if __name__ == "__main__":
    main()
