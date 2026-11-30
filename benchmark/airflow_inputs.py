"""Select and cache released recordings for the airflow feasibility study."""

import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from .download import fetch


OSF = "https://api.osf.io/v2/nodes/yt3h8/files/osfstorage/"
FOLDERS = {
    "audio": "67cfa8f5da053f7c8e2277bf",
    "highpass": "67cfa90a86cb2435e7cd1d20",
}
GEOMETRY = "https://osf.io/download/67cfa7f186cb2435e7cd1c4c/"
DISTANCES = (5, 15, 25)
PHRASE = "the beige hue on the waters of the loch impressed all"
ORAL_URL = "https://api.nakala.fr/data/10.34847/nkl.bfdfot0f/8119c9a7ed43f3248c9ce5e86cc225964e9bd570"
ORAL_SHA1 = "8119c9a7ed43f3248c9ce5e86cc225964e9bd570"
ORAL_ARCHIVE = "CorpusAerodynamique.zip"


def read_index(root, key):
    cached = root / f"{key}-index.json"
    if not cached.exists():
        pages = []
        url = OSF + FOLDERS[key] + "/?page[size]=100"
        while url:
            path = root / f"{key}-page-{len(pages)}.json"
            fetch(url, path, 4_000_000)
            page = json.loads(path.read_text(encoding="utf-8"))
            pages.extend(
                {"name": row["attributes"]["name"], "url": row["links"].get("download"),
                 "md5": row["attributes"]["extra"]["hashes"]["md5"]}
                for row in page["data"] if row["attributes"]["kind"] == "file"
            )
            url = page["links"]["next"]
            if url and not url.startswith(OSF):
                raise ValueError("Unexpected OSF pagination URL.")
        cached.write_text(json.dumps(pages), encoding="utf-8")
    rows = json.loads(cached.read_text(encoding="utf-8-sig"))
    return {row["name"].casefold(): row for row in rows}


def entries(root):
    audio = read_index(root, "audio")
    motion = read_index(root, "highpass")
    with (root / "geometry.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["ExcludeLips"] != "FALSE" or row["Phrase"].casefold() != PHRASE:
            continue
        title = row["Title"]
        if not re.fullmatch(r"S\d+_\d+", title):
            raise ValueError(f"Unexpected optical trace identifier {title}.")
        audio_name = Path(row["AudioBase"]).name
        files = [audio.get(f"{audio_name}_clipped.wav".casefold())]
        files.extend(motion.get(f"{title}_kymograph{distance}.png".casefold()) for distance in DISTANCES)
        if all(files):
            yield title, int(row["VideoRateSchlieren"]), files


def fetch_optical(root):
    fetch(GEOMETRY, root / "geometry.csv", 100_000)
    selected = list(entries(root))
    files = [file for _, _, files in selected for file in files]

    def download(row):
        name = row["name"]
        if (not re.fullmatch(r"[\w.]+", name) or not row["url"].startswith("https://osf.io/download/")
                or not re.fullmatch(r"[a-f0-9]{32}", row["md5"] or "")):
            raise ValueError(f"Unexpected OSF file metadata for {name}.")
        fetch(row["url"], root / name, 3_000_000, md5=row["md5"])

    with ThreadPoolExecutor(max_workers=6) as workers:
        for index, _ in enumerate(workers.map(download, files), start=1):
            if index % 20 == 0:
                print(f"OSF optical data: {index}/{len(files)} inputs ready", flush=True)
    print(f"OSF optical data: {len(selected)} synchronized recordings ready", flush=True)
