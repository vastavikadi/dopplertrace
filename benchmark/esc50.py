"""Evaluate controlled edits on a fixed subset of public ESC-50 recordings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile

from backend.core.audio_extractor import sha256_file
from backend.engine import analyze
from backend.reports import json_report

from .download import ESC_CATEGORIES, ESC_REPO, select_esc
from .scoring import IOU_THRESHOLD, clustered_rate, score_indicators

CONDS = ("published_excerpt", "replacement", "copy_move", "overlay")
INTERVAL = (2.5, 4.5)
SOURCE_START = .25


@dataclass(frozen=True)
class Case:
    parent: str
    category: str
    fold: int
    condition: str
    codec: str
    target: Path
    reference: Path
    donor_source_id: str | None


def _clip(path):
    rate, pcm = wavfile.read(path)
    if rate != 44_100 or pcm.dtype != np.int16 or pcm.shape != (rate * 5,):
        raise ValueError(f"Unexpected ESC-50 audio representation for {path.name}.")
    return pcm.astype(np.float64) / 32768


def _pcm(path, wave):
    pcm = np.rint(np.clip(wave, -1, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(path, 44_100, pcm)


def _rescale(donor, target, relative_gain):
    midpoint = np.sqrt(np.mean(np.square(target)))
    donor_rms = np.sqrt(np.mean(np.square(donor)))
    if not donor_rms:
        raise ValueError("An edit donor is silent in the fixed source interval.")
    return donor * (relative_gain * midpoint / donor_rms)


def _mp3(source, destination):
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source),
        "-map_metadata", "-1", "-af", "volume=0.8", "-c:a", "libmp3lame", "-b:a", "64k", str(destination),
    ], check=True, timeout=30)


def prepare(data_dir):
    dataset = data_dir / "esc50"
    folder = dataset / "evaluation-variants"
    folder.mkdir(parents=True, exist_ok=True)
    selected = select_esc(dataset / "esc50.csv")
    clips = {(row["category"], int(row["fold"])): row for row in selected}
    start, end = (round(t * 44_100) for t in INTERVAL)
    donor_start = round(SOURCE_START * 44_100)
    donor_end = donor_start + end - start
    jobs = []
    for row in selected:
        category, fold = row["category"], int(row["fold"])
        original = dataset / "audio" / row["filename"]
        untouched = _clip(original)
        donor = clips[category, fold % 5 + 1]
        donor_audio = _clip(dataset / "audio" / donor["filename"])[donor_start:donor_end]
        for condition in CONDS:
            donor_id = donor["src_file"] if condition in {"replacement", "overlay"} else None
            target = original
            if condition != "published_excerpt":
                wave = untouched.copy()
                destination = wave[start:end]
                if condition == "replacement":
                    destination[:] = _rescale(donor_audio, destination, 1.0)
                elif condition == "copy_move":
                    destination[:] = untouched[donor_start:donor_end] * .85
                else:
                    destination[:] += _rescale(donor_audio, destination, 10 ** (-12 / 20))
                target = folder / f"{original.stem}-{condition}.wav"
                _pcm(target, wave)
            jobs.append(Case(row["src_file"], category, fold, condition, "wav", target, original, donor_id))
            if fold == 5:
                compressed = folder / f"{original.stem}-{condition}.mp3"
                _mp3(target, compressed)
                jobs.append(Case(row["src_file"], category, fold, condition, "mp3_64k_gain_0.8",
                                 compressed, original, donor_id))
    return jobs


def run_case(case):
    analysis = analyze(case.target, reference=case.reference)
    report = analysis.report
    interval = None if case.condition == "published_excerpt" else list(INTERVAL)
    if abs(report["signal"]["duration_s"] - 5.0) > .002:
        raise ValueError(f"Unexpected duration for {case.target.name}.")
    reference = report["reference_comparison"]
    indicators = report["observations"]
    return {
        **{key: value for key, value in asdict(case).items() if key not in {"target", "reference"}},
        "source_filename": case.reference.name,
        "target_sha256": report["media"]["sha256"], "source_sha256": reference["reference_sha256"],
        "engine_version": report["engine_version"], "software": report["software"],
        "settings": report["settings"], "truth_interval_s": interval,
        "reference_status": reference["status"], "reference_overlap_s": reference["compared_overlap_s"],
        "observations": indicators, "doppler_like_count": report["candidate_counts"]["doppler_like"],
        "blind": score_indicators(indicators, interval, use_reference=False),
        "reference_assisted": score_indicators(indicators, interval, use_reference=True),
    }


def summarize(rows):
    results = {}
    for codec in ("wav", "mp3_64k_gain_0.8", "wav_matched_to_mp3"):
        collection = ([row for row in rows if row["codec"] == "wav" and row["fold"] == 5]
                      if codec == "wav_matched_to_mp3" else [row for row in rows if row["codec"] == codec])
        report = {}
        for condition in CONDS:
            items = [row for row in collection if row["condition"] == condition]
            details = {"reference_status_counts": dict(Counter(row["reference_status"] for row in items))}
            for mode in ("blind", "reference_assisted"):
                result = {"alert_rate": clustered_rate(items, lambda row: row[mode]["alert"], "category")}
                if condition != "published_excerpt":
                    result["localized_rate"] = clustered_rate(items, lambda row: row[mode]["localized"], "category")
                    overlaps = [row[mode]["best_iou"] for row in items if row[mode]["localized"]]
                    result["median_iou_when_localized"] = round(float(np.median(overlaps)), 4) if overlaps else None
                details[mode] = result
            report[condition] = details
        results[codec] = report
    return results


def plot(summary, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.2, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    x = np.arange(len(CONDS))
    for offset, mode, color, label in (
        (-.19, "blind", "#19776d", "Without reference"),
        (.19, "reference_assisted", "#995a84", "With trusted reference"),
    ):
        metrics = [summary["wav"][condition][mode]["alert_rate"] for condition in CONDS]
        bars = axis.bar(x + offset, [m["rate"] * 100 for m in metrics], .35, color=color, label=label)
        axis.bar_label(bars, labels=[f"{m['count']}/{m['n']}" for m in metrics], padding=3, fontsize=9)
    axis.set(
        title="DopplerTrace v0.4.0 review indicators on ESC-50-derived WAV cases",
        ylabel="Recordings with any review indicator (%)", ylim=(0, 115),
        xticks=x, xticklabels=["Published excerpts", "Replacement", "Copy–move", "Overlay at −12 dB"],
    )
    axis.legend(loc="upper left", frameon=False)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    figure.savefig(destination, dpi=140)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".benchmark-data"))
    parser.add_argument("--out", type=Path, default=Path("results/milestone-5"))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    cases = prepare(args.data_dir.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, row in enumerate(executor.map(run_case, cases, chunksize=4), start=1):
            rows.append(row)
            if index % 24 == 0:
                print(f"ESC-50: {index}/{len(cases)} cases scored", flush=True)
    summary = summarize(rows)
    provenance = {
        "description": "Fixed, non-commercial research pilot. Published excerpts are nominal controls.",
        "source": ESC_REPO, "esc50_revision": (args.data_dir / "esc50/revision.txt").read_text().strip(),
        "dataset_metadata_sha256": sha256_file(args.data_dir / "esc50/esc50.csv"),
        "categories": list(ESC_CATEGORIES), "distinct_parent_captures": len({row["parent"] for row in rows}),
        "case_count": len(rows), "edit_interval_s": list(INTERVAL), "copy_source_start_s": SOURCE_START,
        "localization_iou_threshold": IOU_THRESHOLD, "engine_version": rows[0]["engine_version"],
        "settings": rows[0]["settings"], "software": rows[0]["software"], "results": summary,
    }
    (args.out / "esc50-cases.json").write_text(json_report(rows), encoding="utf-8", newline="\n")
    (args.out / "esc50-metrics.json").write_text(json_report(provenance), encoding="utf-8", newline="\n")
    plot(summary, args.out / "esc50-alert-rates.png")
    print(f"Saved ESC-50 metrics for {len(rows)} cases", flush=True)


if __name__ == "__main__":
    main()
