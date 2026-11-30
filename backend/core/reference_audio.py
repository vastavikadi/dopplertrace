from itertools import groupby

import numpy as np

from .waveform_match import MATCH_RATE, find_waveform_peak, waveform_stats

WINDOW_S = .5
MINIMUM_REGION_S = 1.5
ALIGNMENT_SEARCH_S = .064
ANCHOR_S = 1.0
ANCHOR_SCORE = .84


def _overlap(media, reference, offset):
    return max(0, offset), min(len(media), len(reference) + offset)


def _clock_alignment(media, reference, declared, first, last):
    size = round(ANCHOR_S * MATCH_RATE)
    steps = min(36, 1 + (last - first - size) // (size // 2))
    if steps < 2:
        return "insufficient_overlap", None, []
    margin = round(ALIGNMENT_SEARCH_S * MATCH_RATE)
    anchors = []
    for start in np.linspace(first, last - size, steps, dtype=int):
        expected = int(start - declared)
        match = find_waveform_peak(
            media[start:start + size], reference, expected - margin, expected + margin,
            minimum_score=ANCHOR_SCORE, minimum_margin=.055,
        )
        if match:
            reference_start, score = match
            anchors.append((int(start), int(start - reference_start), score))

    residual_tolerance = round(.001 * MATCH_RATE)
    groups = {}
    for _, offset, _ in anchors:
        compatible = [anchor for anchor in anchors if abs(anchor[1] - offset) <= residual_tolerance]
        if compatible[-1][0] - compatible[0][0] >= size:
            groups[offset] = compatible
    if not groups:
        return "no_shared_anchor", None, []
    best = max(groups, key=lambda lag: (len(groups[lag]), -abs(lag - declared), -lag))
    if any(abs(lag - best) > 2 * residual_tolerance for lag in groups):
        return "ambiguous_alignment", None, []
    chosen = groups[best]
    offset = round(float(np.median([anchor[1] for anchor in chosen])))
    return "aligned", offset, chosen


def _windows(media, reference, offset, first, last):
    width = round(WINDOW_S * MATCH_RATE)
    for start in range(first, last - width + 1, width):
        end = start + width
        left, right, score = waveform_stats(media[start:end], reference[start - offset:end - offset])
        residual = float(10 * np.log10(max(1e-8, 1 - score**2))) if score is not None and score > 0 else None
        status = "uncertain"
        if left != right or (score is not None and score <= .45):
            status = "divergent"
        elif not left and not right:
            status = "quiet"
        elif score is not None and score >= .80:
            status = "shared"
        yield {
            "start_s": round(start / MATCH_RATE, 5),
            "end_s": round(end / MATCH_RATE, 5),
            "status": status,
            "correlation": None if score is None else round(score, 6),
            "gain_aligned_residual_db": None if residual is None else round(residual, 4),
        }


def _regions(windows, baseline):
    if baseline is not None:
        for window in windows:
            residual = window["gain_aligned_residual_db"]
            if window["status"] == "shared" and residual >= max(-32, baseline + 10):
                window["status"] = "elevated_residual"
    regions = []
    for status, group in groupby(windows, key=lambda window: window["status"]):
        items = list(group)
        if status not in {"divergent", "elevated_residual"}:
            continue
        start, end = items[0]["start_s"], items[-1]["end_s"]
        if len(items) * WINDOW_S < MINIMUM_REGION_S:
            continue
        surrounding = [
            label for label, condition in (
                ("before", any(w["status"] == "shared" and start - 2 <= w["end_s"] <= start for w in windows)),
                ("after", any(w["status"] == "shared" and end <= w["start_s"] <= end + 2 for w in windows)),
            ) if condition
        ]
        difference = status == "divergent"
        regions.append({
            "kind": "reference_audio_divergence" if difference else "reference_residual_increase",
            "time_s": start,
            "review_interval_s": [start, end],
            "nearby_shared_audio": surrounding,
            "interpretation": (
                "Sustained low similarity to the aligned reference. Review the interval for possible "
                "replacement, a mix change, or another difference in the supplied versions."
                if difference else
                "Shared waveform persists with a higher residual than other matching windows. "
                "Review background, mixing, and encoding differences."
            ),
        })
    return regions


def compare_reference(media, reference, reference_metadata, declared_offset_s: float) -> tuple[dict, list[dict]]:
    declared = round(declared_offset_s * MATCH_RATE)
    first, last = _overlap(media, reference, declared)
    review = {
        "status": "insufficient_overlap",
        "reference_sha256": reference_metadata["sha256"],
        "reference_decoded_wave_sha256": reference_metadata["decoded_wave_sha256"],
        "reference_audio_stream": reference_metadata["selected_audio_stream"],
        "reference_channel": reference_metadata["selected_channel_zero_based"],
        "declared_offset_s": declared_offset_s,
        "aligned_offset_s": None,
        "nominal_overlap_s": max(0, last - first) / MATCH_RATE,
        "compared_overlap_s": 0.0,
        "anchors": [],
        "windows": [],
        "baseline_residual_db": None,
    }
    if last - first < 3 * MATCH_RATE:
        return review, []
    status, offset, anchors = _clock_alignment(media, reference, declared, first, last)
    review["status"] = status
    if offset is None:
        return review, []
    first, last = _overlap(media, reference, offset)
    windows = list(_windows(media, reference, offset, first, last))
    noise = [w["gain_aligned_residual_db"] for w in windows
             if w["correlation"] is not None and w["correlation"] >= .85]
    baseline = round(float(np.percentile(noise, 25)), 4) if len(noise) >= 4 else None
    regions = _regions(windows, baseline)
    review.update({
        "status": "differences_found" if regions else "no_sustained_differences",
        "aligned_offset_s": offset / MATCH_RATE,
        "compared_overlap_s": len(windows) * WINDOW_S,
        "anchors": [{"time_s": start / MATCH_RATE, "offset_s": lag / MATCH_RATE, "correlation": round(score, 6)}
                    for start, lag, score in anchors],
        "windows": windows,
        "baseline_residual_db": baseline,
    })
    return review, regions
