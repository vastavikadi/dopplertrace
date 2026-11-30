"""Score review indicators against independently declared edit intervals."""

from collections import defaultdict

import numpy as np

IOU_THRESHOLD = 0.20


def interval_iou(a, b):
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - overlap
    return float(overlap / union) if union > 0 else 0.0


def score_indicators(indicators, interval, *, use_reference):
    eligible = [finding for finding in indicators
                if use_reference or not finding["kind"].startswith("reference_")]
    candidates = [finding["review_interval_s"] for finding in eligible if finding.get("review_interval_s")]
    match = max(candidates, key=lambda candidate: interval_iou(candidate, interval), default=None) if interval else None
    score = interval_iou(match, interval) if match is not None else 0.0
    localized = None if interval is None else score >= IOU_THRESHOLD
    return {
        "alert": bool(eligible),
        "kinds": sorted({finding["kind"] for finding in eligible}),
        "localized": localized,
        "best_iou": round(score, 6) if interval else None,
        "matched_interval_s": match if localized else None,
    }


def clustered_rate(rows, rule, cluster_key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[cluster_key]].append(bool(rule(row)))
    counts = np.asarray([(sum(group), len(group)) for group in groups.values()], dtype=int)
    if not len(counts):
        return {"count": 0, "n": 0, "rate": None, "cluster_bootstrap_95": None}
    success, n = counts.sum(axis=0)
    interval = None
    if len(counts) > 1 and 0 < success < n:
        rng = np.random.default_rng(54012)
        draws = rng.integers(0, len(counts), size=(4_000, len(counts)))
        pairs = counts[draws].sum(axis=1)
        interval = np.quantile(pairs[:, 0] / pairs[:, 1], [.025, .975]).round(6).tolist()
    return {
        "count": int(success), "n": int(n), "rate": round(float(success / n), 6),
        "cluster_bootstrap_95": interval,
    }
