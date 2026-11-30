from io import BytesIO
import json

import numpy as np
import pytest

from backend.aircraft.flight_matcher import ecef
from benchmark import archive
from benchmark.dlr import local_geodetic
from benchmark.scoring import clustered_rate, interval_iou, score_indicators


def test_scoring_excludes_reference_evidence_for_blind_cases():
    actual = [2.5, 4.5]
    findings = [
        {"kind": "background_level_step", "review_interval_s": [np.float64(.4), np.float64(1.2)]},
        {"kind": "reference_audio_divergence", "review_interval_s": [np.float64(2.6), np.float64(4.4)]},
    ]
    blind = score_indicators(findings, actual, use_reference=False)
    assert blind["alert"] and blind["localized"] is False
    assisted = score_indicators(findings, actual, use_reference=True)
    assert assisted["localized"] is True
    assert assisted["best_iou"] == pytest.approx(.9)
    assert json.loads(json.dumps(assisted))["localized"] is True
    assert interval_iou([1, 2], [2, 3]) == 0
    clean = score_indicators(findings, None, use_reference=False)
    assert clean["best_iou"] is None and clean["localized"] is None


def test_clustered_rate_preserves_denominators():
    rows = [{"session": "one", "flag": True}, {"session": "one", "flag": False},
            {"session": "two", "flag": True}]
    result = clustered_rate(rows, lambda row: row["flag"], "session")
    assert (result["count"], result["n"]) == (2, 3)
    assert result["rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert result["cluster_bootstrap_95"] == [.5, 1.0]


def test_local_flyover_coordinates_preserve_range():
    points = np.array([[124.712, 2.156, 198.636], [-.12, .21, -.079], [-97.146, -1.134, 175.365]])
    projected = ecef(local_geodetic(points))
    distances = np.linalg.norm(projected - projected[1], axis=1)
    assert distances == pytest.approx(np.linalg.norm(points - points[1], axis=1), abs=1e-6)


def test_public_archive_retries_truncated_byte_ranges(monkeypatch):
    requested = []

    class PartialResponse(BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 1-5/6"}

    def fetch(request, timeout):
        requested.append(request.get_header("Range"))
        return PartialResponse(b"de" if len(requested) == 1 else b"bcdef")

    monkeypatch.setattr(archive, "urlopen", fetch)
    monkeypatch.setattr(archive, "sleep", lambda _: None)
    source = archive.RangeReader("https://example.test/data.zip", 6)
    source.seek(1)
    assert source.read(3) == b"bcd"
    assert source.read(2) == b"ef"
    assert requested == ["bytes=1-5", "bytes=1-5"]
