from contextlib import closing
import json
import shutil
import sqlite3
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from backend.analysis_store import AnalysisStore
from backend.main import create_app
from sample_data.generate import manipulation_demo_inputs


def test_write_is_atomic_and_listing_pages_are_stable(tmp_path):
    path = tmp_path / "cases.sqlite3"
    store = AnalysisStore(path)
    report = {"signal": {"duration_s": 4.2}}
    plots = {"waveform": {"times_s": [0.1]}, "spectrogram": {"times_s": [0.2]}}
    first = store.save(report, plots, "First")
    second = store.save(report, plots, None)
    page = store.list_page(1, None)
    assert page["items"][0]["id"] == second["id"]
    newer = store.save(report, plots, "New")
    older = store.list_page(1, page["next_before"])
    assert [item["id"] for item in older["items"]] == [first["id"]]
    assert older["next_before"] is None
    assert store.get(first["id"]).response() == first
    assert store.delete(newer["id"])
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute("SELECT COUNT(*) FROM analysis_views").fetchone()[0] == 2
        connection.execute("CREATE TRIGGER reject_view BEFORE INSERT ON analysis_views "
                           "BEGIN SELECT RAISE(ABORT, 'test failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        store.save(report, plots, "Incomplete")
    assert len(store.list_page(10, None)["items"]) == 2


def test_legacy_json_only_report_and_safe_html(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    identifier = str(uuid4())
    report = {
        "schema_version": "1.0",
        "engine_version": "0.1.0",
        "media": {"sha256": "c" * 64, "video_streams": []},
        "signal": {"duration_s": 10.0},
        "assessment": {"authenticity": "inconclusive"},
        "observations": [{
            "kind": "ambient_spectral_transition", "time_s": 5,
            "interpretation": "<script>alert('stored report script')</script>",
        }],
    }
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE reports (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        connection.execute("INSERT INTO reports VALUES (?, ?)", (identifier, json.dumps(report)))
    client = TestClient(create_app(path, serve_frontend=False))
    summary = client.get("/api/analyses").json()["items"][0]
    assert summary["id"] == identifier
    assert summary["saved_at"] is None
    assert not summary["plots_available"]
    reopened = client.get("/api/analyses/" + identifier).json()
    assert reopened["report"] == report
    assert reopened["waveform"] is None and reopened["spectrogram"] is None
    assert client.get("/api/reports/" + identifier).json() == report
    export = client.get("/api/reports/" + identifier + "/html")
    assert export.status_code == 200
    assert "<script>" not in export.text and "&lt;script&gt;" in export.text
    assert "Annotated waveform" not in export.text


def test_web_upload_can_be_reopened_and_exported(tmp_path, monkeypatch):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    path = tmp_path / "web.sqlite3"
    recording, reference = manipulation_demo_inputs(tmp_path / "media")
    client = TestClient(create_app(path, serve_frontend=False))
    response = client.post(
        "/api/analyses", files={"media": (recording.name, recording.read_bytes()),
                                "reference_media": (reference.name, reference.read_bytes())},
        data={"authorized": "true", "case_label": "  Synthetic   review  "},
    )
    assert response.status_code == 201, response.text
    item = response.json()
    assert item["case_label"] == "Synthetic review" and item["saved_at"].endswith("+00:00")
    identifier = item["id"]
    fresh_client = TestClient(create_app(path, serve_frontend=False))
    archived = fresh_client.get("/api/analyses/" + identifier)
    assert archived.json() == item
    entry = fresh_client.get("/api/analyses").json()["items"][0]
    assert entry["plots_available"] and entry["indicator_count"] == len(item["report"]["observations"])
    assert "observations" not in entry and "waveform" not in entry
    export = fresh_client.get("/api/reports/" + identifier + "/html")
    assert export.status_code == 200
    assert "text/html" in export.headers["content-type"] and ".html" in export.headers["content-disposition"]
    assert export.headers["cache-control"] == "no-store"
    assert "data:image/png;base64,iVBORw0KGgo" in export.text and "9.50–13.00 s" in export.text
    assert "Synthetic review" not in export.text
    assert recording.name not in export.text and reference.name not in export.text
    assert recording.name not in json.dumps(archived.json())
    assert fresh_client.delete("/api/analyses/" + identifier).status_code == 204
    assert fresh_client.get("/api/analyses/" + identifier).status_code == 404
    assert fresh_client.get("/api/reports/" + identifier + "/html").status_code == 404
    assert fresh_client.get("/api/analyses").json()["items"] == []
