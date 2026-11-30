import json
import shutil

from fastapi.testclient import TestClient
import pytest

from backend.main import create_app
from sample_data.generate import demo_inputs, manipulation_demo_inputs, verification_demo_inputs


def test_analysis_upload_and_download(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    recording, _, _ = demo_inputs(tmp_path / "generated")
    db = tmp_path / "reports.sqlite3"
    client = TestClient(create_app(db, serve_frontend=False))
    audio = recording.read_bytes()
    assert client.get("/api/health").json()["status"] == "ready"
    rejected = client.post("/api/analyses", files={"media": (recording.name, audio)}, data={"authorized": "false"})
    assert rejected.status_code == 400 and not db.exists()
    response = client.post(
        "/api/analyses", files={"media": (recording.name, audio, "audio/wav")}, data={"authorized": "true"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["report"]["flight_verification"]["status"] == "not_supplied"
    assert body["waveform"]["min_fs"] and body["spectrogram"]["dbfs"]
    download = TestClient(create_app(db, serve_frontend=False)).get("/api/reports/" + body["id"])
    assert download.status_code == 200
    assert download.headers["cache-control"] == "no-store"
    assert download.headers["Content-Disposition"].startswith("attachment")
    assert download.json() == body["report"]
    synthetic = client.post("/api/demo")
    assert synthetic.status_code == 201, synthetic.text
    assert synthetic.json()["report"]["input_context"] == "synthetic_demo"
    assert synthetic.json()["report"]["flight_verification"]["consistent_shapes"] >= 1
    assert synthetic.json()["report"]["event_verification"]["status"] == "timing_agreement_found"


def test_reference_uploads_share_the_recording_clock(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    recording, tracks, receiver, events = verification_demo_inputs(tmp_path / "generated")
    client = TestClient(create_app(tmp_path / "reports.sqlite3", serve_frontend=False))
    files = {"media": (recording.name, recording.read_bytes()), "event_log": (events.name, events.read_bytes())}
    response = client.post("/api/analyses", files=files, data={"authorized": "true"})
    assert response.status_code == 400
    only_events = client.post("/api/analyses", files=files, data={
        "authorized": "true", "event_clock_json": json.dumps({"audio_start_utc": receiver["audio_start_utc"]}),
    })
    assert only_events.status_code == 201, only_events.text
    assert only_events.json()["report"]["flight_verification"]["status"] == "not_supplied"
    assert only_events.json()["report"]["event_verification"]["status"] == "timing_agreement_found"
    files["flight_tracks"] = (tracks.name, tracks.read_bytes())
    combined = client.post("/api/analyses", files=files, data={
        "authorized": "true", "receiver_json": json.dumps(receiver),
    })
    assert combined.status_code == 201, combined.text
    record = combined.json()
    assert record["report"]["flight_verification"]["input_format"] == "opensky_state_vectors_data4"
    assert record["report"]["event_verification"]["outcome_counts"] == {"timing_consistent": 2}
    assert client.get("/api/reports/" + record["id"]).json() == record["report"]


def test_audio_reference_upload_and_manipulation_demo(tmp_path):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    target, reference = manipulation_demo_inputs(tmp_path / "controls")
    client = TestClient(create_app(tmp_path / "reports.sqlite3", serve_frontend=False))
    files = {"media": (target.name, target.read_bytes())}
    incomplete = client.post("/api/analyses", files=files, data={"authorized": "true", "reference_offset_s": "1"})
    assert incomplete.status_code == 400
    files["reference_media"] = (reference.name, reference.read_bytes())
    response = client.post("/api/analyses", files=files, data={"authorized": "true", "reference_offset_s": ".02"})
    assert response.status_code == 201, response.text
    record = response.json()
    assert record["report"]["reference_comparison"]["status"] == "differences_found"
    assert record["report"]["reference_comparison"]["aligned_offset_s"] == 0
    assert client.get("/api/reports/" + record["id"]).json() == record["report"]
    demo = client.post("/api/demo?scenario=manipulation")
    assert demo.status_code == 201, demo.text
    assert demo.json()["report"]["demo_scenario"] == "manipulation"
