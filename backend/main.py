import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from sample_data.generate import manipulation_demo_inputs, verification_demo_inputs

from . import __version__
from .analysis_store import AnalysisStore
from .aircraft.adsb_loader import MAX_TRACK_BYTES, Receiver
from .core.audio_extractor import DEMUXERS, MAX_UPLOAD_BYTES
from .core.clock import AudioClock
from .core.environmental_events import MAX_EVENT_BYTES
from .engine import analyze
from .html_report import render_html_report
from .reports import display_spectrogram, waveform

ROOT = Path(__file__).resolve().parent.parent


def _copy(upload: UploadFile, target: Path, limit: int):
    if upload.size is not None and upload.size > limit:
        raise HTTPException(413, "An uploaded file exceeds its size limit.")
    total = 0
    with target.open("wb") as destination:
        while chunk := upload.file.read(1024 * 1024):
            total += len(chunk)
            if total > limit:
                raise HTTPException(413, "An uploaded file exceeds its size limit.")
            destination.write(chunk)


def create_app(database: Path | None = None, *, serve_frontend: bool = True) -> FastAPI:
    database = database if database is not None else Path(
        os.environ.get("DOPPLERTRACE_DB", ROOT / ".dopplertrace" / "reports.sqlite3")
    )
    store = AnalysisStore(database)
    capacity = BoundedSemaphore(1)
    app = FastAPI(title="DopplerTrace", version=__version__)

    @app.middleware("http")
    async def limit_upload(request, call_next):
        if request.method == "POST" and request.url.path == "/api/analyses":
            length = request.headers.get("content-length")
            if length and (not length.isascii() or not length.isdigit() or len(length) > 10
                           or int(length) > 2 * MAX_UPLOAD_BYTES + MAX_TRACK_BYTES + MAX_EVENT_BYTES + 1024 * 1024):
                return Response('{"detail":"Upload exceeds the request size limit."}', 413,
                                media_type="application/json")
        result = await call_next(request)
        if request.url.path.startswith("/api/"):
            result.headers["Cache-Control"] = "no-store"
        return result

    def response(analysis, *, demo_scenario=None, case_label=None):
        report = analysis.report
        if demo_scenario:
            report["input_context"] = "synthetic_demo"
            report["demo_scenario"] = demo_scenario
        plots = {"waveform": waveform(analysis), "spectrogram": display_spectrogram(analysis)}
        label = (" ".join(case_label.split()) or None) if case_label else None
        return store.save(report, plots, label)

    def saved_analysis(analysis_id: UUID, *, include_plots=True):
        record = store.get(str(analysis_id), include_plots=include_plots)
        if record is None:
            raise HTTPException(404, "Analysis not found.")
        return record

    @app.get("/api/health")
    def health():
        return {"status": "ready", "version": __version__}

    @app.get("/api/analyses")
    def list_analyses(limit: int = Query(default=20, ge=1, le=50),
                      before: int | None = Query(default=None, ge=1, le=2**63 - 1)):
        return store.list_page(limit, before)

    @app.post("/api/analyses", status_code=201)
    def create_analysis(
        media: UploadFile = File(),
        authorized: bool = Form(),
        flight_tracks: UploadFile | None = File(default=None),
        receiver_json: str | None = Form(default=None),
        event_log: UploadFile | None = File(default=None),
        event_clock_json: str | None = Form(default=None),
        reference_media: UploadFile | None = File(default=None),
        reference_offset_s: float = Form(default=0.0),
        case_label: str | None = Form(default=None, max_length=80),
    ):
        if not authorized:
            raise HTTPException(400, "Confirm you are authorized to analyze the recording.")
        suffix = Path(media.filename or "").suffix.lower()
        if suffix not in DEMUXERS:
            raise HTTPException(415, "Choose an MP4, MOV, WAV, or MP3 file.")
        if bool(flight_tracks) != bool(receiver_json):
            raise HTTPException(400, "Supply the flight-track CSV and all receiver details together.")
        if (event_log and not (event_clock_json or receiver_json)) or (event_clock_json and not event_log):
            raise HTTPException(400, "Supply the event log with its recording clock.")
        reference_suffix = Path(reference_media.filename or "").suffix.lower() if reference_media else None
        if reference_media is not None and reference_suffix not in DEMUXERS:
            raise HTTPException(415, "Choose an MP4, MOV, WAV, or MP3 reference.")
        if reference_media is None and reference_offset_s:
            raise HTTPException(400, "Supply a reference recording to use a reference offset.")
        if not capacity.acquire(blocking=False):
            raise HTTPException(429, "An analysis is already running. Try again in a moment.")
        try:
            with TemporaryDirectory(prefix="dopplertrace-") as directory:
                recording, csv_path = Path(directory) / f"recording{suffix}", None
                receiver, event_path, event_clock = None, None, None
                _copy(media, recording, MAX_UPLOAD_BYTES)
                reference = None
                if reference_media is not None:
                    reference = Path(directory) / f"reference{reference_suffix}"
                    _copy(reference_media, reference, MAX_UPLOAD_BYTES)
                if flight_tracks is not None:
                    csv_path = Path(directory) / "tracks.csv"
                    _copy(flight_tracks, csv_path, MAX_TRACK_BYTES)
                    receiver = Receiver(**json.loads(receiver_json))
                if event_log is not None:
                    event_path = Path(directory) / "events.csv"
                    _copy(event_log, event_path, MAX_EVENT_BYTES)
                    if event_clock_json:
                        event_clock = AudioClock(**json.loads(event_clock_json))
                analysis = analyze(recording, flight_csv=csv_path, receiver=receiver,
                                   event_csv=event_path, event_clock=event_clock,
                                   reference=reference, reference_offset_s=reference_offset_s)
                return response(analysis, case_label=case_label)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            capacity.release()

    @app.post("/api/demo", status_code=201)
    def demo(scenario: Literal["verification", "manipulation"] = "verification"):
        if not capacity.acquire(blocking=False):
            raise HTTPException(429, "An analysis is already running. Try again in a moment.")
        try:
            with TemporaryDirectory(prefix="dopplertrace-demo-") as directory:
                if scenario == "verification":
                    recording, tracks, receiver, events = verification_demo_inputs(Path(directory))
                    analysis = analyze(recording, flight_csv=tracks, receiver=Receiver(**receiver), event_csv=events)
                else:
                    recording, reference = manipulation_demo_inputs(Path(directory))
                    analysis = analyze(recording, reference=reference)
                return response(analysis, demo_scenario=scenario)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            capacity.release()

    @app.get("/api/reports/{analysis_id}")
    def download(analysis_id: UUID):
        record = saved_analysis(analysis_id, include_plots=False)
        return Response(record.body, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="dopplertrace-{analysis_id}.json"',
        })

    @app.get("/api/reports/{analysis_id}/html")
    def download_html(analysis_id: UUID):
        record = saved_analysis(analysis_id).response()
        return Response(render_html_report(record), media_type="text/html", headers={
            "Content-Disposition": f'attachment; filename="dopplertrace-{analysis_id}.html"',
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/analyses/{analysis_id}")
    def open_analysis(analysis_id: UUID):
        return saved_analysis(analysis_id).response()

    @app.delete("/api/analyses/{analysis_id}", status_code=204)
    def delete_analysis(analysis_id: UUID):
        if not store.delete(str(analysis_id)):
            raise HTTPException(404, "Analysis not found.")
        return Response(status_code=204)

    dist = ROOT / "frontend" / "dist"
    if serve_frontend and (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
