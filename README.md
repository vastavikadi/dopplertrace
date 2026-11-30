# DopplerTrace

DopplerTrace is a local research prototype for acoustic forensics. It extracts audio from MP4, MOV, WAV, and MP3 recordings, measures sustained tones and broadband onsets, and fits Doppler-like motion. It compares acoustic evidence with historical flight tracks and independent environmental logs. It also flags background changes, repeated audio, and differences against an optional trusted version of the same recording.

The report keeps the authenticity assessment **inconclusive**. The current evidence checks cover audio, plus container timing for video. Visual analysis, semantic source identification, and measured deepfake or manipulation detection accuracy require further work.

## Run the analyzer

Use Python 3.13, plus FFmpeg and ffprobe on PATH. The window, frequency band, and detector settings are recorded in each report.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe dopplertrace_analyzer.py recording.mp4 --out results/recording
```

On Linux or macOS use `.venv/bin/python` in place of `./.venv/Scripts/python.exe`.

The CLI saves `waveform.png`, `spectrogram.png`, `doppler.png`, and `report.json`. Add `--extract-audio` to also save the selected stream as a native-rate, multichannel float WAV. The source file remains the evidentiary original. Use `--stream` for an ffprobe stream index and `--channel` for a zero-based audio channel. The default analyzes channel zero of the first audio stream. Inputs are capped at 250 MiB and five minutes of decoded audio.

### Run the synthetic control

```powershell
./.venv/Scripts/python.exe -m sample_data.generate
./.venv/Scripts/python.exe dopplertrace_analyzer.py sample_data/generated/synthetic_verification.wav --out results/synthetic-check --flight-csv sample_data/generated/synthetic_opensky.csv --receiver sample_data/generated/synthetic_receiver.json --event-csv sample_data/generated/synthetic_event_log.csv
```

The flyby control has a 560 Hz source tone, an 86 m/s source speed, and a 440 m closest range. The combined control adds broadband pulses with logged arrivals at 3.20 and 11.60 s and an unlogged pulse at 6.40 s. The simulated OpenSky export uses position fixes every two seconds. The generator also writes a stationary tone, a linear chirp, silence, a known background splice, and ground truth. These controls test the implementation under known conditions.

## Run the web app

Install Node.js 22.12+ and npm. Build the frontend from the repository root and start FastAPI on loopback.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
./.venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [DopplerTrace](http://127.0.0.1:8000). Upload an authorized recording, optionally give it a case label, or run a synthetic demo. Expand **Physical-world references** to add a flight CSV or event log. Trajectories show the observed ridges and flight predictions. Select **Inspect interval**, **Inspect trajectory**, or **Inspect arrival window** beside evidence to zoom the relevant chart.

**History** reopens saved analyses and their interactive charts after a reload. Older, JSON-only analyses retain the evidence in their reports and can still be exported. The assessment panel downloads JSON for reproducibility and a self-contained HTML report for offline review or printing. A saved analysis can be removed from History after confirmation. Use `npm.cmd --prefix frontend run dev` for frontend development with the same backend. On Linux or macOS use `npm`.

The API can also run independently of React. Its endpoints are documented at [FastAPI docs](http://127.0.0.1:8000/docs).

## Inspect possible audio edits

The waveform highlights background steps, detected repetitions, and sustained differences against a trusted reference. Select **Manipulation demo** in the dashboard for a controlled copy-and-replace example. Expand **Audio reference** to compare against an independently preserved version of the same take. The **Reference** chart shows correlation by half-second window when the engine can align the recordings.

```powershell
./.venv/Scripts/python.exe -m sample_data.generate
./.venv/Scripts/python.exe dopplertrace_analyzer.py sample_data/generated/synthetic_replacement.wav --reference sample_data/generated/synthetic_reference.wav --out results/manipulation-check
```

Use `--reference-offset-s` to declare where the first decoded reference sample falls on the analyzed recording's timeline. Use 0 for starts that coincide. Enter 1.2 when the first reference sample corresponds to 1.2 seconds into the analyzed audio. Use a negative offset when the reference starts earlier. The engine makes a limited alignment adjustment when distinctive shared audio supports it. Each input supports the same formats, size limits, and duration limits. The analyzer uses the first audio stream and channel of the reference.

The synthetic demo replaces 9.37–12.87 s with audio copied from earlier in the same recording. Reports retain relative intervals, scores, and hashes for review. Sound identity, intentional manipulation, and general deepfake detection accuracy remain unresolved.

## Supply historical flight tracks

Provide a UTF-8 CSV with one row per aircraft position. DopplerTrace detects either OpenSky historical state vectors or normalized positions by their headers.

For an authorized OpenSky Trino export, use the following fields from `state_vectors_data4`. Follow OpenSky's partition and time-filter guidance and request only the geographic area and recording window you are authorized to analyze. Include a margin before the recording to account for sound propagation. The app reads the export locally. [OpenSky historical data and query guidance](https://openskynetwork.github.io/opensky-api/trino.html)

```csv
time,icao24,lat,lon,geoaltitude,lastposupdate,onground
```

For other sources, use normalized positions.

```csv
flight_id,timestamp_utc_s,latitude,longitude,altitude_m
```

- **flight_id** groups positions for a single continuous flight. Provide at least four distinct timestamps per flight.
- **timestamp_utc_s** is the position time in Unix seconds, including fractional seconds if available. Include time before the recording to cover propagation delay.
- **latitude and longitude** are WGS84 decimal degrees. **altitude_m** is ellipsoidal height in metres. Convert orthometric heights to the same reference and account for provider altitude uncertainty before use.

For the CLI, pass the CSV with `--flight-csv` and a JSON file with `--receiver`. Use the timestamp of the **first decoded audio sample**, including an explicit offset. Supply the measured clock uncertainty in seconds when available. The value defaults to zero for a nominal-clock comparison. Container creation dates and arbitrary timeline offsets do not establish this clock.

```json
{
  "latitude": 0,
  "longitude": 0,
  "altitude_m": 0,
  "audio_start_utc": "2025-01-01T00:00:00Z",
  "clock_uncertainty_s": 0.25
}
```

Track and receiver coordinates stay fixed. When a clock uncertainty is supplied, the report records comparisons at the nominal clock, the endpoints, and their midpoints. A consistent shape found only at some sampled offsets is clock-sensitive. Acquire flight data independently and document the provider and altitude reference you used.

## Supply an environmental event log

Use an independent observer or sensor log for abrupt audible events, such as a bell, train horn, vehicle horn, industrial signal, or impact. Convert the source time to the expected **arrival at the recorder**. Include uncertainty from the external clock and from any propagation estimate in `uncertainty_s`.

```csv
event_id,event_type,arrival_utc_s,uncertainty_s
example-1,bell,1735689603.20,0.06
```

Event IDs must be unique. `event_type` accepts `train_horn`, `vehicle_horn`, `bell`, `industrial_signal`, `impact`, or `other`. `arrival_utc_s` is Unix time in seconds. The result measures timing agreement and records ambiguous or missing observations. Event labels come from the log.

With flight tracks, add `--event-csv` and reuse `--receiver` for the clock. For event-only work, use a JSON file containing only `audio_start_utc` and optional `clock_uncertainty_s`. Receiver coordinates are unnecessary for event-only work.

```powershell
./.venv/Scripts/python.exe dopplertrace_analyzer.py sample_data/generated/synthetic_events.wav --out results/event-check --event-csv sample_data/generated/synthetic_event_log.csv --event-clock sample_data/generated/synthetic_clock.json
```

## Privacy and retention

Analyze recordings you have authorization to use. The web app temporarily stages uploads during analysis. JSON reports, compressed waveform and spectrogram data, and optional case labels are retained in `.dopplertrace/reports.sqlite3`. Set `DOPPLERTRACE_DB` to use a different local database path. Save time refers to workbench activity. Exported reports include source hashes, normalized stream metadata, curves, and relative timings. They omit source filenames, case labels, container tags, receiver coordinates, absolute recording timestamps, and raw flight and event identifiers. Reference recordings and supporting files stay local. Keep reports private when their derived evidence may be sensitive.

The API assumes a trusted local user. Before making the API accessible to other users, give it authentication, transport encryption, and an access-controlled report store.

## Tests and methods

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
./.venv/Scripts/python.exe -m pytest -q backend/tests
```

The independent Python entry point is `backend.engine.analyze`. The CLI and FastAPI app use the same engine. See [methods and validation](documentation/methods.md) for the model, report semantics, and benchmark protocol.

The [Milestone 5 public-data benchmark](documentation/benchmark.md) records measured results, limitations, and commands to reproduce evaluation on the pinned public datasets.
