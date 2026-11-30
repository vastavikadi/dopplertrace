import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AudioLines,
  ChevronDown,
  CircleAlert,
  Download,
  FileAudio,
  FileText,
  FlaskConical,
  FolderOpen,
  GitCompareArrows,
  Headphones,
  Radar,
  ShieldCheck,
  UploadCloud,
  Waves,
} from "lucide-react";
import { SignalChart } from "./charts";
import { History, SavedAnalysisPage, useRoute } from "./history";
import "./style.css";

const accepted = /\.(mp4|mov|wav|mp3)$/i;
const uploadBytes = 250 * 1024 * 1024;
const tabs = [
  ["Spectrogram", Activity],
  ["Waveform", AudioLines],
  ["Trajectories", Radar],
];
const flightLabels = {
  not_supplied: "Flight data needed",
  insufficient_coverage_or_candidates: "Insufficient coverage or candidates",
  consistent_shape_found: "Consistent shape found",
  clock_sensitive_shape: "Agreement depends on recording clock",
  no_consistent_shape_found: "No consistent shape found",
};
const shapeLabels = {
  consistent: "Consistent trajectory",
  clock_sensitive: "Clock-sensitive",
  shape_mismatch: "Shape mismatch",
  insufficient_coverage: "Coverage varies with clock offset",
};
const eventLabels = {
  not_supplied: "Event log needed",
  timing_agreement_found: "Timing agreement found",
  ambiguous_overlap: "Ambiguous overlap",
  no_matching_onset: "No matching onset observed",
  insufficient_coverage_or_precision: "Insufficient coverage or precision",
  timing_consistent: "Timing consistent",
  no_onset_observed: "No onset observed",
  insufficient_coverage: "Insufficient coverage",
  window_too_wide: "Timing window too wide",
};
const eventNames = {
  train_horn: "Train horn",
  vehicle_horn: "Vehicle horn",
  bell: "Bell",
  industrial_signal: "Industrial signal",
  impact: "Impact",
  other: "Other logged sound",
};
const referenceLabels = {
  not_supplied: "Reference needed",
  insufficient_overlap: "Insufficient overlap",
  no_shared_anchor: "No reliable shared alignment",
  ambiguous_alignment: "Ambiguous alignment",
  differences_found: "Sustained differences found",
  no_sustained_differences: "No sustained differences found",
};
const assessmentLabels = {
  insufficient_evidence: "Insufficient evidence",
  review_indicators: "Review indicators",
  not_applicable: "Audio-only recording",
};
const motionLabels = {
  tonal_only: "Tonal ridge",
  descending_tone: "Descending tone",
  doppler_like: "Doppler-like motion",
};
const descriptions = {
  Spectrogram: [
    "Time–frequency view",
    "Short-time Fourier transform · amplitude in dBFS",
  ],
  Waveform: [
    "Decoded waveform",
    "Minimum and maximum amplitude · full-scale units",
  ],
  Trajectories: [
    "Tonal frequency trajectories",
    "Observed ridges, Doppler fits and supplied flight curves",
  ],
  Reference: [
    "Aligned audio comparison",
    "Waveform correlation per 0.5 s window · values from −1 to 1",
  ],
};
const observationLabels = {
  ambient_spectral_transition: "Background spectral transition",
  audio_video_stream_start_offset: "Audio–video start offset",
  audio_video_stream_end_offset: "Audio–video end offset",
  background_level_step: "Background level step",
  repeated_audio_segment: "Repeated audio region",
  reference_audio_divergence: "Low similarity to the reference",
  reference_residual_increase: "Elevated residual against the reference",
};

function humanSize(bytes) {
  return bytes < 1024 ** 2
    ? (bytes / 1024).toFixed(1) + " KiB"
    : (bytes / 1024 ** 2).toFixed(1) + " MiB";
}

async function requestAnalysis(url, body) {
  const response = await fetch(url, { method: "POST", body });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(
      typeof payload.detail === "string"
        ? payload.detail
        : "Check the recording and input details.",
    );
  }
  return payload;
}

function UploadPanel({ busy, onStart }) {
  const input = useRef();
  const [file, setFile] = useState(null);
  const [authorized, setAuthorized] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [flightEnabled, setFlightEnabled] = useState(false);
  const [eventsEnabled, setEventsEnabled] = useState(false);
  const [referenceEnabled, setReferenceEnabled] = useState(false);

  function select(candidate) {
    if (!candidate) return;
    setAuthorized(false);
    setFile(null);
    if (!accepted.test(candidate.name))
      return setError("Choose an MP4, MOV, WAV, or MP3 recording.");
    if (candidate.size === 0 || candidate.size > uploadBytes)
      return setError("Choose a file between 1 byte and 250 MiB.");
    setError("");
    setFile(candidate);
  }

  function submit(event) {
    event.preventDefault();
    if (!file || !authorized || busy) return;
    const fields = new FormData(event.currentTarget);
    const body = new FormData();
    body.append("media", file);
    body.append("authorized", "true");
    const caseLabel = fields.get("case_label").trim();
    if (caseLabel) body.append("case_label", caseLabel);
    const clock = {
      audio_start_utc: fields.get("clock")?.trim(),
      clock_uncertainty_s: Number(fields.get("clock_uncertainty")),
    };
    if (flightEnabled) {
      body.append("flight_tracks", fields.get("flight"));
      body.append(
        "receiver_json",
        JSON.stringify({
          latitude: Number(fields.get("latitude")),
          longitude: Number(fields.get("longitude")),
          altitude_m: Number(fields.get("altitude")),
          ...clock,
        }),
      );
    }
    if (eventsEnabled) {
      body.append("event_log", fields.get("events"));
      if (!flightEnabled)
        body.append("event_clock_json", JSON.stringify(clock));
    }
    if (referenceEnabled) {
      const reference = fields.get("reference");
      if (
        !accepted.test(reference.name) ||
        reference.size === 0 ||
        reference.size > uploadBytes
      ) {
        return setError(
          "Choose an MP4, MOV, WAV, or MP3 reference between 1 byte and 250 MiB.",
        );
      }
      body.append("reference_media", reference);
      body.append("reference_offset_s", fields.get("reference_offset"));
    }
    setError("");
    onStart("/api/analyses", body, file.name);
  }

  return (
    <section className="panel upload-panel" aria-labelledby="upload-title">
      <div className="card-heading">
        <span className="icon-box">
          <UploadCloud size={19} />
        </span>
        <div>
          <h2 id="upload-title">Upload a recording</h2>
          <p>Start a local acoustic analysis</p>
        </div>
      </div>
      <form
        onSubmit={submit}
        onInvalidCapture={(event) => {
          const options = event.target.closest("details");
          if (options) options.open = true;
        }}
      >
        <input
          type="file"
          ref={input}
          aria-label="Select recording"
          hidden
          accept=".mp4,.mov,.wav,.mp3"
          onChange={(event) => {
            select(event.target.files[0]);
            event.target.value = "";
          }}
        />
        <button
          type="button"
          className={"drop-zone" + (dragging ? " dragging" : "")}
          disabled={busy}
          onClick={() => input.current.click()}
          onDragOver={(event) => {
            event.preventDefault();
            if (!busy) setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (!busy) select(event.dataTransfer.files[0]);
          }}
        >
          <span className="drop-icon">
            {file ? <FileAudio size={22} /> : <UploadCloud size={23} />}
          </span>
          <strong>{file?.name || "Drop your recording here"}</strong>
          <span>
            {file
              ? humanSize(file.size) + " · Select a different file"
              : "or browse files"}
          </span>
        </button>
        <p className="formats">
          <span>MP4 · MOV · WAV · MP3</span>
          <span>250 MiB · 5 min</span>
        </p>
        <label className="case-field">
          Case label <span>Optional</span>
          <input name="case_label" maxLength={80} autoComplete="off" placeholder="Enter a case ID or label" />
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={authorized}
            disabled={busy}
            onChange={(event) => setAuthorized(event.target.checked)}
          />
          <span>
            {referenceEnabled
              ? "I’m authorized to analyze both recordings."
              : "I’m authorized to analyze this recording."}
          </span>
        </label>
        <details className="verification-settings">
          <summary>
            <Radar size={17} />
            <span>Physical-world references</span>
            <ChevronDown size={16} />
          </summary>
          <label className="check">
            <input
              type="checkbox"
              checked={flightEnabled}
              disabled={busy}
              onChange={(event) => setFlightEnabled(event.target.checked)}
            />
            <span>Compare historical flight tracks</span>
          </label>
          {flightEnabled && (
            <div
              className="field-grid"
              role="group"
              aria-label="Flight comparison inputs"
            >
              <label className="full">
                Flight CSV (OpenSky or normalized)
                <input
                  type="file"
                  name="flight"
                  accept=".csv,text/csv"
                  required
                />
              </label>
              <label>
                Latitude
                <input
                  name="latitude"
                  type="number"
                  step="any"
                  min="-90"
                  max="90"
                  required
                />
              </label>
              <label>
                Longitude
                <input
                  name="longitude"
                  type="number"
                  step="any"
                  min="-180"
                  max="180"
                  required
                />
              </label>
              <label className="full">
                Receiver ellipsoidal altitude (m)
                <input type="number" name="altitude" step="any" required />
              </label>
            </div>
          )}
          <label className="check">
            <input
              type="checkbox"
              checked={eventsEnabled}
              disabled={busy}
              onChange={(event) => setEventsEnabled(event.target.checked)}
            />
            <span>Compare independently logged sounds</span>
          </label>
          {eventsEnabled && (
            <div
              className="field-grid"
              role="group"
              aria-label="Event timing inputs"
            >
              <label className="full">
                Event-log CSV
                <input
                  type="file"
                  name="events"
                  accept=".csv,text/csv"
                  required
                />
              </label>
              <p className="field-help full">
                Use expected arrival times at the recorder, including
                propagation delay.
              </p>
            </div>
          )}
          {(flightEnabled || eventsEnabled) && (
            <div
              className="field-grid"
              role="group"
              aria-label="Shared recording clock"
            >
              <label className="full">
                First audio sample time (ISO 8601)
                <input
                  name="clock"
                  placeholder="2025-01-01T12:00:00Z"
                  required
                />
              </label>
              <label className="full">
                Recording clock uncertainty (± seconds)
                <input
                  type="number"
                  name="clock_uncertainty"
                  defaultValue="0"
                  min="0"
                  max="10"
                  step="any"
                  required
                />
              </label>
            </div>
          )}
        </details>
        <details className="verification-settings">
          <summary>
            <GitCompareArrows size={17} />
            <span>Audio reference</span>
            <ChevronDown size={16} />
          </summary>
          <label className="check">
            <input
              type="checkbox"
              checked={referenceEnabled}
              disabled={busy}
              onChange={(event) => setReferenceEnabled(event.target.checked)}
            />
            <span>Compare a trusted version of this recording</span>
          </label>
          {referenceEnabled && (
            <div className="field-grid">
              <label className="full">
                Reference recording
                <input
                  type="file"
                  name="reference"
                  accept=".mp4,.mov,.wav,.mp3"
                  required
                />
              </label>
              <label className="full">
                Reference start on analyzed timeline (s)
                <input
                  type="number"
                  name="reference_offset"
                  defaultValue="0"
                  min="-300"
                  max="300"
                  step="any"
                  required
                />
              </label>
              <p className="field-help full">
                Use 0 for the same start. Enter a positive offset if the
                reference starts later.
              </p>
            </div>
          )}
        </details>
        {error && (
          <div className="inline-error" role="alert">
            {error}
          </div>
        )}
        <button
          type="submit"
          className="primary"
          disabled={!file || !authorized || busy}
        >
          <Activity size={17} />
          {busy ? "Analyzing recording…" : "Analyze recording"}
        </button>
      </form>
      <div className="privacy">
        <ShieldCheck size={16} />
        <span>
          Media is discarded after processing. Reports and chart data are saved locally.
        </span>
      </div>
    </section>
  );
}

function SignalPanel({ record, busy, focus, inHistory }) {
  const [mode, setMode] = useState(() => record && !record.spectrogram ? "Trajectories" : "Spectrogram");
  const [selected, setSelected] = useState("");
  const [range, setRange] = useState(null);
  const section = useRef(null);
  const heading = useRef(null);
  const [title, description] = descriptions[mode];
  const views = tabs.filter(([name]) => !record || name === "Trajectories" || record[name.toLowerCase()]);
  if (record?.report.reference_comparison?.windows?.length) views.push(["Reference", GitCompareArrows]);
  useEffect(() => {
    if (!record || inHistory) return;
    heading.current.focus({ preventScroll: true });
    section.current.scrollIntoView({ block: "nearest" });
  }, [record, inHistory]);
  useEffect(() => {
    if (!focus) return;
    setMode(focus.mode);
    setSelected(focus.candidate || "");
    setRange(focus.range);
    heading.current.focus({ preventScroll: true });
    section.current.scrollIntoView({ block: "nearest" });
  }, [focus]);
  return (
    <section
      className="panel signal-panel"
      ref={section}
      aria-labelledby="signal-title"
    >
      <div className="signal-heading">
        <div className="card-heading">
          <span className="icon-box">
            <Waves size={19} />
          </span>
          <div>
            <h2 id="signal-title" ref={heading} tabIndex={-1}>
              Signal explorer
            </h2>
            <p>
              {record
                ? (busy ? "Previous result · " : "") + record.label
                : "Inspect acoustic evidence"}
            </p>
          </div>
        </div>
        <div className="segmented" aria-label="Signal view">
          {views.map(([name, Icon]) => (
            <button
              key={name}
              type="button"
              aria-pressed={name === mode}
              onClick={() => { setMode(name); setRange(null); }}
            >
              <Icon size={15} />
              <span>{name}</span>
            </button>
          ))}
        </div>
      </div>
      <div className="chart-heading">
        <div>
          <h3>{title}</h3>
          <p>{description}</p>
          {mode === "Waveform" &&
            record?.report.event_verification?.event_log_sha256 && (
              <p>
                Shaded windows show expected arrivals. Dashed lines show
                detected onsets.
              </p>
            )}
          {(mode === "Waveform" || mode === "Reference") &&
            record?.report.observations.some(
              (item) => item.review_interval_s,
            ) && <p>Pink bands mark review intervals.</p>}
          {mode === "Waveform" &&
            record?.report.observations.some(
              (item) => item.matching_interval_s,
            ) && <p>Blue bands mark matching audio.</p>}
          {range && <p>Viewing {range[0].toFixed(2)}–{range[1].toFixed(2)} s</p>}
        </div>
        <div className="chart-controls">
          {range && <button type="button" className="secondary small" onClick={() => setRange(null)}>Full recording</button>}
        {record && mode === "Trajectories" && (
          <label className="filter">
            <span className="visually-hidden">Filter trajectory</span>
            <select
              value={selected}
              onChange={(event) => setSelected(event.target.value)}
            >
              <option value="">All candidates</option>
              {record.report.candidates.map((candidate) => (
                <option key={candidate.id}>{candidate.id}</option>
              ))}
            </select>
            <ChevronDown size={15} />
          </label>
        )}
        </div>
      </div>
      {record ? (
        <SignalChart mode={mode} record={record} selected={selected} timeRange={range} />
      ) : (
        <div className="chart-area waiting">
          <div className="empty-chart">
            <span className="empty-icon">
              <Activity size={27} />
            </span>
            <strong>
              {busy ? "Analyzing signal" : "Awaiting a recording"}
            </strong>
            <span>
              {busy
                ? "Extracting audio and tracking frequency patterns."
                : "Upload a file or run the synthetic demo."}
            </span>
          </div>
          <span className="axis-label axis-y">
            {mode === "Waveform" ? "AMPLITUDE (FS)" : "FREQUENCY (HZ)"}
          </span>
          <span className="axis-label axis-x">TIME (S)</span>
        </div>
      )}
      <div className="signal-footer">
        <span role="status">
          <i className={record && !busy ? "status-dot live" : "status-dot"} />
          {busy
            ? "Analysis running"
            : record
              ? "Analysis complete"
              : "No recording loaded"}
        </span>
        {record?.report.input_context === "synthetic_demo" && (
          <span className="synthetic">
            <FlaskConical size={14} />
            Synthetic demo
          </span>
        )}
        {record && (
          <span className="mono">
            {record.report.signal.duration_s.toFixed(2)} s ·{" "}
            {(record.report.settings.sample_rate / 1000).toFixed(1)} kHz
          </span>
        )}
      </div>
    </section>
  );
}

function ReportPanels({ record, onInspect, inHistory }) {
  const report = record?.report;
  const events = report?.event_verification;
  const flight = report?.flight_verification;
  const reference = report?.reference_comparison;
  const stats = report && [
    ["Tonal candidates", report.candidate_counts.reported],
    ["Doppler-like tracks", report.candidate_counts.doppler_like],
    ["Broadband onsets", events?.onsets.length ?? 0],
    ["Review indicators", report.observations.length],
  ];
  return (
    <>
      <section className="panel assessment" aria-labelledby="report-title">
        <div className="report-heading">
          <div className="card-heading">
            <span className="icon-box">
              <FileText size={19} />
            </span>
            <div>
              <h2 id="report-title">Forensic assessment</h2>
              <p>
                {report
                  ? "Evidence and uncertainty"
                  : "Evidence appears after analysis"}
              </p>
            </div>
          </div>
          {record && (
            <div className="report-actions" aria-label="Report downloads">
              <a className="secondary" href={"/api/reports/" + record.id + "/html"}><Download size={16} />Download HTML</a>
              <a className="secondary" href={"/api/reports/" + record.id}><Download size={16} />Download JSON</a>
            </div>
          )}
        </div>
        {report ? (
          <>
            <p className="assessment-state">
              <CircleAlert size={16} /> Inconclusive authenticity assessment
            </p>
            <div className="assess-grid">
              <div>
                <span>Audio manipulation</span>
                <strong>
                  {assessmentLabels[report.assessment.audio_manipulation]}
                </strong>
              </div>
              <div>
                <span>Audio–video consistency</span>
                <strong>
                  {assessmentLabels[report.assessment.audio_video_consistency]}
                </strong>
              </div>
              <div>
                <span>Flight comparison</span>
                <strong>{flightLabels[flight.status]}</strong>
              </div>
              <div>
                <span>Environmental event timing</span>
                <strong>{eventLabels[events?.status ?? "not_supplied"]}</strong>
              </div>
            </div>
            {!inHistory && <a className="open-saved" href={"#/history/" + record.id}>
              <FolderOpen size={16} />Open saved analysis
            </a>}
          </>
        ) : (
          <p className="assessment-state empty-state">
            <CircleAlert size={16} /> No assessment yet
          </p>
        )}
      </section>
      {report && (
        <section className="panel evidence" aria-labelledby="evidence-title">
          <div className="card-heading">
            <span className="icon-box">
              <Headphones size={19} />
            </span>
            <div>
              <h2 id="evidence-title">Evidence details</h2>
              <p>Measured observations and model comparisons</p>
            </div>
          </div>
          <div className="stats">
            {stats.map(([label, value]) => (
              <div key={label}>
                <strong>{value}</strong>
                <span>{label}</span>
              </div>
            ))}
          </div>
          {reference && reference.status !== "not_supplied" && (
            <details className="candidate limitations" open>
              <summary>
                <span>Audio reference comparison</span>
                <strong className="reference-status">
                  {referenceLabels[reference.status]}
                </strong>
                <ChevronDown size={15} />
              </summary>
              <div className="reference-details">
                <p>
                  Declared start offset {reference.declared_offset_s.toFixed(3)}{" "}
                  s · Nominal overlap {reference.nominal_overlap_s.toFixed(2)} s
                </p>
                {reference.aligned_offset_s != null && (
                  <p>
                    Aligned offset {reference.aligned_offset_s.toFixed(3)} s ·{" "}
                    {reference.anchors.length} supporting windows ·{" "}
                    {reference.compared_overlap_s.toFixed(2)} s compared
                  </p>
                )}
              </div>
            </details>
          )}
          {flight.input_quality && (
            <details className="candidate limitations">
              <summary>
                <span>Flight input quality</span>
                <ChevronDown size={15} />
              </summary>
              <div className="reference-details">
                <p>
                  {flight.input_format === "opensky_state_vectors_data4"
                    ? "OpenSky historical state vectors"
                    : "Normalized WGS84 positions"}
                </p>
                <p>
                  {flight.input_quality.usable_position_samples} accepted
                  positions from {flight.input_quality.input_rows} rows
                </p>
                <p>
                  {flight.input_quality.stale_or_future_rows} stale or future ·{" "}
                  {flight.input_quality.invalid_rows} invalid ·{" "}
                  {flight.input_quality.ground_rows} on ground
                </p>
                <p>
                  {flight.distinct_consistent_tracks} distinct consistent tracks
                  · {flight.clock_sensitive_shapes} clock-sensitive comparisons
                </p>
              </div>
            </details>
          )}
          {report.candidates.map((candidate) => (
            <details key={candidate.id} className="candidate">
              <summary>
                <span className="candidate-id">{candidate.id}</span>
                <span>{motionLabels[candidate.motion.status]}</span>
                <span className="mono">
                  {candidate.median_frequency_hz.toFixed(1)} Hz
                </span>
                <ChevronDown size={15} />
              </summary>
              <div className="candidate-details">
                <p>
                  {candidate.start_s.toFixed(2)}–{candidate.end_s.toFixed(2)} s
                  · {candidate.median_level_dbfs.toFixed(1)} dBFS
                </p>
                <button type="button" className="text-action"
                  onClick={() => onInspect([candidate.start_s, candidate.end_s], "Trajectories", candidate.id)}>
                  <Radar size={14} />Inspect trajectory
                </button>
                {candidate.motion.flyby && (
                  <p>
                    Flyby fit RMSE {candidate.motion.flyby.rmse_hz.toFixed(2)}{" "}
                    Hz
                    {candidate.motion.status === "doppler_like" &&
                      " · Model speed " +
                        candidate.motion.flyby.source_speed_m_s.toFixed(1) +
                        " m/s"}
                  </p>
                )}
                {candidate.flight_comparisons.map((comparison) => (
                  <div
                    key={comparison.track_reference}
                    className="flight-result"
                  >
                    <p>
                      {comparison.track_reference} ·{" "}
                      {shapeLabels[comparison.status]}
                      {" · " + comparison.rmse_hz.toFixed(2) + " Hz RMSE"}
                    </p>
                    {comparison.clock_sensitivity?.length > 1 && (
                      <details>
                        <summary>Sampled clock offsets</summary>
                        <ul>
                          {comparison.clock_sensitivity.map((point) => (
                            <li key={point.offset_s}>
                              {point.offset_s > 0 ? "+" : ""}
                              {point.offset_s.toFixed(2)} s ·{" "}
                              {point.status === "consistent"
                                ? "Consistent"
                                : point.status === "shape_mismatch"
                                  ? "Shape mismatch"
                                  : "Insufficient coverage"}{" "}
                              · {(100 * point.coverage_fraction).toFixed(0)}%
                              coverage
                            </li>
                          ))}
                        </ul>
                      </details>
                    )}
                  </div>
                ))}
              </div>
            </details>
          ))}
          {events?.comparisons.length > 0 && (
            <details className="candidate limitations">
              <summary>
                <span>Logged environmental sounds</span>
                <ChevronDown size={15} />
              </summary>
              <div className="reference-details">
                {events.comparisons.map((entry) => (
                  <div className="event-row" key={entry.event_reference}>
                    <strong>
                      {entry.event_reference} · {eventNames[entry.event_type]}
                    </strong>
                    <span>{eventLabels[entry.status]}</span>
                    {entry.search_window_s && (
                      <p>
                        Expected arrival window{" "}
                        {entry.search_window_s[0].toFixed(2)}–
                        {entry.search_window_s[1].toFixed(2)} s
                      </p>
                    )}
                    {entry.candidate_onset_ids.length > 0 && (
                      <p>
                        Candidate onsets {entry.candidate_onset_ids.join(", ")}
                        {entry.onset_minus_expected_s != null &&
                          " · Timing residual " +
                            entry.onset_minus_expected_s.toFixed(3) +
                            " s"}
                      </p>
                    )}
                    {record.waveform && entry.search_window_s && (
                      <button type="button" className="text-action" onClick={() => onInspect(entry.search_window_s, "Waveform")}>
                        <AudioLines size={14} />Inspect arrival window
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </details>
          )}
          {report.observations.map((observation, index) => (
            <div className="observation" key={index}>
              <strong>
                {observationLabels[observation.kind]}
                {" · " +
                  (
                    observation.time_s ?? observation.audio_minus_video_s
                  ).toFixed(2) +
                  " s"}
              </strong>
              <p>{observation.interpretation}</p>
              {observation.review_interval_s && (
                <p>
                  Review window {observation.review_interval_s[0].toFixed(2)}–
                  {observation.review_interval_s[1].toFixed(2)} s
                  {observation.level_change_db != null &&
                    " · " +
                      observation.level_change_db.toFixed(1) +
                      " dB change"}
                </p>
              )}
              {observation.matching_interval_s && (
                <p>
                  Matching window{" "}
                  {observation.matching_interval_s[0].toFixed(2)}–
                  {observation.matching_interval_s[1].toFixed(2)} s
                  {" · seed correlation " +
                    observation.seed_waveform_correlation.toFixed(3)}
                </p>
              )}
              {observation.nearby_shared_audio?.length > 0 && (
                <p>
                  Shared reference audio{" "}
                  {observation.nearby_shared_audio.join(" and ")} this interval.
                </p>
              )}
              {record.waveform && (observation.review_interval_s || observation.time_s != null) && (
                <button type="button" className="text-action" onClick={() => {
                  const interval = observation.review_interval_s || [observation.time_s, observation.time_s];
                  onInspect(interval, "Waveform");
                }}>
                  <AudioLines size={14} />Inspect interval
                </button>
              )}
            </div>
          ))}
          <details className="candidate limitations">
            <summary>
              <span>Method limitations</span>
              <ChevronDown size={15} />
            </summary>
            <ul>
              {report.limitations.map((limit) => (
                <li key={limit}>{limit}</li>
              ))}
            </ul>
          </details>
        </section>
      )}
    </>
  );
}

function ReviewWorkspace({ record, busy = false, upload, inHistory = false }) {
  const [focus, setFocus] = useState(null);

  function inspect([start, end], mode, candidate) {
    const duration = record.report.signal.duration_s;
    const padding = Math.max(.5, (end - start) * .2);
    const range = [Math.max(0, start - padding), Math.min(duration, end + padding)];
    setFocus({ id: record.id, mode, candidate, range });
  }

  return (
    <>
      <div className={upload ? "workbench" : undefined} aria-busy={busy}>
        {upload}
        <SignalPanel key={record?.id || "pending"} record={record} busy={busy} inHistory={inHistory}
          focus={record?.id === focus?.id ? focus : null} />
      </div>
      <div aria-busy={busy}>
        <ReportPanels record={record} onInspect={inspect} inHistory={inHistory} />
      </div>
    </>
  );
}

function App() {
  const route = useRoute();
  const [record, setRecord] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const running = useRef(false);

  async function start(url, body, label) {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    setError("");
    try {
      const result = await requestAnalysis(url, body);
      setRecord({ ...result, label: result.case_label || label });
    } catch (failure) {
      setError(
        failure instanceof SyntaxError || failure instanceof TypeError
          ? "The analysis server is unavailable. Start FastAPI and try again."
          : failure.message,
      );
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="container topbar-inner">
          <a className="brand" href="#/analyze">
            <span className="brand-icon">
              <AudioLines size={24} strokeWidth={2} />
            </span>
            Doppler<span>Trace</span>
          </a>
          <nav className="primary-nav" aria-label="Workbench">
            <a href="#/analyze" aria-current={route.page === "analyze" ? "page" : undefined}><Activity size={16} />Analyze</a>
            <a href="#/history" aria-current={route.page !== "analyze" ? "page" : undefined}><FolderOpen size={16} />History</a>
          </nav>
          <span className="edition">
            <i /> Local workbench <b>v0.4</b>
          </span>
        </div>
      </header>
      <main className="container">
        {route.page === "history" && <History />}
        {route.page === "saved" && (
          <SavedAnalysisPage key={route.id} id={route.id}
            onRemove={(id) => setRecord((previous) => previous?.id === id ? null : previous)}>
            {(saved) => <ReviewWorkspace record={saved} inHistory />}
          </SavedAnalysisPage>
        )}
        {route.page === "analyze" && <>
        <div className="hero">
          <div>
            <p className="kicker">ACOUSTIC FORENSICS</p>
            <h1>Analyze a recording</h1>
            <p>
              Inspect environmental signatures and physical consistency in audio
              and video.
            </p>
          </div>
          <div
            className="demo-actions"
            role="group"
            aria-label="Synthetic demos"
          >
            <button
              className="secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                start(
                  "/api/demo",
                  undefined,
                  "Synthetic flyby and logged sounds",
                )
              }
            >
              <FlaskConical size={17} />
              Verification demo
            </button>
            <button
              className="secondary"
              type="button"
              disabled={busy}
              onClick={() =>
                start(
                  "/api/demo?scenario=manipulation",
                  undefined,
                  "Synthetic audio replacement",
                )
              }
            >
              <GitCompareArrows size={17} />
              Manipulation demo
            </button>
          </div>
        </div>
        {error && (
          <p className="server-error" role="alert">
            <CircleAlert size={19} />
            {error}
          </p>
        )}
        <ReviewWorkspace record={record} busy={busy} upload={<UploadPanel busy={busy} onStart={start} />} />
        </>}
      </main>
      <footer className="container footer">
        <span>DopplerTrace</span>
        <span>Acoustic forensics</span>
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")).render(<App />);
