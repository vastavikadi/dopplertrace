import React, { useEffect, useRef, useState } from "react";
import {
  AudioLines,
  FileText,
  FlaskConical,
  FolderOpen,
  Trash2,
  Video,
} from "lucide-react";

const casePattern = /^#\/history\/([\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})$/i;

export function useRoute() {
  const [hash, setHash] = useState(() => location.hash);
  useEffect(() => {
    const change = () => {
      setHash(location.hash);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const match = hash.match(casePattern);
  if (match) return { page: "saved", id: match[1].toLowerCase() };
  return { page: hash === "#/history" ? "history" : "analyze" };
}

export function savedLabel(id, label, context, scenario) {
  if (label) return label;
  if (context === "synthetic_demo") {
    return scenario === "manipulation"
      ? "Synthetic replacement"
      : "Synthetic verification";
  }
  return "Analysis " + id.slice(0, 8);
}

function displayDate(iso) {
  return iso
    ? new Intl.DateTimeFormat(undefined, {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(new Date(iso))
    : "Save time unavailable";
}

async function loadJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) {
    if (response.status === 404)
      throw new Error("This saved analysis is unavailable.");
    throw new Error("The local workbench could not load this data.");
  }
  return response.json();
}

export function History() {
  const [items, setItems] = useState([]);
  const [next, setNext] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load(before, signal) {
    setLoading(true);
    setError("");
    try {
      const page = await loadJson(
        "/api/analyses" + (before ? "?before=" + before : ""),
        signal,
      );
      setItems((previous) =>
        before ? [...previous, ...page.items] : page.items,
      );
      setNext(page.next_before);
    } catch (error) {
      if (error.name !== "AbortError") setError(error.message);
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    load(null, controller.signal);
    return () => controller.abort();
  }, []);

  return (
    <>
      <div className="hero">
        <div>
          <p className="kicker">LOCAL CASE HISTORY</p>
          <h1>Saved analyses</h1>
          <p>Reopen evidence and reports from this workstation.</p>
        </div>
        <a className="secondary" href="#/analyze">
          <AudioLines size={17} />
          New analysis
        </a>
      </div>
      {error && (
        <p className="server-error" role="alert">
          {error}
        </p>
      )}
      <section
        className="panel history-panel"
        aria-label="Local saved analyses"
        aria-busy={loading}
      >
        {items.length ? (
          <ul className="history-list">
            {items.map((item) => {
              const synthetic = item.input_context === "synthetic_demo";
              const Icon = synthetic
                ? FlaskConical
                : item.media_type === "video"
                  ? Video
                  : AudioLines;
              const label = savedLabel(
                item.id,
                item.case_label,
                item.input_context,
                item.demo_scenario,
              );
              return (
                <li key={item.id}>
                  <a className="history-row" href={"#/history/" + item.id}>
                    <span className="icon-box">
                      <Icon size={19} />
                    </span>
                    <span className="history-identity">
                      <strong>{label}</strong>
                      <span>
                        {displayDate(item.saved_at)} · {item.id.slice(0, 8)}
                      </span>
                    </span>
                    <span className="history-meta">
                      <span>
                        {item.duration_s == null
                          ? "Duration unavailable"
                          : item.duration_s.toFixed(1) + " s"}
                      </span>
                      <span>
                        {item.plots_available
                          ? "Interactive plots"
                          : "Report only"}
                      </span>
                    </span>
                    <span
                      className={
                        "history-status" +
                        (item.indicator_count ? " has-findings" : "")
                      }
                    >
                      {item.indicator_count
                        ? item.indicator_count +
                          (item.indicator_count === 1
                            ? " review indicator"
                            : " review indicators")
                        : "No review indicators"}
                    </span>
                  </a>
                </li>
              );
            })}
          </ul>
        ) : (
          <div className="history-empty">
            <span className="icon-box">
              <FolderOpen size={21} />
            </span>
            <h2>
              {loading
                ? "Loading saved analyses"
                : error
                  ? "History unavailable"
                  : "No saved analyses"}
            </h2>
            {!loading && !error && (
              <p>Analyze a recording or run a demo to save a report here.</p>
            )}
          </div>
        )}
        {(next || error) && (
          <div className="history-more">
            <button
              className="secondary"
              type="button"
              disabled={loading}
              onClick={() => load(next)}
            >
              {loading ? "Loading…" : error ? "Retry" : "Load older analyses"}
            </button>
          </div>
        )}
      </section>
    </>
  );
}

export function SavedAnalysisPage({ id, children, onRemove }) {
  const [record, setRecord] = useState(null);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(false);
  const dialog = useRef(null);
  useEffect(() => {
    const controller = new AbortController();
    loadJson("/api/analyses/" + id, controller.signal)
      .then((response) => {
        const { report, case_label: label } = response;
        setRecord({
          ...response,
          label: savedLabel(
            id,
            label,
            report.input_context,
            report.demo_scenario,
          ),
        });
      })
      .catch((error) => {
        if (error.name !== "AbortError") setError(error.message);
      });
    return () => controller.abort();
  }, [id]);

  async function remove() {
    if (deleting) return;
    setDeleting(true);
    setError("");
    try {
      const response = await fetch("/api/analyses/" + id, { method: "DELETE" });
      if (!response.ok && response.status !== 404)
        throw new Error("The analysis could not be removed.");
      dialog.current?.close();
      onRemove(id);
      location.hash = "#/history";
    } catch (error) {
      setError(error.message);
      dialog.current?.close();
    } finally {
      setDeleting(false);
    }
  }

  return (
    <>
      <div className="hero saved-hero">
        <div>
          <p className="kicker">SAVED ANALYSIS</p>
          <h1>
            {record?.label ??
              (error ? "Analysis unavailable" : "Loading analysis")}
          </h1>
          {record && (
            <p>
              {displayDate(record.saved_at)} ·{" "}
              <span className="mono">{id.slice(0, 8)}</span>
            </p>
          )}
        </div>
        <div className="report-actions">
          <a className="secondary" href="#/history">
            <FolderOpen size={17} />
            All analyses
          </a>
          {record && (
            <button
              type="button"
              className="secondary danger"
              onClick={() => dialog.current.showModal()}
            >
              <Trash2 size={16} />
              Remove analysis
            </button>
          )}
        </div>
      </div>
      {error && (
        <p className="server-error" role="alert">
          {error}
        </p>
      )}
      {record && (
        <>
          {!record.waveform && (
            <p className="archive-note">
              <FileText size={17} />
              This earlier analysis saved its report. Waveform and spectrogram
              data are unavailable.
            </p>
          )}
          {children(record)}
          <dialog
            className="panel delete-dialog"
            ref={dialog}
            aria-labelledby="remove-analysis-title"
            onCancel={(event) => {
              if (deleting) event.preventDefault();
            }}
          >
            <h2 id="remove-analysis-title">Remove this saved analysis?</h2>
            <p>
              The report and any saved charts will be removed from this
              workbench. Downloaded copies stay on your device.
            </p>
            <div className="report-actions">
              <button
                type="button"
                autoFocus
                className="secondary"
                disabled={deleting}
                onClick={() => dialog.current.close()}
              >
                Cancel
              </button>
              <button
                type="button"
                className="secondary danger"
                disabled={deleting}
                onClick={remove}
              >
                {deleting ? "Removing…" : "Remove analysis"}
              </button>
            </div>
          </dialog>
        </>
      )}
    </>
  );
}
