from base64 import b64encode
from html import escape

from .reports import waveform_png

_STYLE = """
:root{color-scheme:light;font:16px/1.5 system-ui,sans-serif;color:#16262b;background:#edf2f1}
body{margin:0}main{max-width:940px;margin:32px auto;padding:46px;background:#fff}
header{border-top:6px solid #176c61;padding-top:22px}.brand{font-weight:750;letter-spacing:.14em;color:#176c61}
h1{font-size:clamp(2rem,5vw,3rem);line-height:1.05;margin:9px 0 14px;letter-spacing:-.035em}
h2{font-size:1.26rem;margin:0 0 9px}section{margin-top:26px}
p{margin:0 0 10px}.muted,caption,figcaption{color:#486066}
.result{padding:13px 14px;margin-top:19px;background:#f3ede1;border-left:4px solid #876327}
.table-wrap{overflow:auto}table{border-collapse:collapse;text-align:left;width:100%;font-size:.93rem}
th,td{padding:8px 9px;border-bottom:1px solid #d6e0de;vertical-align:top}th{background:#eaf1ef}
figure{margin:0}img{display:block;width:100%;height:auto}figcaption{font-size:.88rem;margin-top:5px}
code{overflow-wrap:anywhere;font-size:.9rem}dl{display:grid;grid-template-columns:max-content auto;gap:5px 16px}
dd{margin:0;min-width:0}li+li{margin-top:7px}footer{margin-top:28px;border-top:1px solid #d6e0de;padding-top:12px}
@media(max-width:640px){main{margin:0;padding:22px}dl{display:block}dd{margin-bottom:9px}}
@page{margin:16mm}@media print{:root{background:#fff}main{margin:0;padding:0;max-width:none}
tr,figure,.result{break-inside:avoid}h2{break-after:avoid}thead{display:table-header-group}}
"""


def _text(value) -> str:
    return escape(str(value), quote=True)


def _label(value) -> str:
    if value is None:
        return "Unavailable"
    return str(value).replace("_", " ").capitalize()


def _number(value, unit="", places=2) -> str:
    return "Unavailable" if value is None else f"{value:.{places}f}{unit}"


def _interval(bounds) -> str:
    return f"{bounds[0]:.2f}–{bounds[1]:.2f} s" if bounds else "Unavailable"


def _section(title, headers, rows, empty) -> str:
    heading = f"<h2>{_text(title)}</h2>"
    if not rows:
        return f'<section>{heading}<p class="muted">{_text(empty)}</p></section>'
    columns = "".join(f'<th scope="col">{_text(name)}</th>' for name in headers)
    data = "".join("<tr>" + "".join(f"<td>{_text(value)}</td>" for value in row) + "</tr>" for row in rows)
    return f'<section>{heading}<div class="table-wrap"><table><thead><tr>{columns}</tr></thead><tbody>{data}</tbody></table></div></section>'


def _indicator_row(indicator):
    timing = _interval(indicator["review_interval_s"]) if indicator.get("review_interval_s") else _number(indicator.get("time_s"), " s")
    details = [indicator.get("interpretation", "")]
    if "audio_minus_video_s" in indicator:
        timing = _number(indicator["audio_minus_video_s"], " s") + " audio minus video"
    if "matching_interval_s" in indicator:
        details.append(f"Matching interval {_interval(indicator['matching_interval_s'])}.")
    if "seed_waveform_correlation" in indicator:
        details.append(f"Seed correlation {_number(indicator['seed_waveform_correlation'], places=3)}.")
    if "level_change_db" in indicator:
        details.append(f"Level change {_number(indicator['level_change_db'], ' dB')}.")
    if "spectral_distance" in indicator:
        details.append(f"Spectral distance {_number(indicator['spectral_distance'], places=3)}.")
    return _label(indicator["kind"]), timing, " ".join(details)


def _candidate_row(candidate):
    fitted = candidate.get("motion", {}).get("flyby") or {}
    flights = candidate.get("flight_comparisons", [])
    comparison = "Unavailable"
    if flights:
        best = flights[0]
        comparison = f"{best['track_reference']} · {_label(best['status'])} · {_number(best.get('rmse_hz'), ' Hz RMSE')}"
    return (
        candidate.get("id"), _interval([candidate["start_s"], candidate["end_s"]]),
        _number(candidate.get("median_frequency_hz"), " Hz"), _label(candidate.get("motion", {}).get("status")),
        _number(fitted.get("rmse_hz"), " Hz"), comparison,
    )


def render_html_report(record: dict) -> str:
    report = record["report"]
    assessment = report.get("assessment", {})
    flight = report.get("flight_verification", {})
    events = report.get("event_verification", {})
    reference = report.get("reference_comparison", {})
    media = report.get("media", {})
    signal = report.get("signal", {})
    settings = report.get("settings", {})
    source_hash = _text(media.get("sha256") or "Unavailable")
    evidence = _section(
        "Review indicators", ("Finding", "Time", "Details"),
        [_indicator_row(item) for item in report.get("observations", [])], "No review indicators were recorded.",
    )
    trajectories = _section(
        "Tonal trajectories", ("Candidate", "Interval", "Median frequency", "Motion", "Fit RMSE", "Top flight comparison"),
        [_candidate_row(candidate) for candidate in report.get("candidates", [])],
        "No sustained tonal candidates were recorded.",
    )
    event_table = _section(
        "Logged environmental events", ("Event", "Type", "Arrival window", "Outcome"),
        [(event["event_reference"], _label(event["event_type"]), _interval(event.get("search_window_s")),
          _label(event["status"])) for event in events.get("comparisons", [])],
        "No logged event comparisons are available.",
    )
    checks = _section(
        "Assessment", ("Check", "Finding"),
        [
            ("Audio manipulation", _label(assessment.get("audio_manipulation"))),
            ("Audio–video consistency", _label(assessment.get("audio_video_consistency"))),
            ("Historical flight shape", _label(flight.get("status", "not_supplied"))),
            ("Environmental event timing", _label(events.get("status", "not_supplied"))),
            ("Audio reference", _label(reference.get("status", "not_supplied"))),
        ], "",
    )
    plot = ""
    if record.get("waveform"):
        encoded = b64encode(waveform_png(record["waveform"], report)).decode("ascii")
        plot = (f'<section><h2>Annotated waveform</h2><figure><img src="data:image/png;base64,{encoded}" '
                'alt="Waveform with any review intervals and independently logged event windows">'
                '<figcaption>Time is relative to the first decoded audio sample.</figcaption></figure></section>')
    status = _label(assessment.get("authenticity"))
    contextual = "Synthetic control. " if report.get("input_context") == "synthetic_demo" else ""
    limitations = "".join(f"<li>{_text(note)}</li>" for note in report.get("limitations", []))
    rate = _number(settings.get("sample_rate"), " Hz", places=0)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
<title>DopplerTrace forensic report</title><style>{_STYLE}</style></head>
<body><main>
<header><div class="brand">DOPPLERTRACE</div><h1>Forensic analysis report</h1>
<p class="muted">{contextual}Analysis {_text(record["id"])}</p></header>
<p class="result"><strong>Authenticity assessment</strong> · {_text(status)}. Review indicators require interpretation.</p>
{checks}
<section><h2>Recording and analysis</h2><dl>
<dt>Source SHA-256</dt><dd><code>{source_hash}</code></dd>
<dt>Decoded duration</dt><dd>{_number(signal.get("duration_s"), " s")}</dd>
<dt>Analysis sample rate</dt><dd>{rate}</dd>
<dt>Engine and schema</dt><dd>{_text(report.get("engine_version", "Unavailable"))} · {_text(report.get("schema_version", "Unavailable"))}</dd>
</dl></section>
{plot}{evidence}{trajectories}{event_table}
<section><h2>Method limitations</h2><ul>{limitations}</ul></section>
<footer class="muted">The machine-readable JSON companion contains full settings, measurements, and source hashes.</footer>
</main></body></html>
"""
