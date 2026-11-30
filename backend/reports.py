import json
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np

from .engine import Analysis

_plot_lock = Lock()


def json_report(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


def waveform(analysis: Analysis) -> dict:
    samples = analysis.samples
    bucket = max(1, (len(samples) + 1599) // 1600)
    starts = np.arange(0, len(samples), bucket)
    times = (starts + (np.minimum(starts + bucket, len(samples)) - starts - 1) / 2
             ) / analysis.config.sample_rate
    return {
        "times_s": times.round(6).tolist(),
        "min_fs": np.minimum.reduceat(samples, starts).astype(float).round(6).tolist(),
        "max_fs": np.maximum.reduceat(samples, starts).astype(float).round(6).tolist(),
    }


def display_spectrogram(analysis: Analysis) -> dict:
    spectrum = analysis.spectrum
    valid = spectrum.frequencies_hz <= analysis.config.max_hz
    frequencies = spectrum.frequencies_hz[valid]
    times = spectrum.times_s
    freq_stride = max(1, (len(frequencies) + 319) // 320)
    time_stride = max(1, (len(times) + 519) // 520)
    freq_idx = np.arange(0, len(frequencies), freq_stride)
    time_idx = np.arange(0, len(times), time_stride)
    values = np.maximum.reduceat(spectrum.dbfs[valid], time_idx, axis=1)
    values = np.maximum.reduceat(values, freq_idx, axis=0)
    return {
        "times_s": ((times[time_idx] + times[np.minimum(time_idx + time_stride, len(times)) - 1])
                    / 2).round(6).tolist(),
        "frequencies_hz": ((frequencies[freq_idx]
                            + frequencies[np.minimum(freq_idx + freq_stride, len(frequencies)) - 1])
                           / 2).round(4).tolist(),
        "dbfs": values.astype(float).round(2).tolist(),
    }


def _axes(title, ylabel):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set(title=title, xlabel="Time from first decoded audio sample (s)", ylabel=ylabel)
    return figure, axis


def _waveform_figure(wave: dict, report: dict):
    figure, axis = _axes("Decoded waveform", "Amplitude (FS)")
    axis.fill_between(wave["times_s"], wave["min_fs"], wave["max_fs"], color="#00776e")
    if len(wave["times_s"]) == 1:
        axis.scatter(wave["times_s"], wave["max_fs"], color="#00776e")
    verification = report.get("event_verification", {})
    waveform_annotations = False
    if verification.get("event_log_sha256"):
        windows = [event["search_window_s"] for event in verification["comparisons"] if "search_window_s" in event]
        for index, window in enumerate(windows):
            axis.axvspan(*window, color="#eebd79", alpha=.3, label="Logged arrival window" if index == 0 else None)
        for index, onset in enumerate(verification["onsets"]):
            axis.axvline(onset["time_s"], color="#9a5924", linestyle=":", linewidth=1,
                         label="Detected onset" if index == 0 else None)
        waveform_annotations = bool(windows or verification["onsets"])
    review_labeled = matching_labeled = False
    for observation in report.get("observations", []):
        if "review_interval_s" in observation:
            axis.axvspan(*observation["review_interval_s"], color="#cc5288", alpha=.20,
                         label=None if review_labeled else "Review interval")
            review_labeled = True
        if "matching_interval_s" in observation:
            axis.axvspan(*observation["matching_interval_s"], color="#5878b3", alpha=.22,
                         label=None if matching_labeled else "Matching interval")
            matching_labeled = True
    if waveform_annotations or review_labeled or matching_labeled:
        axis.legend()
    return figure


def waveform_png(wave: dict, report: dict) -> bytes:
    with _plot_lock:
        buffer = BytesIO()
        _waveform_figure(wave, report).savefig(buffer, format="png", dpi=140)
        return buffer.getvalue()


def write_artifacts(analysis: Analysis, destination: Path) -> None:
    (destination / "waveform.png").write_bytes(waveform_png(waveform(analysis), analysis.report))

    spectrum = display_spectrogram(analysis)
    figure, axis = _axes("STFT spectrogram", "Frequency (Hz)")
    grid = axis.pcolormesh(
        spectrum["times_s"], spectrum["frequencies_hz"], spectrum["dbfs"],
        cmap="magma", vmin=-90, vmax=0, shading="nearest",
    )
    figure.colorbar(grid, ax=axis, label="Peak amplitude (dBFS)")
    figure.savefig(destination / "spectrogram.png", dpi=140)

    figure, axis = _axes("Tonal trajectories and flyby models", "Frequency (Hz)")
    for candidate in analysis.report["candidates"]:
        time = candidate["times_s"]
        plotted, = axis.plot(time, candidate["frequency_hz"], label=candidate["id"])
        flyby = candidate["motion"]["flyby"]
        if flyby:
            axis.plot(time, flyby["predicted_hz"], ":", color=plotted.get_color())
        if candidate["flight_comparisons"]:
            best = candidate["flight_comparisons"][0]
            axis.plot(best["times_s"], best["predicted_hz"], "--", color=plotted.get_color())
    if analysis.report["candidates"]:
        axis.legend(title="Solid observed · dotted flyby · dashed supplied flight")
    else:
        axis.text(.5, .5, "No sustained tonal trajectories detected", ha="center", transform=axis.transAxes)
    figure.savefig(destination / "doppler.png", dpi=140)
    (destination / "report.json").write_text(json_report(analysis.report), encoding="utf-8", newline="\n")
