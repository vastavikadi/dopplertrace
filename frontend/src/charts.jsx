import React, { useEffect, useRef, useState } from "react";

const colors = ["#6ce5c9", "#f2bd7c", "#9caff8", "#f297b7", "#a6d58c"];
const seconds = {
  title: { text: "Time (s)" },
  gridcolor: "#29343d",
  zeroline: false,
};

function chartData(mode, record, selected, timeRange) {
  const { waveform, spectrogram, report } = record;
  const range = timeRange || [0, report.signal.duration_s];
  const axis = { xref: "x", yref: "paper", y0: 0, y1: 1 };
  const reviewBands = report.observations.flatMap((finding) => {
    if (!finding.review_interval_s) return [];
    const band = (window, fillcolor) => ({
      ...axis,
      type: "rect",
      x0: window[0],
      x1: window[1],
      fillcolor,
      line: { width: 0 },
      layer: "below",
    });
    return finding.matching_interval_s && mode === "Waveform"
      ? [
          band(finding.review_interval_s, "#e997b545"),
          band(finding.matching_interval_s, "#98aaf83b"),
        ]
      : [band(finding.review_interval_s, "#e997b545")];
  });
  if (mode === "Waveform") {
    const verification = report.event_verification;
    const shapes = verification?.event_log_sha256
      ? [
          ...verification.comparisons
            .filter((event) => event.search_window_s)
            .map((event) => ({
              ...axis,
              type: "rect",
              x0: event.search_window_s[0],
              x1: event.search_window_s[1],
              fillcolor: "#eab67838",
              line: { width: 0 },
              layer: "below",
            })),
          ...verification.onsets.map((onset) => ({
            ...axis,
            type: "line",
            x0: onset.time_s,
            x1: onset.time_s,
            line: { color: "#ecc487", dash: "dot", width: 1 },
          })),
        ]
      : [];
    return {
      xaxis: { ...seconds, range },
      yaxis: { title: { text: "Amplitude (FS)" }, gridcolor: "#29343d" },
      shapes: [...shapes, ...reviewBands],
      data: [
        {
          x: waveform.times_s,
          y: waveform.max_fs,
          type: "scatter",
          mode: "lines",
          line: { color: colors[0], width: 1 },
          name: "Upper envelope",
        },
        {
          x: waveform.times_s,
          y: waveform.min_fs,
          type: "scatter",
          mode: "lines",
          fill: "tonexty",
          fillcolor: "#6ce5c946",
          line: { color: colors[0], width: 1 },
          name: "Lower envelope",
        },
      ],
    };
  }
  if (mode === "Reference") {
    const windows = report.reference_comparison.windows;
    return {
      xaxis: { ...seconds, range },
      yaxis: {
        title: { text: "Correlation" },
        gridcolor: "#29343d",
        range: [-1, 1.05],
      },
      shapes: reviewBands,
      data: [
        {
          type: "scatter",
          mode: "lines+markers",
          line: { color: colors[0], width: 2 },
          x: windows.map((window) => (window.start_s + window.end_s) / 2),
          y: windows.map((window) => window.correlation),
          customdata: windows.map((window) =>
            window.status.replaceAll("_", " "),
          ),
          hovertemplate:
            "%{x:.2f} s<br>Correlation %{y:.3f}<br>%{customdata}<extra></extra>",
          name: "Aligned waveform correlation",
        },
      ],
    };
  }
  if (mode === "Spectrogram") {
    return {
      xaxis: { ...seconds, range },
      yaxis: {
        title: { text: "Frequency (Hz)" },
        gridcolor: "#29343d",
        range: [0, report.settings.max_hz],
      },
      data: [
        {
          type: "heatmap",
          x: spectrogram.times_s,
          y: spectrogram.frequencies_hz,
          z: spectrogram.dbfs,
          zmin: -90,
          zmax: 0,
          colorscale: [
            [0, "#10151d"],
            [0.23, "#202b46"],
            [0.43, "#305c76"],
            [0.66, "#41aa9e"],
            [0.83, "#8be4af"],
            [1, "#fff2b9"],
          ],
          colorbar: {
            title: { text: "dBFS", side: "top" },
            thickness: 10,
            outlinewidth: 0,
            tickvals: [-90, -60, -30, 0],
            tickfont: { size: 11 },
          },
          hovertemplate:
            "%{x:.3f} s<br>%{y:.1f} Hz<br>%{z:.1f} dBFS<extra></extra>",
        },
      ],
    };
  }
  const data = report.candidates.flatMap((candidate, index) => {
    if (selected && selected !== candidate.id) return [];
    const color = colors[index % colors.length];
    const line = (x, y, name, dash) => ({
      x,
      y,
      name,
      type: "scatter",
      mode: "lines",
      legendgroup: candidate.id,
      line: { color, dash, width: 2 },
      hovertemplate: "%{x:.3f} s<br>%{y:.1f} Hz<extra>%{fullData.name}</extra>",
    });
    const motion = candidate.motion.flyby;
    const comparison = candidate.flight_comparisons[0];
    const lines = [
      line(
        candidate.times_s,
        candidate.frequency_hz,
        candidate.id + " observed",
        "solid",
      ),
    ];
    if (motion)
      lines.push(
        line(
          candidate.times_s,
          motion.predicted_hz,
          candidate.id + " flyby fit",
          "dot",
        ),
      );
    if (comparison) {
      const clockOffset = comparison.offset_s
        ? " (" +
          (comparison.offset_s > 0 ? "+" : "") +
          comparison.offset_s.toFixed(2) +
          " s clock)"
        : "";
      lines.push(
        line(
          comparison.times_s,
          comparison.predicted_hz,
          candidate.id + " supplied flight" + clockOffset,
          "dash",
        ),
      );
    }
    return lines;
  });
  return {
    xaxis: { ...seconds, range },
    yaxis: { title: { text: "Frequency (Hz)" }, gridcolor: "#29343d" },
    data,
  };
}

export function SignalChart({ mode, record, selected, timeRange }) {
  const target = useRef(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const node = target.current;
    let disposed = false;
    let plot;
    let observer;
    setFailed(false);
    const { data, shapes, xaxis, yaxis } = chartData(mode, record, selected, timeRange);
    if (!data.length) return undefined;
    import("plotly.js-dist-min")
      .then(async ({ default: Plotly }) => {
        if (disposed) return;
        plot = Plotly;
        await plot.newPlot(
          node,
          data,
          {
            autosize: true,
            paper_bgcolor: "#10181e",
            plot_bgcolor: "#10181e",
            margin: {
              l: 61,
              r: mode === "Spectrogram" ? 62 : 23,
              t: 27,
              b: 57,
            },
            font: { family: "Consolas, monospace", color: "#a9b9bd", size: 12 },
            xaxis,
            yaxis,
            shapes,
            showlegend: mode === "Trajectories",
            legend: {
              orientation: "h",
              y: 1.05,
              yanchor: "bottom",
              x: 0,
              font: { size: 10 },
            },
          },
          {
            displaylogo: false,
            scrollZoom: true,
            responsive: true,
            modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"],
          },
        );
        if (disposed) return;
        observer = new ResizeObserver(() => plot.Plots.resize(node));
        observer.observe(node);
      })
      .catch(() => {
        if (!disposed) setFailed(true);
      });
    return () => {
      disposed = true;
      observer?.disconnect();
      plot?.purge(node);
    };
  }, [mode, record, selected, timeRange]);
  const empty = mode === "Trajectories" && !record.report.candidates.length;
  return (
    <div className="chart-area">
      {(empty || failed) && (
        <p className="chart-message">
          {failed
            ? "The chart could not be loaded. The evidence remains available in the report."
            : "No sustained tonal trajectories were detected."}
        </p>
      )}
      <div
        className="plot"
        ref={target}
        role="region"
        aria-label={mode + " of the analyzed recording"}
      />
    </div>
  );
}
