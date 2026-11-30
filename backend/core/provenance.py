import numpy as np
from scipy.special import rel_entr


def _spectral_distance(left, right) -> float:
    midpoint = (left + right) / 2
    divergence = np.sum(rel_entr(left, midpoint) + rel_entr(right, midpoint)) / (2 * np.log(2))
    # Round-off can put the divergence just below zero for nearly identical spectra.
    return float(np.sqrt(max(0.0, divergence)))


def _metadata_observations(media):
    if not media["video_streams"]:
        return []
    audio = next(s for s in media["audio_streams"] if s["index"] == media["selected_audio_stream"])
    video = media["video_streams"][0]
    audio_start, video_start = audio.get("start_time"), video.get("start_time")
    audio_duration, video_duration = audio.get("duration"), video.get("duration")
    observations = []
    if audio_start is not None and video_start is not None and abs(audio_start - video_start) >= 0.25:
        observations.append({
            "kind": "audio_video_stream_start_offset",
            "audio_minus_video_s": round(audio_start - video_start, 5),
            "interpretation": "Stream start times differ. Review edit lists and encoding delays.",
        })
    if all(value is not None for value in (audio_start, video_start, audio_duration, video_duration)):
        end_delta = audio_start + audio_duration - video_start - video_duration
        if abs(end_delta) >= 0.5:
            observations.append({
                "kind": "audio_video_stream_end_offset",
                "audio_minus_video_s": round(end_delta, 5),
                "interpretation": "Stream end times differ. Review trims and container padding.",
            })
    return observations


def _isolated_peaks(candidates):
    selected = []
    for strength, time, measurement in sorted(candidates, reverse=True):
        if all(abs(time - previous[0]) >= 1.5 for previous in selected):
            selected.append((time, measurement))
        if len(selected) == 12:
            break
    return sorted(selected)


def _review_window(time, half_width, duration):
    return [round(max(0, time - half_width), 3), round(min(duration, time + half_width), 3)]


def scan_provenance(spectrum, media):
    observations = _metadata_observations(media)
    times = spectrum.times_s
    if len(times) < 2:
        return observations
    hop = times[1] - times[0]
    frames = int(np.ceil(0.72 / hop))
    if len(times) < 4 * frames:
        return observations
    edges = [70, 150, 300, 600, 1200, 2400, 4000]
    band_levels = []
    for below, above in zip(edges, edges[1:]):
        mask = (spectrum.frequencies_hz >= below) & (spectrum.frequencies_hz < above)
        if not mask.any():
            continue
        # Estimate the broadband bed without letting a narrow ridge dominate a
        # band when its frequency crosses one of the band edges.
        band_levels.append(np.median(spectrum.dbfs[mask], axis=0))
    if len(band_levels) < 2:
        return observations
    bands = np.asarray(band_levels)
    spectral_changes, level_changes = [], []
    for center in range(2 * frames, len(times) - 2 * frames + 1, max(1, frames // 4)):
        # Two adjacent windows on each side distinguish persistent transitions from transients.
        windows = [
            np.percentile(bands[:, start:start + frames], 25, axis=1)
            for start in (center - 2 * frames, center - frames, center, center + frames)
        ]
        powers = 10 ** (np.asarray(windows, dtype=np.float64) / 10)
        distributions = powers / powers.sum(axis=1, keepdims=True)
        if max(np.max(windows[1]), np.max(windows[2])) < -75:
            continue
        left_stability = _spectral_distance(distributions[0], distributions[1])
        right_stability = _spectral_distance(distributions[2], distributions[3])
        change = _spectral_distance(distributions[1], distributions[2])
        time = float(times[center])
        if change >= 0.45 and max(left_stability, right_stability) < 0.22:
            spectral_changes.append((change, time, change))
        deltas = windows[2] - windows[1]
        shift = float(np.median(deltas))
        scatter = float(np.median(np.abs(deltas - shift)))
        stability = max(np.median(np.abs(windows[0] - windows[1])),
                        np.median(np.abs(windows[2] - windows[3])))
        stronger_side = max(np.median(windows[1]), np.median(windows[2]))
        if abs(shift) >= 9 and scatter <= 3 and stability <= 2.5 and stronger_side >= -75:
            level_changes.append((abs(shift), time, shift))
    observations.extend({
        "kind": "ambient_spectral_transition",
        "time_s": round(time, 3),
        "review_interval_s": _review_window(time, frames * hop, times[-1]),
        "spectral_distance": round(change, 4),
        "interpretation": "Persistent change in background spectrum. Review for a scene change, "
                          "microphone change, or possible audio edit.",
    } for time, change in _isolated_peaks(spectral_changes))
    observations.extend({
        "kind": "background_level_step",
        "time_s": round(time, 3),
        "review_interval_s": _review_window(time, frames * hop, times[-1]),
        "level_change_db": round(change, 2),
        "interpretation": "The background level changes across most frequency bands. Review for "
                          "gain changes, capture changes, or a possible edit.",
    } for time, change in _isolated_peaks(level_changes))
    return observations
