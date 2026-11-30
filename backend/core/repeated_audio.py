import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .spectrogram import Spectrum
from .waveform_match import MATCH_RATE, find_waveform_peak, waveform_stats

PATCH_S = 1.15
MINIMUM_REPEAT_SCORE = .86
MAX_VERIFICATION_PAIRS = 120
BAND_EDGES_HZ = (90, 180, 300, 490, 800, 1250, 1800, 2650, 3800)


def _shortlist(spectrum: Spectrum):
    times = spectrum.times_s
    if len(times) < 2:
        return []
    hop = times[1] - times[0]
    stride = max(1, round(.096 / hop))
    step = stride * hop
    width = max(4, round(PATCH_S / step))
    metric = []
    for low, high in zip(BAND_EDGES_HZ, BAND_EDGES_HZ[1:]):
        band = (spectrum.frequencies_hz >= low) & (spectrum.frequencies_hz < high)
        if band.sum() >= 3:
            power = np.mean(10 ** (spectrum.dbfs[band, ::stride] / 10), axis=0)
            metric.append(10 * np.log10(np.maximum(power, 1e-9)))
    if len(metric) < 4 or len(times[::stride]) < 2 * width + 2:
        return []
    patches = sliding_window_view(np.asarray(metric, dtype=np.float32), width, axis=1).transpose(1, 0, 2)
    features = (patches - patches.mean(axis=2, keepdims=True)).reshape(len(patches), -1)
    norm = np.linalg.norm(features, axis=1)
    dynamic = (norm >= .67 * np.sqrt(features.shape[1])) & (patches.max(axis=(1, 2)) > -76)
    features /= np.maximum(norm[:, None], 1e-6)

    # Compare in blocks so long recordings do not allocate a full similarity matrix.
    proposals = []
    separation = width + round(.28 / step)
    for offset in range(0, len(features), 96):
        block = features[offset:offset + 96] @ features.T
        for relative, similarities in enumerate(block):
            left = offset + relative
            if not dynamic[left]:
                continue
            right = np.flatnonzero((similarities >= .72) & dynamic)
            right = right[right >= left + separation]
            nearest = right[np.argsort(-similarities[right], kind="stable")[:3]]
            proposals.extend((float(similarities[r]), left, r) for r in nearest)
    return [
        (float(times[left * stride]), float(times[right * stride]), step * (width - 1), step)
        for _, left, right in sorted(proposals, key=lambda pair: (-pair[0], pair[1], pair[2]))
    ]


def _extend(wave, first, second, length):
    # Test smaller prober windows to approximate boundaries of the shared audio.
    chunk = round(.16 * MATCH_RATE)
    lag = second - first
    end = first + length
    while first >= chunk and end - first + chunk <= lag:
        start = first - chunk
        _, _, score = waveform_stats(wave[start:first], wave[start + lag:first + lag])
        if score is None or score < .82:
            break
        first = start
    while end + lag + chunk <= len(wave) and end - first + chunk <= lag:
        _, _, score = waveform_stats(wave[end:end + chunk], wave[end + lag:end + lag + chunk])
        if score is None or score < .82:
            break
        end += chunk
    return first, end, lag


def find_repeated_audio(spectrum: Spectrum, wave_factory) -> list[dict]:
    proposals = _shortlist(spectrum)
    if not proposals:
        return []
    wave = wave_factory()
    confirmed, tried = [], []
    for earlier, later, seconds, step in proposals:
        if len(tried) >= MAX_VERIFICATION_PAIRS or len(confirmed) >= 8:
            break
        # Keep distinct proposals before the more expensive waveform search.
        if any(abs(earlier - a) < .36 and abs(later - b) < .36 for a, b in tried):
            continue
        if any(start / MATCH_RATE - step <= earlier <= end / MATCH_RATE
               and abs(later - earlier - lag / MATCH_RATE) <= 2 * step for start, end, lag, _ in confirmed):
            continue
        tried.append((earlier, later))
        first, second, size = (round(value * MATCH_RATE) for value in (earlier, later, seconds))
        if first + size > len(wave):
            continue
        margin = round(.8 * step * MATCH_RATE)
        peak = find_waveform_peak(
            wave[first:first + size], wave, second - margin, second + margin,
            minimum_score=MINIMUM_REPEAT_SCORE, minimum_margin=.045,
        )
        if peak is None or peak[0] < first + size:
            continue
        start, end, lag = _extend(wave, first, peak[0], size)
        duplicate = next((index for index, (a, b, other_lag, _) in enumerate(confirmed)
                          if max(a, start) < min(b, end) and abs(lag - other_lag) <= .002 * MATCH_RATE), None)
        if duplicate is None:
            confirmed.append((start, end, lag, peak[1]))
        else:
            a, b, other_lag, other_score = confirmed[duplicate]
            if max(b, end) - min(a, start) <= min(lag, other_lag):
                confirmed[duplicate] = (
                    min(a, start), max(b, end), lag if peak[1] > other_score else other_lag, max(peak[1], other_score),
                )
    return [{
        "kind": "repeated_audio_segment",
        "time_s": round((start + lag) / MATCH_RATE, 4),
        "review_interval_s": [round((start + lag) / MATCH_RATE, 4), round((end + lag) / MATCH_RATE, 4)],
        "matching_interval_s": [round(start / MATCH_RATE, 4), round(end / MATCH_RATE, 4)],
        "seed_waveform_correlation": round(score, 5),
        "interpretation": "Two separated regions share a strongly correlated waveform. Review for "
                          "a repeated source, an effect, or possible duplication of background audio.",
    } for start, end, lag, score in sorted(confirmed, key=lambda match: match[0] + match[2])]
