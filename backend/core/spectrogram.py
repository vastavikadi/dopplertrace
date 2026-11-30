from dataclasses import dataclass

import librosa
import numpy as np
from scipy.signal.windows import hann

from .config import AnalysisConfig


@dataclass
class Spectrum:
    times_s: np.ndarray
    frequencies_hz: np.ndarray
    dbfs: np.ndarray


def make_spectrum(samples: np.ndarray, config: AnalysisConfig) -> Spectrum:
    """One-sided, coherent-gain-corrected sinusoidal peak amplitude."""
    frame_count = 1 + max(0, len(samples) - config.n_fft) // config.hop_length
    if frame_count * (config.n_fft // 2 + 1) > 40_000_000:
        raise ValueError("The spectrogram grid is too large. Increase the hop or shorten the recording.")
    window = hann(config.n_fft, sym=False)
    # Keep full windows for normal recordings. A very short file gets one padded window.
    padding = max(0, config.n_fft - len(samples))
    padded = np.pad(samples, (padding // 2, padding - padding // 2)) if padding else samples
    amplitude = np.abs(librosa.stft(
        padded, n_fft=config.n_fft, hop_length=config.hop_length, window=window, center=False,
    ))
    amplitude *= 2 / window.sum()
    amplitude[[0, -1]] *= 0.5
    times = (np.arange(amplitude.shape[1]) * config.hop_length
             + config.n_fft / 2 - padding // 2) / config.sample_rate
    np.maximum(amplitude, 1e-8, out=amplitude)
    np.log10(amplitude, out=amplitude)
    amplitude *= 20.0
    return Spectrum(times, np.fft.rfftfreq(config.n_fft, 1 / config.sample_rate), amplitude)
