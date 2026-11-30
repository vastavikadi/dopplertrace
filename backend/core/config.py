from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class AnalysisConfig:
    sample_rate: int = 16_000
    n_fft: int = 4096
    hop_length: int = 512
    min_hz: float = 70.0
    max_hz: float = 4000.0
    min_peak_dbfs: float = -68.0
    min_prominence_db: float = 14.0
    max_peaks_per_frame: int = 16
    max_drift_hz_per_s: float = 350.0
    max_gap_frames: int = 3
    min_track_seconds: float = 0.8
    max_tracks: int = 20
    speed_of_sound_m_s: float = 343.0
    max_duration_s: int = 300

    def __post_init__(self):
        if not (8000 <= self.sample_rate <= 48000 and 256 <= self.n_fft <= 8192
                and self.n_fft & (self.n_fft - 1) == 0 and 64 <= self.hop_length <= self.n_fft):
            raise ValueError("Invalid sample rate, FFT size, or hop length.")
        if not (0 < self.min_hz < self.max_hz < self.sample_rate / 2):
            raise ValueError("Frequency limits must be positive and below Nyquist.")
        if not (-140 <= self.min_peak_dbfs <= 0 and 0 < self.min_prominence_db <= 100
                and isfinite(self.max_drift_hz_per_s) and self.max_drift_hz_per_s > 0
                and isfinite(self.min_track_seconds) and self.min_track_seconds > 0):
            raise ValueError("Invalid tonal detector thresholds.")
        if not (250 <= self.speed_of_sound_m_s <= 400 and 1 <= self.max_duration_s <= 300
                and 1 <= self.max_peaks_per_frame <= 64 and 1 <= self.max_tracks <= 50
                and 0 <= self.max_gap_frames <= 10):
            raise ValueError("Invalid analysis limits or speed of sound.")
