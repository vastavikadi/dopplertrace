from dataclasses import replace
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io.wavfile import write

from backend.aircraft.adsb_loader import Receiver, load_tracks
from backend.core.audio_extractor import MediaError, decode
from backend.core.config import AnalysisConfig
from backend.core.doppler_analyzer import flyby_frequency
from backend.core.spectrogram import make_spectrum
from backend.engine import analyze
from backend.reports import json_report
from dopplertrace_analyzer import main
from sample_data.generate import TRUE_FREQUENCY, TRUE_SPEED, generate

FFMPEG = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg and ffprobe required",
)


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp("controls")
    generate(root)
    return root


def transcode(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *map(str, args)], check=True, timeout=30)


def main_tone(report, hz):
    return min(report["candidates"], key=lambda c: abs(c["median_frequency_hz"] - hz))


def test_hann_tone_calibration():
    config = AnalysisConfig()
    t = np.arange(config.sample_rate) / config.sample_rate
    tone = (0.25 * np.sin(2 * np.pi * 625 * t)).astype(np.float32)
    spectrum = make_spectrum(tone, config)
    peak = spectrum.dbfs.argmax(axis=0)
    assert spectrum.frequencies_hz[peak] == pytest.approx(625)
    assert spectrum.dbfs[peak, np.arange(len(peak))] == pytest.approx(20 * np.log10(.25), abs=1e-4)
    assert spectrum.times_s[0] == pytest.approx(config.n_fft / (2 * config.sample_rate))
    assert np.diff(spectrum.times_s) == pytest.approx(config.hop_length / config.sample_rate)


def test_retarded_model_against_forward_geometry():
    soundspeed, speed, distance, emitted_hz = 343, 88, 530, 730
    emission = np.linspace(-17, 19, 80)
    radius = np.hypot(emission * speed, distance)
    radial = speed**2 * emission / radius
    arrival = emission + radius / soundspeed
    predicted = flyby_frequency(arrival, emitted_hz, speed / soundspeed, distance / soundspeed, distance / speed)
    assert predicted == pytest.approx(emitted_hz / (1 + radial / soundspeed), abs=1e-10)


@FFMPEG
def test_flyby_and_reproducibility(samples):
    source = samples / "synthetic_flyby.wav"
    tracks = samples / "synthetic_flights.csv"
    receiver = Receiver(0, 0, 0, "2025-01-01T00:00:00Z")
    report = analyze(source, flight_csv=tracks, receiver=receiver).report
    candidate = main_tone(report, TRUE_FREQUENCY)
    assert candidate["motion"]["status"] == "doppler_like"
    fit = candidate["motion"]["flyby"]
    assert fit["emitted_hz"] == pytest.approx(TRUE_FREQUENCY, abs=3)
    assert fit["source_speed_m_s"] == pytest.approx(TRUE_SPEED, abs=4)
    assert fit["rmse_hz"] < 2
    assert candidate["flight_comparisons"][0]["status"] == "consistent"
    assert candidate["flight_comparisons"][0]["rmse_hz"] < 2
    assert report["assessment"]["authenticity"] == "inconclusive"
    assert report["flight_verification"]["status"] == "consistent_shape_found"
    assert report["observations"] == []
    exported = json_report(report)
    assert exported == json_report(analyze(source, flight_csv=tracks, receiver=receiver).report)
    for sensitive in ("latitude", "longitude", "2025-01-01", "SIMULATED", str(source)):
        assert sensitive not in exported
    shifted = analyze(
        source, flight_csv=tracks, receiver=replace(receiver, audio_start_utc="2025-01-01T00:00:04Z"),
    ).report
    assert shifted["flight_verification"]["status"] == "no_consistent_shape_found"
    assert shifted["assessment"]["authenticity"] == "inconclusive"
    unavailable = analyze(
        source, flight_csv=tracks, receiver=replace(receiver, audio_start_utc="2025-01-01T01:00:00Z"),
    ).report
    assert unavailable["flight_verification"]["status"] == "insufficient_coverage_or_candidates"


@FFMPEG
def test_negative_controls_and_background_edit(samples):
    stationary = analyze(samples / "stationary_tone.wav").report
    assert main_tone(stationary, 625)["motion"]["status"] == "tonal_only"
    assert stationary["candidate_counts"]["doppler_like"] == 0
    chirp = analyze(samples / "linear_chirp.wav").report
    assert main_tone(chirp, 602)["motion"]["status"] == "descending_tone"
    assert chirp["candidate_counts"]["doppler_like"] == 0
    silent = analyze(samples / "silence.wav").report
    assert silent["candidates"] == silent["observations"] == []
    assert silent["assessment"]["audio_manipulation"] == "insufficient_evidence"
    assert silent["assessment"]["audio_video_consistency"] == "not_applicable"
    splice = analyze(samples / "background_splice.wav").report
    assert any(item["kind"] == "ambient_spectral_transition"
               and abs(item["time_s"] - 8) < .6 for item in splice["observations"])
    assert splice["assessment"]["audio_manipulation"] == "review_indicators"


@FFMPEG
@pytest.mark.parametrize("extension", ["mp3", "mp4", "mov"])
def test_compressed_and_video_ingestion(samples, tmp_path, extension):
    output = tmp_path / f"flyby.{extension}"
    if extension == "mp3":
        transcode("-i", samples / "synthetic_flyby.wav", "-c:a", "libmp3lame", "-b:a", "48k", output)
    else:
        transcode(
            "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=12:d=16", "-i", samples / "synthetic_flyby.wav",
            "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "48k", "-shortest", output,
        )
    report = analyze(output).report
    assert report["signal"]["duration_s"] == pytest.approx(16, abs=.15)
    assert len(report["media"]["video_streams"]) == int(extension != "mp3")
    candidate = main_tone(report, TRUE_FREQUENCY)
    assert candidate["motion"]["status"] == "doppler_like"
    assert candidate["motion"]["flyby"]["source_speed_m_s"] == pytest.approx(TRUE_SPEED, abs=5)


@FFMPEG
def test_av_timing_is_an_indicator_not_a_verdict(samples, tmp_path):
    output = tmp_path / "offset.mp4"
    transcode(
        "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=12:d=16",
        "-itsoffset", "0.6", "-i", samples / "stationary_tone.wav",
        "-c:v", "mpeg4", "-c:a", "aac", output,
    )
    report = analyze(output).report
    assert report["assessment"]["audio_video_consistency"] == "review_indicators"
    assert report["assessment"]["authenticity"] == "inconclusive"
    assert any(item["kind"] == "audio_video_stream_start_offset" for item in report["observations"])


@FFMPEG
def test_selected_channel_and_invalid_media(tmp_path):
    source = tmp_path / "stereo.wav"
    rate = 22_050
    t = np.arange(rate) / rate
    write(source, rate, np.stack([np.zeros_like(t), .3 * np.sin(2 * np.pi * 625 * t)], axis=1))
    config = AnalysisConfig()
    left, media = decode(source, config)
    right, _ = decode(source, config, channel=1)
    assert media["audio_streams"][0]["sample_rate"] == rate
    assert len(right) == config.sample_rate
    assert not left.any() and np.max(right) == pytest.approx(.3, abs=.01)
    with pytest.raises(MediaError, match="selected audio channel"):
        decode(source, config, channel=2)
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a wav")
    with pytest.raises(MediaError, match="decoded"):
        analyze(broken)
    no_audio = tmp_path / "muted.mp4"
    transcode("-f", "lavfi", "-i", "color=s=64x64:d=1", "-c:v", "mpeg4", no_audio)
    with pytest.raises(MediaError, match="no audio"):
        analyze(no_audio)


@FFMPEG
def test_cli_writes_plots_for_short_audio(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    recording = tmp_path / "short.wav"
    write(recording, 16_000, np.zeros(32, dtype=np.int16))
    output = tmp_path / "artifacts"
    assert main([str(recording), "--out", str(output), "--extract-audio"]) == 0
    assert sorted(path.name for path in output.iterdir()) == [
        "doppler.png", "extracted.wav", "report.json", "spectrogram.png", "waveform.png",
    ]
    for image in output.glob("*.png"):
        assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_rejects_invalid_flight_inputs(tmp_path):
    with pytest.raises(ValueError, match="UTC offset"):
        Receiver(0, 0, 0, "2025-01-01T00:00:00")
    path = Path(tmp_path) / "malformed.csv"
    path.write_text("flight_id,timestamp_utc_s,latitude,longitude,altitude_m\na,1,nan,0,0\n")
    with pytest.raises(ValueError, match="row 2"):
        load_tracks(path)
