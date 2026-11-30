from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.io.wavfile import read, write

from backend.engine import analyze
from backend.reports import json_report
from sample_data.generate import (
    REPEAT_SOURCE_S, REPLACEMENT_DURATION_S, REPLACEMENT_START_S, generate, manipulation_demo_inputs,
)

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg and ffprobe required",
)


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    return manipulation_demo_inputs(tmp_path_factory.mktemp("audio-manipulation-controls"))


def findings(report, kind):
    return [item for item in report["observations"] if item["kind"] == kind]


def test_copied_interval_and_reference_divergence(recordings):
    edited, clean = recordings
    result = analyze(edited, reference=clean).report
    assert result["assessment"]["audio_manipulation"] == "review_indicators"
    assert result["assessment"]["authenticity"] == "inconclusive"
    repeats = findings(result, "repeated_audio_segment")
    assert len(repeats) == 1
    assert repeats[0]["matching_interval_s"][0] == pytest.approx(REPEAT_SOURCE_S, abs=.20)
    assert repeats[0]["review_interval_s"] == pytest.approx(
        [REPLACEMENT_START_S, REPLACEMENT_START_S + REPLACEMENT_DURATION_S], abs=.20,
    )
    assert repeats[0]["seed_waveform_correlation"] > .9
    divergences = findings(result, "reference_audio_divergence")
    assert len(divergences) == 1
    assert divergences[0]["review_interval_s"] == pytest.approx(
        [REPLACEMENT_START_S, REPLACEMENT_START_S + REPLACEMENT_DURATION_S], abs=.5,
    )
    assert divergences[0]["nearby_shared_audio"] == ["before", "after"]
    assert result["reference_comparison"]["status"] == "differences_found"
    exported = json_report(result)
    assert clean.name not in exported and edited.name not in exported
    assert exported == json_report(analyze(edited, reference=clean).report)


def test_alignment_accounts_for_reference_crop_gain_and_mp3(recordings, tmp_path):
    _, clean = recordings
    rate, signal = read(clean)
    lead = 1.227
    cropped = tmp_path / "crop.wav"
    write(cropped, rate, (.65 * signal[round(lead * rate):]).astype(np.int16))
    reencoded = tmp_path / "crop.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(cropped),
                    "-c:a", "libmp3lame", "-b:a", "64k", str(reencoded)], check=True, timeout=30)
    result = analyze(clean, reference=reencoded, reference_offset_s=1.2).report
    comparison = result["reference_comparison"]
    assert comparison["status"] == "no_sustained_differences"
    assert comparison["aligned_offset_s"] == pytest.approx(lead, abs=.001)
    assert len(comparison["anchors"]) >= 2
    assert not findings(result, "repeated_audio_segment")
    assert not findings(result, "reference_audio_divergence")
    assert not findings(result, "reference_residual_increase")


def test_repeated_audio_survives_controlled_mp3(recordings, tmp_path):
    edited, _ = recordings
    compressed = tmp_path / "edited.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(edited),
                    "-c:a", "libmp3lame", "-b:a", "64k", str(compressed)], check=True, timeout=30)
    repeats = findings(analyze(compressed).report, "repeated_audio_segment")
    assert len(repeats) == 1
    assert repeats[0]["review_interval_s"][0] == pytest.approx(REPLACEMENT_START_S, abs=.25)


def test_shared_foreground_with_a_sustained_residual_increase(recordings, tmp_path):
    _, clean = recordings
    rate, signal = read(clean)
    signal = signal.astype(np.float64) / 32768
    rng = np.random.default_rng(33)
    first, last = round(rate * 6.5), round(rate * 10)
    signal[first:last] += .004 * rng.normal(size=last - first)
    layered = tmp_path / "layered.wav"
    write(layered, rate, np.rint(signal * 32768).astype(np.int16))
    result = analyze(layered, reference=clean).report
    changes = findings(result, "reference_residual_increase")
    assert len(changes) == 1
    assert changes[0]["review_interval_s"] == pytest.approx([6.5, 10])
    assert not findings(result, "reference_audio_divergence")
    modified = [window for window in result["reference_comparison"]["windows"]
                if window["status"] == "elevated_residual"]
    assert all(window["correlation"] >= .8 for window in modified)


def test_unrelated_reference_and_insufficient_overlap(recordings, tmp_path):
    _, clean = recordings
    rate, signal = read(clean)
    unrelated = tmp_path / "other.wav"
    rng = np.random.default_rng(3)
    write(unrelated, rate, (rng.normal(size=len(signal)) * 220).astype(np.int16))
    result = analyze(clean, reference=unrelated).report
    assert result["reference_comparison"]["status"] == "no_shared_anchor"
    assert not result["reference_comparison"]["windows"]
    assert not findings(result, "reference_audio_divergence")
    assert analyze(clean, reference=clean, reference_offset_s=-17).report["reference_comparison"]["status"] == "insufficient_overlap"
    with pytest.raises(ValueError, match="reference offset"):
        analyze(clean, reference_offset_s=1)


def test_background_level_step_and_clean_controls(tmp_path: Path):
    generate(tmp_path)
    stepped = analyze(tmp_path / "background_level_step.wav").report
    level = findings(stepped, "background_level_step")
    assert len(level) == 1
    assert level[0]["time_s"] == pytest.approx(8, abs=.5)
    assert level[0]["level_change_db"] == pytest.approx(15, abs=2)
    for filename in ("stationary_tone.wav", "silence.wav", "synthetic_reference.wav"):
        report = analyze(tmp_path / filename).report
        assert not findings(report, "repeated_audio_segment")
        assert not findings(report, "background_level_step")
