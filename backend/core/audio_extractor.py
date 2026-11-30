import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .config import AnalysisConfig

MAX_UPLOAD_BYTES = 250 * 1024 * 1024
DEMUXERS = {".mp4": "mov", ".mov": "mov", ".wav": "wav", ".mp3": "mp3"}


class MediaError(ValueError):
    """Invalid or unsupported input, or failed decoding."""


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _ffmpeg_run(command: list[str]) -> bytes:
    try:
        return subprocess.run(command, capture_output=True, check=True, timeout=90).stdout
    except FileNotFoundError as exc:
        raise MediaError("Install FFmpeg and ffprobe and add them to PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError("Media processing exceeded the time limit.") from exc
    except subprocess.CalledProcessError as exc:
        raise MediaError("The media could not be decoded as its declared format.") from exc


def tool_versions() -> dict[str, str]:
    return {
        tool: _ffmpeg_run([tool, "-version"]).decode("utf-8", errors="replace").splitlines()[0]
        for tool in ("ffmpeg", "ffprobe")
    }


def _input_args(path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-f", DEMUXERS[path.suffix.lower()], "-i", str(path)]


def _number(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def decode(
    path: Path, config: AnalysisConfig, stream_index: int | None = None, channel: int = 0,
    extract_to: Path | None = None,
) -> tuple[np.ndarray, dict]:
    path = Path(path).resolve()
    if path.suffix.lower() not in DEMUXERS:
        raise MediaError("Choose an MP4, MOV, WAV, or MP3 file.")
    file_size = path.stat().st_size
    if file_size == 0 or file_size > MAX_UPLOAD_BYTES:
        raise MediaError("The recording must be between 1 byte and 250 MiB.")
    metadata = json.loads(_ffmpeg_run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=format_name,start_time,duration:stream=index,codec_type,codec_name,sample_rate,"
        "channels,start_time,duration,width,height:stream_disposition=attached_pic",
        "-of", "json", *_input_args(path),
    ]))
    streams = metadata.get("streams", [])
    audio = [s for s in streams if s["codec_type"] == "audio"]
    video = [s for s in streams if s["codec_type"] == "video"
             and not s.get("disposition", {}).get("attached_pic")]
    if not audio:
        raise MediaError("The recording has no audio stream.")
    selected = next((s for s in audio if stream_index is None or s["index"] == stream_index), None)
    if selected is None:
        raise MediaError("The selected audio stream does not exist.")
    if channel < 0 or channel >= int(selected.get("channels", 0)):
        raise MediaError("The selected audio channel does not exist.")

    # Map an explicit stream and channel. A downmix could cancel anti-phase evidence.
    base = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", *_input_args(path),
            "-map", f"0:{selected['index']}", "-map_metadata", "-1", "-map_chapters", "-1"]
    raw = _ffmpeg_run([
        *base, "-af", f"pan=mono|c0=c{channel}", "-ar", str(config.sample_rate),
        "-t", str(config.max_duration_s + 1), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
    ])
    signal = np.frombuffer(raw, dtype="<f4")
    if not signal.size or not np.isfinite(signal).all():
        raise MediaError("The audio stream has no usable samples.")
    if signal.size > config.sample_rate * config.max_duration_s:
        raise MediaError(f"Decoded audio exceeds {config.max_duration_s} seconds.")
    source_hash = sha256_file(path)
    extracted_hash = None
    if extract_to is not None:
        extract_to = Path(extract_to).resolve()
        if extract_to == path:
            raise MediaError("Choose an extraction path distinct from the source.")
        _ffmpeg_run([*base, "-n", "-c:a", "pcm_f64le", "-f", "wav", str(extract_to)])
        extracted_hash = sha256_file(extract_to)

    # Record a metadata allowlist. Container tags can contain exact GPS or identity data.
    return signal, {
        "sha256": source_hash,
        "byte_count": file_size,
        "format": metadata["format"].get("format_name"),
        "container_duration_s": _number(metadata["format"].get("duration")),
        "audio_streams": [_stream_record(s) for s in audio],
        "video_streams": [_stream_record(s) for s in video],
        "selected_audio_stream": selected["index"],
        "selected_channel_zero_based": channel,
        "decoded_wave_sha256": hashlib.sha256(raw).hexdigest(),
        "extracted_wav_sha256": extracted_hash,
    }


def _stream_record(stream: dict) -> dict:
    numbers = {"sample_rate", "duration", "start_time"}
    return {
        key: _number(value) if key in numbers else value
        for key, value in stream.items()
        if key in numbers | {"index", "codec_name", "channels", "width", "height"}
    }
