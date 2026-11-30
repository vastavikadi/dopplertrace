from dataclasses import dataclass
from datetime import datetime


def parse_audio_start(value: str) -> float:
    """Return the explicitly supplied first-sample time as Unix seconds."""
    try:
        instant = datetime.fromisoformat(value)
        if instant.utcoffset() is None:
            raise ValueError
        return instant.timestamp()
    except (ValueError, OverflowError, OSError, TypeError) as exc:
        raise ValueError("Audio start must be an ISO 8601 timestamp with a UTC offset.") from exc


def validate_uncertainty(value: float) -> None:
    if not 0 <= value <= 10:
        raise ValueError("Audio clock uncertainty must be between 0 and 10 seconds.")


@dataclass(frozen=True)
class AudioClock:
    audio_start_utc: str
    clock_uncertainty_s: float = 0.0

    def __post_init__(self):
        parse_audio_start(self.audio_start_utc)
        validate_uncertainty(self.clock_uncertainty_s)

    @property
    def start_epoch_s(self):
        return parse_audio_start(self.audio_start_utc)
