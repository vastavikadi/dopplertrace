import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

import numpy as np

from ..core.audio_extractor import sha256_file
from ..core.clock import parse_audio_start, validate_uncertainty

MAX_TRACK_BYTES = 8 * 1024 * 1024
MAX_POSITION_AGE_S = 15.0
NORMALIZED_FIELDS = ("flight_id", "timestamp_utc_s", "latitude", "longitude", "altitude_m")
OPENSKY_FIELDS = ("icao24", "time", "lastposupdate", "lat", "lon", "geoaltitude", "onground")


@dataclass(frozen=True)
class Receiver:
    latitude: float
    longitude: float
    altitude_m: float
    audio_start_utc: str
    clock_uncertainty_s: float = 0.0

    def __post_init__(self):
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180
                and -500 <= self.altitude_m <= 9000):
            raise ValueError("Enter valid receiver coordinates and ellipsoidal altitude in metres.")
        parse_audio_start(self.audio_start_utc)
        validate_uncertainty(self.clock_uncertainty_s)

    @property
    def start_epoch_s(self):
        return parse_audio_start(self.audio_start_utc)


@dataclass
class Track:
    utc_s: np.ndarray
    positions: np.ndarray


@dataclass
class FlightInput:
    tracks: list[Track]
    sha256: str
    input_format: str
    counts: dict[str, int]


def _position(instant, lat, lon, altitude):
    values = time, latitude, longitude, height = tuple(float(v) for v in (instant, lat, lon, altitude))
    if not (isfinite(time) and abs(time) < 1e11 and -90 <= latitude <= 90
            and -180 <= longitude <= 180 and -500 <= height <= 35_000):
        raise ValueError("Invalid position.")
    return values


def _opensky_row(row):
    icao = (row["icao24"] or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{6}", icao):
        raise ValueError("Invalid ICAO24.")
    ground = (row["onground"] or "").strip().lower()
    if ground == "true":
        return icao, None, "ground_rows"
    if ground != "false":
        raise ValueError("Missing ground status.")
    position = _position(row["lastposupdate"], row["lat"], row["lon"], row["geoaltitude"])
    age = float(row["time"]) - position[0]
    # Position updates may carry subsecond precision while the snapshot is in whole seconds.
    if not -0.999999 <= age <= MAX_POSITION_AGE_S:
        return icao, None, "stale_or_future_rows"
    return icao, position, None


def load_flight_input(path: Path) -> FlightInput:
    """Read a normalized track CSV or an OpenSky historical state-vector export."""
    if path.stat().st_size > MAX_TRACK_BYTES:
        raise ValueError("The flight-track CSV exceeds 8 MiB.")
    flights = {}
    counts = dict.fromkeys((
        "input_rows", "ground_rows", "stale_or_future_rows", "invalid_rows", "duplicates",
        "conflicting_timestamps", "short_track_samples", "usable_position_samples",
    ), 0)
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            fields = rows.fieldnames or []
            if len(set(fields)) != len(fields):
                raise ValueError("Flight-track CSV has duplicate headers.")
            if set(NORMALIZED_FIELDS).issubset(fields):
                input_format = "normalized_wgs84"
            elif set(OPENSKY_FIELDS).issubset(fields):
                input_format = "opensky_state_vectors_data4"
            else:
                raise ValueError(
                    "Flight-track CSV needs these columns for normalized data "
                    + ", ".join(NORMALIZED_FIELDS) + " or OpenSky data " + ", ".join(OPENSKY_FIELDS) + "."
                )
            for index, row in enumerate(rows, start=2):
                if index > 100_001:
                    raise ValueError("Flight-track CSV is limited to 100,000 position samples.")
                counts["input_rows"] += 1
                try:
                    if input_format == "opensky_state_vectors_data4":
                        identifier, position, excluded = _opensky_row(row)
                        if excluded:
                            counts[excluded] += 1
                            continue
                    else:
                        identifier = (row["flight_id"] or "").strip()
                        if not identifier:
                            raise ValueError("Missing identifier.")
                        position = _position(*(row[key] for key in NORMALIZED_FIELDS[1:]))
                except (ValueError, TypeError) as exc:
                    if input_format == "opensky_state_vectors_data4":
                        counts["invalid_rows"] += 1
                        continue
                    raise ValueError(f"Invalid timestamp or position in flight-track row {index}.") from exc
                fixes = flights.setdefault(identifier, {})
                positions = fixes.setdefault(position[0], set())
                if position[1:] in positions:
                    counts["duplicates"] += 1
                positions.add(position[1:])
                if len(flights) > 128:
                    raise ValueError("Flight-track CSV is limited to 128 aircraft identifiers.")
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Flight-track data must be a UTF-8 CSV.") from exc
    tracks = []
    for key in sorted(flights):
        clean = []
        for instant, positions in sorted(flights[key].items()):
            if len(positions) > 1:
                if input_format == "normalized_wgs84":
                    raise ValueError("A flight has conflicting positions at the same timestamp.")
                counts["conflicting_timestamps"] += 1
                continue
            clean.append((instant, *next(iter(positions))))
        if len(clean) < 4:
            counts["short_track_samples"] += len(clean)
            continue
        rows = np.asarray(clean)
        tracks.append(Track(rows[:, 0], rows[:, 1:]))
        counts["usable_position_samples"] += len(clean)
    if not tracks and input_format == "normalized_wgs84":
        raise ValueError("Supply at least four distinct position samples for one flight.")
    return FlightInput(tracks, sha256_file(path), input_format, counts)


def load_tracks(path: Path) -> tuple[list[Track], str]:
    """Return position arrays and source hash for Python callers."""
    parsed = load_flight_input(path)
    return parsed.tracks, parsed.sha256
