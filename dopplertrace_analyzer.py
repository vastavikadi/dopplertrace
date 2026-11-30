"""Standalone DopplerTrace CLI. Run with --help for supported inputs."""

import argparse
import json
from pathlib import Path
import sys

from backend.aircraft.adsb_loader import Receiver
from backend.core.clock import AudioClock
from backend.core.config import AnalysisConfig
from backend.engine import analyze
from backend.reports import write_artifacts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="MP4, MOV, WAV, or MP3 recording")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Artifact directory")
    parser.add_argument("--extract-audio", action="store_true", help="Save native-rate decoded audio")
    parser.add_argument("--stream", type=int, help="Audio stream index as shown by ffprobe")
    parser.add_argument("--channel", type=int, default=0, help="Zero-based channel index")
    parser.add_argument("--sound-speed", type=float, default=343, metavar="M/S")
    parser.add_argument("--flight-csv", type=Path, help="Normalized or OpenSky historical flight positions")
    parser.add_argument("--receiver", type=Path, help="JSON containing known receiver and clock details")
    parser.add_argument("--event-csv", type=Path, help="CSV of independently logged audible arrival times")
    parser.add_argument("--event-clock", type=Path, help="JSON containing the recording clock for event-only analysis")
    parser.add_argument("--reference", type=Path, help="Trusted media from the same recording")
    parser.add_argument("--reference-offset-s", type=float, default=0.0,
                        help="Where the first reference audio sample falls on the analyzed timeline")
    args = parser.parse_args(argv)
    try:
        outputs = {"waveform.png", "spectrogram.png", "doppler.png", "report.json"}
        if args.extract_audio:
            outputs.add("extracted.wav")
        targets = {(args.out / name).resolve() for name in outputs}
        sources = (args.input, args.flight_csv, args.receiver, args.event_csv, args.event_clock, args.reference)
        if any(path is not None and path.resolve() in targets for path in sources):
            parser.error("Use a separate output directory to preserve the inputs.")
        args.out.mkdir(parents=True, exist_ok=True)
        receiver_data = json.loads(args.receiver.read_text(encoding="utf-8-sig")) if args.receiver else None
        receiver = Receiver(**receiver_data) if args.receiver else None
        event_clock = AudioClock(**json.loads(args.event_clock.read_text(encoding="utf-8-sig"))) if args.event_clock else None
        result = analyze(
            args.input, config=AnalysisConfig(speed_of_sound_m_s=args.sound_speed),
            stream_index=args.stream, channel=args.channel,
            extract_to=args.out / "extracted.wav" if args.extract_audio else None,
            flight_csv=args.flight_csv, receiver=receiver,
            event_csv=args.event_csv, event_clock=event_clock,
            reference=args.reference, reference_offset_s=args.reference_offset_s,
        )
        write_artifacts(result, args.out)
    except (OSError, ValueError, TypeError) as exc:
        print(f"DopplerTrace: {exc}", file=sys.stderr)
        return 2
    print(f"Saved waveform, spectrogram, Doppler plots, and report to {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
