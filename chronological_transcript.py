from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "data" / "sessions"

MIN_EVENT_DURATION_MS = 250


def format_timestamp_ms(milliseconds: int) -> str:
    """
    Zamienia czas w milisekundach na HH:MM:SS.mmm.
    """

    milliseconds = max(0, milliseconds)

    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000

    minutes = milliseconds // 60_000
    milliseconds %= 60_000

    seconds = milliseconds // 1000
    milliseconds %= 1000

    return (
        f"{hours:02d}:{minutes:02d}:"
        f"{seconds:02d}.{milliseconds:03d}"
    )


def find_newest_session_with_timeline() -> Path:
    """
    Znajduje najnowszą sesję zawierającą audio_timeline.json.
    """

    if not SESSIONS_DIR.exists():
        raise FileNotFoundError(
            f"Nie istnieje katalog sesji: {SESSIONS_DIR}"
        )

    sessions = [
        directory
        for directory in SESSIONS_DIR.iterdir()
        if (
            directory.is_dir()
            and (directory / "audio_timeline.json").exists()
        )
    ]

    if not sessions:
        raise FileNotFoundError(
            "Nie znaleziono sesji z audio_timeline.json."
        )

    return max(
        sessions,
        key=lambda directory: directory.stat().st_mtime,
    )


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku: {path}")

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def load_participant_names(
    session_dir: Path,
) -> dict[str, str]:
    """
    Tworzy mapę Discord user ID -> display name.

    Odczytuje zarówno osoby obecne na początku,
    jak i osoby faktycznie nagrane.
    """

    session_path = session_dir / "session.json"

    if not session_path.exists():
        return {}

    session_data = load_json(session_path)

    names: dict[str, str] = {}

    for key in ("participants_at_start", "participants"):
        for participant in session_data.get(key, []):
            user_id = str(participant.get("user_id", ""))

            if not user_id:
                continue

            display_name = participant.get(
                "display_name",
                f"Użytkownik {user_id}",
            )

            names[user_id] = display_name

    return names


def extract_wav_fragment(
    source_path: Path,
    output_path: Path,
    local_start_byte: int,
    local_end_byte: int,
) -> float:
    """
    Wycina z WAV-a fragment określony pozycjami surowego PCM.

    Zwraca długość utworzonego fragmentu w sekundach.
    """

    with wave.open(str(source_path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        total_frames = source.getnframes()

        bytes_per_frame = channels * sample_width

        if bytes_per_frame <= 0:
            raise ValueError(
                f"Nieprawidłowa szerokość ramki: {source_path}"
            )

        start_frame = max(
            0,
            local_start_byte // bytes_per_frame,
        )

        # Zaokrąglenie w górę, aby nie uciąć ostatniej ramki.
        end_frame = (
            local_end_byte + bytes_per_frame - 1
        ) // bytes_per_frame

        end_frame = min(end_frame, total_frames)

        if end_frame <= start_frame:
            return 0.0

        frame_count = end_frame - start_frame

        source.setpos(start_frame)
        frames = source.readframes(frame_count)

        with wave.open(str(output_path), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(sample_width)
            output.setframerate(sample_rate)
            output.setcomptype(
                source.getcomptype(),
                source.getcompname(),
            )
            output.writeframes(frames)

    return frame_count / sample_rate


def transcribe_event(
    model: WhisperModel,
    event_wav_path: Path,
    event: dict[str, Any],
    display_name: str,
) -> list[dict[str, Any]]:
    """
    Transkrybuje jedną wypowiedź i przelicza jej timestampy
    na czas względem całego spotkania.
    """

    event_global_start_ms = int(
        event["global_start_ms"]
    )

    segments_generator, _ = model.transcribe(
        str(event_wav_path),
        language="pl",
        task="transcribe",
        beam_size=5,

        # Timeline już wydzielił wypowiedź.
        # Ponowne użycie VAD mogłoby wyciąć ciche głoski.
        vad_filter=False,

        # Każda wypowiedź jest osobnym plikiem.
        condition_on_previous_text=False,
    )

    results: list[dict[str, Any]] = []

    # Transkrypcja faster-whisper wykonuje się podczas
    # iterowania po generatorze segmentów.
    for segment in segments_generator:
        text = segment.text.strip()

        if not text:
            continue

        global_start_ms = (
            event_global_start_ms
            + round(segment.start * 1000)
        )

        global_end_ms = (
            event_global_start_ms
            + round(segment.end * 1000)
        )

        results.append(
            {
                "speaker_id": str(event["user_id"]),
                "speaker_name": display_name,
                "start_ms": global_start_ms,
                "end_ms": global_end_ms,
                "text": text,
                "event_sequence": event["sequence"],
                "source_file": event_wav_path.name,
            }
        )

    return results


def save_merged_outputs(
    session_dir: Path,
    segments: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """
    Zapisuje chronologiczny JSON i Markdown.
    """

    segments.sort(
        key=lambda segment: (
            segment["start_ms"],
            segment["speaker_id"],
            segment["event_sequence"],
        )
    )

    json_path = session_dir / "transcript_merged.json"

    json_path.write_text(
        json.dumps(
            {
                "session_id": session_dir.name,
                "segments": segments,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    markdown_lines = [
        f"# Transkrypt spotkania {session_dir.name}",
        "",
    ]

    for segment in segments:
        timestamp = format_timestamp_ms(
            segment["start_ms"]
        )

        markdown_lines.extend(
            [
                (
                    f"**[{timestamp}] "
                    f"{segment['speaker_name']}:**"
                ),
                "",
                segment["text"],
                "",
            ]
        )

    markdown_path = session_dir / "transcript_merged.md"

    markdown_path.write_text(
        "\n".join(markdown_lines),
        encoding="utf-8",
    )

    return json_path, markdown_path


def build_chronological_transcript(
    session_dir: Path,
    model: WhisperModel,
) -> tuple[Path, Path]:
    """
    Tworzy chronologiczny transkrypt wskazanej sesji.
    """

    timeline_path = session_dir / "audio_timeline.json"
    timeline_data = load_json(timeline_path)

    events = timeline_data.get("events", [])

    if not events:
        raise ValueError(
            "audio_timeline.json nie zawiera żadnych wypowiedzi."
        )

    participant_names = load_participant_names(
        session_dir
    )

    events = sorted(
        events,
        key=lambda event: (
            int(event["global_start_ms"]),
            str(event["user_id"]),
            int(event["sequence"]),
        ),
    )

    event_audio_dir = session_dir / "timeline_segments"
    event_audio_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged_segments: list[dict[str, Any]] = []

    print("=" * 60)
    print("Tworzenie transkryptu chronologicznego")
    print(f"Sesja: {session_dir}")
    print(f"Liczba zdarzeń: {len(events)}")
    print("=" * 60)

    for event_index, event in enumerate(
        events,
        start=1,
    ):
        user_id = str(event["user_id"])

        display_name = participant_names.get(
            user_id,
            f"Użytkownik {user_id}",
        )

        source_wav = (
            session_dir / f"user_{user_id}.wav"
        )

        if not source_wav.exists():
            print(
                f"Pomijam zdarzenie {event_index}: "
                f"brak pliku {source_wav.name}"
            )
            continue

        event_wav_path = event_audio_dir / (
            f"event_{event_index:04d}_"
            f"user_{user_id}_"
            f"sequence_{event['sequence']}.wav"
        )

        duration_seconds = extract_wav_fragment(
            source_path=source_wav,
            output_path=event_wav_path,
            local_start_byte=int(
                event["local_start_byte"]
            ),
            local_end_byte=int(
                event["local_end_byte"]
            ),
        )

        duration_ms = round(duration_seconds * 1000)

        if duration_ms < MIN_EVENT_DURATION_MS:
            print(
                f"Pomijam bardzo krótki fragment "
                f"{event_wav_path.name}: {duration_ms} ms"
            )

            event_wav_path.unlink(
                missing_ok=True
            )
            continue

        print(
            f"[{event_index}/{len(events)}] "
            f"{display_name}, "
            f"{format_timestamp_ms(int(event['global_start_ms']))}, "
            f"{duration_seconds:.2f} s"
        )

        event_segments = transcribe_event(
            model=model,
            event_wav_path=event_wav_path,
            event=event,
            display_name=display_name,
        )

        merged_segments.extend(event_segments)

    if not merged_segments:
        raise ValueError(
            "Model nie utworzył żadnych segmentów tekstowych."
        )

    json_path, markdown_path = save_merged_outputs(
        session_dir=session_dir,
        segments=merged_segments,
    )

    print("=" * 60)
    print(f"Zapisano JSON: {json_path}")
    print(f"Zapisano Markdown: {markdown_path}")
    print("=" * 60)

    return json_path, markdown_path


def main() -> None:
    if len(sys.argv) > 1:
        session_dir = Path(sys.argv[1])
    else:
        session_dir = find_newest_session_with_timeline()

    if not session_dir.is_absolute():
        session_dir = BASE_DIR / session_dir

    # Import lokalny, żeby uniknąć problemów z importami
    # podczas uruchamiania głównego bota.
    from transcribe_session import get_model

    model = get_model()

    build_chronological_transcript(
        session_dir=session_dir,
        model=model,
    )


if __name__ == "__main__":
    main()