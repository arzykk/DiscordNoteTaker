from __future__ import annotations

import json
import re
import sys
import wave
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "data" / "sessions"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def find_newest_session() -> Path:
    sessions = [
        directory
        for directory in SESSIONS_DIR.iterdir()
        if (
            directory.is_dir()
            and (directory / "audio_timeline.json").exists()
            and (directory / "transcript_by_user.json").exists()
        )
    ]

    if not sessions:
        raise FileNotFoundError(
            "Nie znaleziono sesji zawierającej timeline "
            "i transkrypcję per użytkownik."
        )

    return max(
        sessions,
        key=lambda directory: directory.stat().st_mtime,
    )


def format_timestamp(milliseconds: int) -> str:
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


def get_bytes_per_second(wav_path: Path) -> int:
    with wave.open(str(wav_path), "rb") as wav_file:
        return (
            wav_file.getframerate()
            * wav_file.getnchannels()
            * wav_file.getsampwidth()
        )


def get_pcm_size(wav_path: Path) -> int:
    with wave.open(str(wav_path), "rb") as wav_file:
        return (
            wav_file.getnframes()
            * wav_file.getnchannels()
            * wav_file.getsampwidth()
        )


def find_event(
    events: list[dict[str, Any]],
    local_byte_position: int,
) -> dict[str, Any] | None:
    """
    Znajduje wypowiedź zawierającą wskazane miejsce
    w lokalnym WAV-ie użytkownika.
    """

    for event in events:
        start_byte = int(event["local_start_byte"])
        end_byte = int(event["local_end_byte"])

        if start_byte <= local_byte_position < end_byte:
            return event

    if not events:
        return None

    # Timestamp Whispera może minimalnie wychodzić poza granicę
    # zdarzenia. W takiej sytuacji wybieramy najbliższe.
    return min(
        events,
        key=lambda event: min(
            abs(
                local_byte_position
                - int(event["local_start_byte"])
            ),
            abs(
                local_byte_position
                - int(event["local_end_byte"])
            ),
        ),
    )


def normalize_text(parts: list[str]) -> str:
    text = "".join(parts).strip()

    text = re.sub(
        r"\s+([,.;:!?])",
        r"\1",
        text,
    )

    text = re.sub(r"\s+", " ", text)

    return text


def build_merged_transcript(
    session_dir: Path,
) -> tuple[Path, Path]:
    transcript_data = load_json(
        session_dir / "transcript_by_user.json"
    )

    timeline_data = load_json(
        session_dir / "audio_timeline.json"
    )

    timeline_events = timeline_data.get("events", [])

    if not timeline_events:
        raise ValueError(
            "audio_timeline.json nie zawiera wypowiedzi."
        )

    utterances: dict[
        tuple[str, int],
        dict[str, Any],
    ] = {}

    for user in transcript_data.get("users", []):
        user_id = str(user["user_id"])
        display_name = user.get(
            "display_name",
            f"Użytkownik {user_id}",
        )

        wav_path = session_dir / user["wav_file"]

        if not wav_path.exists():
            print(f"Pomijam — brak pliku: {wav_path.name}")
            continue

        bytes_per_second = get_bytes_per_second(
            wav_path
        )

        user_events = sorted(
            [
                event
                for event in timeline_events
                if str(event["user_id"]) == user_id
            ],
            key=lambda event: int(
                event["local_start_byte"]
            ),
        )

        if not user_events:
            print(
                f"Brak timeline dla użytkownika "
                f"{display_name} ({user_id})."
            )
            continue

        expected_pcm_size = max(
            int(event["local_end_byte"])
            for event in user_events
        )

        actual_pcm_size = get_pcm_size(wav_path)

        difference = abs(
            actual_pcm_size - expected_pcm_size
        )

        print(
            f"{display_name}: WAV={actual_pcm_size} B, "
            f"timeline={expected_pcm_size} B, "
            f"różnica={difference} B"
        )

        for segment in user.get("segments", []):
            words = segment.get("words", [])

            if not words:
                print(
                    f"Segment użytkownika {display_name} "
                    f"nie ma timestampów słów."
                )
                continue

            for word in words:
                local_start_seconds = float(
                    word["start"]
                )
                local_end_seconds = float(
                    word["end"]
                )

                local_middle_seconds = (
                    local_start_seconds
                    + local_end_seconds
                ) / 2

                local_middle_byte = round(
                    local_middle_seconds
                    * bytes_per_second
                )

                event = find_event(
                    events=user_events,
                    local_byte_position=local_middle_byte,
                )

                if event is None:
                    continue

                event_start_byte = int(
                    event["local_start_byte"]
                )

                word_start_byte = round(
                    local_start_seconds
                    * bytes_per_second
                )

                word_end_byte = round(
                    local_end_seconds
                    * bytes_per_second
                )

                relative_start_ms = round(
                    (
                        word_start_byte
                        - event_start_byte
                    )
                    / bytes_per_second
                    * 1000
                )

                relative_end_ms = round(
                    (
                        word_end_byte
                        - event_start_byte
                    )
                    / bytes_per_second
                    * 1000
                )

                global_start_ms = (
                    int(event["global_start_ms"])
                    + max(0, relative_start_ms)
                )

                global_end_ms = (
                    int(event["global_start_ms"])
                    + max(0, relative_end_ms)
                )

                sequence = int(event["sequence"])
                key = (user_id, sequence)

                if key not in utterances:
                    utterances[key] = {
                        "speaker_id": user_id,
                        "speaker_name": display_name,
                        "event_sequence": sequence,
                        "start_ms": global_start_ms,
                        "end_ms": global_end_ms,
                        "text_parts": [],
                    }

                utterance = utterances[key]

                utterance["start_ms"] = min(
                    utterance["start_ms"],
                    global_start_ms,
                )

                utterance["end_ms"] = max(
                    utterance["end_ms"],
                    global_end_ms,
                )

                utterance["text_parts"].append(
                    word["word"]
                )

    merged_segments: list[dict[str, Any]] = []

    for utterance in utterances.values():
        text = normalize_text(
            utterance.pop("text_parts")
        )

        if not text:
            continue

        utterance["text"] = text
        merged_segments.append(utterance)

    merged_segments.sort(
        key=lambda segment: (
            segment["start_ms"],
            segment["speaker_id"],
            segment["event_sequence"],
        )
    )

    json_path = (
        session_dir / "transcript_merged.json"
    )

    json_path.write_text(
        json.dumps(
            {
                "session_id": session_dir.name,
                "source": (
                    "full_user_transcriptions_"
                    "mapped_to_audio_timeline"
                ),
                "segments": merged_segments,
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

    for segment in merged_segments:
        markdown_lines.extend(
            [
                (
                    f"**[{format_timestamp(segment['start_ms'])}] "
                    f"{segment['speaker_name']}:**"
                ),
                "",
                segment["text"],
                "",
            ]
        )

    markdown_path = (
        session_dir / "transcript_merged.md"
    )

    markdown_path.write_text(
        "\n".join(markdown_lines),
        encoding="utf-8",
    )

    print("=" * 60)
    print(f"Zapisano: {json_path}")
    print(f"Zapisano: {markdown_path}")
    print(
        f"Liczba chronologicznych wypowiedzi: "
        f"{len(merged_segments)}"
    )

    return json_path, markdown_path


def main() -> None:
    if len(sys.argv) > 1:
        session_dir = Path(sys.argv[1])
    else:
        session_dir = find_newest_session()

    if not session_dir.is_absolute():
        session_dir = BASE_DIR / session_dir

    build_merged_transcript(session_dir)


if __name__ == "__main__":
    main()