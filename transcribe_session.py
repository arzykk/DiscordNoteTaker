import json
import os
import re
from pathlib import Path

from faster_whisper import WhisperModel


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "data" / "sessions"

MODEL_SIZE = os.getenv("WHISPER_MODEL", "medium")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    """
    Ładuje model przy pierwszej transkrypcji.
    Kolejne sesje korzystają z tego samego modelu.
    """

    global _model

    if _model is None:
        print(
            f"Ładowanie modelu: {MODEL_SIZE}, "
            f"device={DEVICE}, compute_type={COMPUTE_TYPE}"
        )

        _model = WhisperModel(
            MODEL_SIZE,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
        )

    return _model

def load_participant_names(
    session_dir: Path,
) -> dict[str, str]:
    """
    Zwraca mapę:
    Discord user ID -> wyświetlana nazwa użytkownika.
    """

    session_json_path = session_dir / "session.json"

    if not session_json_path.exists():
        return {}

    try:
        session_data = json.loads(
            session_json_path.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, OSError) as error:
        print(f"Nie udało się odczytać session.json: {error}")
        return {}

    result: dict[str, str] = {}

    for participant in session_data.get("participants", []):
        user_id = str(participant.get("user_id", ""))
        display_name = participant.get(
            "display_name",
            f"Użytkownik {user_id}",
        )

        if user_id:
            result[user_id] = display_name

    return result

def find_newest_session() -> Path:
    """
    Znajduje najnowszy katalog sesji zawierający przynajmniej jeden WAV.
    """

    if not SESSIONS_DIR.exists():
        raise FileNotFoundError(
            f"Nie istnieje katalog sesji: {SESSIONS_DIR}"
        )

    sessions_with_audio = [
        directory
        for directory in SESSIONS_DIR.iterdir()
        if directory.is_dir() and list(directory.glob("*.wav"))
    ]

    if not sessions_with_audio:
        raise FileNotFoundError(
            "Nie znaleziono żadnej sesji zawierającej pliki WAV."
        )

    return max(
        sessions_with_audio,
        key=lambda directory: directory.stat().st_mtime,
    )


def extract_user_id(wav_path: Path) -> str:
    """
    Pobiera ID użytkownika z nazwy user_123456789.wav.
    """

    match = re.search(r"user_(\d+)", wav_path.stem)

    if match:
        return match.group(1)

    return wav_path.stem


def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    remaining_seconds = total_seconds % 60

    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"


def transcribe_file(
    model: WhisperModel,
    wav_path: Path,
) -> list[dict]:
    """
    Transkrybuje pełny plik WAV jednego użytkownika.

    Zwraca:
    - segmenty tekstu,
    - timestamp początku i końca segmentu,
    - timestampy każdego rozpoznanego słowa,
    - prawdopodobieństwo rozpoznania słowa.

    Pełny plik użytkownika jest transkrybowany jako całość,
    dzięki czemu Whisper zachowuje kontekst wypowiedzi.
    """

    print("-" * 60)
    print(f"Transkrypcja: {wav_path.name}")

    segments_generator, info = model.transcribe(
        str(wav_path),

        # Wymuszamy język polski.
        language="pl",

        # Model ma przepisywać wypowiedź, a nie tłumaczyć jej.
        task="transcribe",

        # Większa liczba ścieżek wyszukiwania może poprawić jakość,
        # kosztem dłuższego czasu działania.
        beam_size=5,

        # Nie używamy dodatkowego VAD, ponieważ WAV jest już
        # poprawnie nagrany, a VAD może ucinać ciche głoski.
        vad_filter=False,

        # Whisper wykorzystuje wcześniejszy tekst jako kontekst
        # dla kolejnych części nagrania.
        condition_on_previous_text=True,

        # Kluczowa opcja potrzebna do późniejszego ułożenia
        # rozmowy chronologicznie.
        word_timestamps=True,
    )

    print(
        f"Język: {info.language}, "
        f"prawdopodobieństwo: "
        f"{info.language_probability:.3f}"
    )

    transcript_segments: list[dict] = []

    # segments_generator jest generatorem.
    # Faktyczna transkrypcja wykonuje się podczas tej pętli.
    for segment in segments_generator:
        segment_text = segment.text.strip()

        if not segment_text:
            continue

        words: list[dict] = []

        # Przy word_timestamps=True segment.words powinno
        # zawierać osobne słowa wraz z ich czasem.
        for word in segment.words or []:
            word_text = word.word

            # Nie stosujemy strip() dla pojedynczego słowa.
            # Faster-whisper często przechowuje spację na początku,
            # np. " przygotować". Jest ona później potrzebna
            # przy poprawnym składaniu całego zdania.
            if not word_text:
                continue

            words.append(
                {
                    "start": round(float(word.start), 3),
                    "end": round(float(word.end), 3),
                    "word": word_text,
                    "probability": round(
                        float(
                            getattr(
                                word,
                                "probability",
                                0.0,
                            )
                        ),
                        3,
                    ),
                }
            )

        transcript_segment = {
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": segment_text,
            "words": words,
        }

        transcript_segments.append(
            transcript_segment
        )

        print(
            f"[{format_timestamp(segment.start)}"
            f"–{format_timestamp(segment.end)}] "
            f"{segment_text}"
        )

        print(
            f"  Liczba słów z timestampami: "
            f"{len(words)}"
        )

    print(
        f"Liczba segmentów: "
        f"{len(transcript_segments)}"
    )

    return transcript_segments


def save_user_transcript(
    wav_path: Path,
    segments: list[dict],
) -> Path:
    """
    Zapisuje transkrypt konkretnego użytkownika obok pliku WAV.
    """

    output_path = wav_path.with_suffix(".txt")

    lines = [
        (
            f"[{format_timestamp(segment['start'])}"
            f"–{format_timestamp(segment['end'])}] "
            f"{segment['text']}"
        )
        for segment in segments
    ]

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return output_path

def process_session(
    session_dir: Path,
) -> tuple[Path, Path]:
    wav_files = sorted(session_dir.glob("*.wav"))

    if not wav_files:
        raise FileNotFoundError(
            f"Brak plików WAV w sesji: {session_dir}"
        )

    participant_names = load_participant_names(session_dir)
    model = get_model()

    users: list[dict] = []

    for wav_path in wav_files:
        user_id = extract_user_id(wav_path)

        display_name = participant_names.get(
            user_id,
            f"Użytkownik {user_id}",
        )

        segments = transcribe_file(
            model=model,
            wav_path=wav_path,
        )

        transcript_path = save_user_transcript(
            wav_path=wav_path,
            segments=segments,
        )

        users.append(
            {
                "user_id": user_id,
                "display_name": display_name,
                "wav_file": wav_path.name,
                "transcript_file": transcript_path.name,
                "segments": segments,
            }
        )

    # Zachowujemy wersję pogrupowaną jako materiał diagnostyczny.
    save_session_outputs(
        session_dir=session_dir,
        users=users,
    )

    # Tworzymy wersję chronologiczną bez ponownego
    # transkrybowania krótkich fragmentów.
    from merge_transcripts import build_merged_transcript

    merged_json_path, merged_markdown_path = (
        build_merged_transcript(session_dir)
    )

    return merged_json_path, merged_markdown_path

def save_session_outputs(
    session_dir: Path,
    users: list[dict],
) -> tuple[Path, Path]:
    """
    Zapisuje zbiorczy JSON i Markdown całej sesji.
    """

    json_output = session_dir / "transcript_by_user.json"

    json_output.write_text(
        json.dumps(
            {
                "session_id": session_dir.name,
                "users": users,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    markdown_lines = [
        f"# Transkrypt sesji {session_dir.name}",
        "",
    ]

    for user in users:
        markdown_lines.append(
            f"## {user['display_name']}"
        )
        markdown_lines.append("")

        if not user["segments"]:
            markdown_lines.append(
                "_Nie rozpoznano żadnej wypowiedzi._"
            )
            markdown_lines.append("")
            continue

        for segment in user["segments"]:
            markdown_lines.append(
                f"**[{format_timestamp(segment['start'])}"
                f"–{format_timestamp(segment['end'])}]** "
                f"{segment['text']}"
            )

        markdown_lines.append("")

    markdown_output = session_dir / "transcript_by_user.md"

    markdown_output.write_text(
        "\n".join(markdown_lines),
        encoding="utf-8",
    )

    print("=" * 60)
    print(f"Zapisano JSON: {json_output}")
    print(f"Zapisano Markdown: {markdown_output}")

    return json_output, markdown_output


def main() -> None:
    session_dir = find_newest_session()
    process_session(session_dir)


if __name__ == "__main__":
    main()