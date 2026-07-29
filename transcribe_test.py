from pathlib import Path

from faster_whisper import WhisperModel


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "data" / "sessions"


def find_newest_wav() -> Path:
    """
    Znajduje najnowszy plik WAV we wszystkich katalogach sesji.
    """

    wav_files = list(SESSIONS_DIR.rglob("*.wav"))

    if not wav_files:
        raise FileNotFoundError(
            f"Nie znaleziono plików WAV w katalogu: {SESSIONS_DIR}"
        )

    return max(
        wav_files,
        key=lambda path: path.stat().st_mtime,
    )


def format_timestamp(seconds: float) -> str:
    """
    Zamienia czas w sekundach na format MM:SS.
    """

    total_seconds = int(seconds)
    minutes = total_seconds // 60
    remaining_seconds = total_seconds % 60

    return f"{minutes:02d}:{remaining_seconds:02d}"


def main() -> None:
    wav_path = find_newest_wav()

    print("=" * 60)
    print(f"Transkrybowany plik: {wav_path}")
    print("Ładowanie modelu...")
    print("=" * 60)

    # Na początek używamy małego modelu,
    # aby sprawdzić cały mechanizm na praktycznie każdym komputerze.
    model = WhisperModel(
        "small",
        device="cpu",
        compute_type="int8",
    )

    segments, info = model.transcribe(
        str(wav_path),
        language="pl",
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )

    print(f"Rozpoznany język: {info.language}")
    print(f"Prawdopodobieństwo języka: {info.language_probability:.2f}")
    print("-" * 60)

    transcript_lines: list[str] = []

    for segment in segments:
        text = segment.text.strip()

        if not text:
            continue

        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)

        line = f"[{start}–{end}] {text}"

        transcript_lines.append(line)
        print(line)

    output_path = wav_path.with_suffix(".txt")

    output_path.write_text(
        "\n".join(transcript_lines),
        encoding="utf-8",
    )

    print("-" * 60)
    print(f"Zapisano transkrypt: {output_path}")

    if not transcript_lines:
        print(
            "Model nie wykrył mowy. Sprawdź, czy WAV zawiera słyszalne audio."
        )


if __name__ == "__main__":
    main()