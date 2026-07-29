import gc
import json
import time
from pathlib import Path

from faster_whisper import WhisperModel


# Wklej tutaj dokładną ścieżkę do jednego, wybranego nagrania.
WAV_PATH = Path(
    r"G:\DiscAgent\data\sessions\2026-07-12_22-02-36"
    r"\user_1320777571050459137.wav"
)

# Na CPU zacznij od small i medium.
# large-v3 może działać bardzo długo.
MODELS = [
    "small",
    "medium",
    "large-v3",
]

DEVICE = "cpu"
COMPUTE_TYPE = "int8"


def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    remaining_seconds = total_seconds % 60

    return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"


def transcribe_with_model(
    model_name: str,
    output_dir: Path,
) -> dict:
    print()
    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"Plik: {WAV_PATH}")
    print("Ładowanie modelu...")
    print("=" * 70)

    loading_started = time.perf_counter()

    model = WhisperModel(
        model_name,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
    )

    loading_time = time.perf_counter() - loading_started

    transcription_started = time.perf_counter()

    segments_generator, _ = model.transcribe(
        str(WAV_PATH),
        language="pl",
        task="transcribe",
        beam_size=5,

        # Wyłączamy VAD, ponieważ porównujemy jakość modeli
        # na pełnym, tym samym pliku.
        vad_filter=False,

        condition_on_previous_text=True,
    )

    transcript_lines: list[str] = []
    segments_data: list[dict] = []

    # Transkrypcja rzeczywiście wykonuje się podczas
    # iterowania po generatorze segmentów.
    for segment in segments_generator:
        text = segment.text.strip()

        if not text:
            continue

        line = (
            f"[{format_timestamp(segment.start)}"
            f"–{format_timestamp(segment.end)}] "
            f"{text}"
        )

        transcript_lines.append(line)

        segments_data.append(
            {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": text,
            }
        )

        print(line)

    transcription_time = (
        time.perf_counter() - transcription_started
    )

    txt_path = output_dir / f"{model_name}.txt"

    txt_path.write_text(
        "\n".join(transcript_lines),
        encoding="utf-8",
    )

    result = {
        "model": model_name,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "loading_time_seconds": round(loading_time, 2),
        "transcription_time_seconds": round(
            transcription_time,
            2,
        ),
        "segments_count": len(segments_data),
        "transcript_file": txt_path.name,
        "segments": segments_data,
    }

    # Zwalniamy pamięć przed załadowaniem następnego modelu.
    del model
    gc.collect()

    return result


def main() -> None:
    if not WAV_PATH.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku WAV:\n{WAV_PATH}"
        )

    output_dir = WAV_PATH.parent / "model_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []

    for model_name in MODELS:
        try:
            result = transcribe_with_model(
                model_name=model_name,
                output_dir=output_dir,
            )

            results.append(result)

        except Exception as error:
            print(
                f"Błąd modelu {model_name}: "
                f"{type(error).__name__}: {error}"
            )

            results.append(
                {
                    "model": model_name,
                    "error": str(error),
                }
            )

    summary_path = output_dir / "comparison_results.json"

    summary_path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("Porównanie zakończone")
    print(f"Wyniki: {output_dir}")
    print("=" * 70)

    for result in results:
        if "error" in result:
            print(
                f"{result['model']}: "
                f"BŁĄD — {result['error']}"
            )
        else:
            print(
                f"{result['model']}: "
                f"{result['transcription_time_seconds']} s, "
                f"{result['segments_count']} segmentów"
            )


if __name__ == "__main__":
    main()