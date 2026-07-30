from datetime import datetime
from pathlib import Path

from analysis.llm_service import LlmService
from analysis.prompts import (
    CUSTOM_PROMPT,
    NEXT_MEETING_PROMPT,
    SUMMARY_PROMPT,
)


class AnalysisService:
    def __init__(self, llm_service: LlmService) -> None:
        self.llm_service = llm_service

    @staticmethod
    def load_transcript(session_dir: Path) -> str:
        transcript_path = (
            session_dir / "transcript_merged.md"
        )

        if not transcript_path.exists():
            raise FileNotFoundError(
                f"Nie znaleziono transkryptu: "
                f"{transcript_path}"
            )

        transcript = transcript_path.read_text(
            encoding="utf-8"
        ).strip()

        if not transcript:
            raise ValueError(
                "Transkrypt jest pusty."
            )

        return transcript

    def analyze(
        self,
        session_dir: Path,
        action: str,
        custom_instruction: str | None = None,
    ) -> Path:
        transcript = self.load_transcript(session_dir)

        analysis_dir = session_dir / "analysis"
        analysis_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if action == "summary":
            prompt = SUMMARY_PROMPT.format(
                transcript=transcript
            )
            output_path = analysis_dir / "summary.md"

        elif action == "next_meeting":
            prompt = NEXT_MEETING_PROMPT.format(
                transcript=transcript
            )
            output_path = (
                analysis_dir / "next_meeting_scope.md"
            )

        elif action == "custom":
            if not custom_instruction:
                raise ValueError(
                    "Brak instrukcji dla własnej analizy."
                )

            prompt = CUSTOM_PROMPT.format(
                instruction=custom_instruction,
                transcript=transcript,
            )

            timestamp = datetime.now().strftime(
                "%Y-%m-%d_%H-%M-%S"
            )

            output_path = (
                analysis_dir
                / f"custom_{timestamp}.md"
            )

        else:
            raise ValueError(
                f"Nieznany rodzaj analizy: {action}"
            )

        result = self.llm_service.generate(prompt)

        output_path.write_text(
            result,
            encoding="utf-8",
        )

        return output_path

