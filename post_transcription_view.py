from pathlib import Path
from typing import Awaitable, Callable

import discord


# Funkcja obsługująca wybrane działanie.
AnalysisHandler = Callable[
    [
        discord.Interaction,
        str,
        Path,
        str | None,
    ],
    Awaitable[None],
]


class CustomAnalysisModal(discord.ui.Modal):
    """
    Okno, w którym użytkownik wpisuje własną instrukcję
    dotyczącą analizy transkryptu.
    """

    def __init__(
        self,
        session_dir: Path,
        action_handler: AnalysisHandler,
    ) -> None:
        super().__init__(
            title="Własna analiza transkryptu",
        )

        self.session_dir = session_dir
        self.action_handler = action_handler

        self.instruction = discord.ui.InputText(
            label="Co zrobić z transkryptem?",
            placeholder=(
                "Np. wypisz wymagania, ryzyka i decyzje "
                "podjęte podczas spotkania."
            ),
            style=discord.InputTextStyle.long,
            min_length=5,
            max_length=1500,
            required=True,
        )

        self.add_item(self.instruction)

    async def callback(
        self,
        interaction: discord.Interaction,
    ) -> None:
        # Analiza może trwać dłużej niż 3 sekundy.
        await interaction.response.defer(
            ephemeral=True,
        )

        await self.action_handler(
            interaction,
            "custom",
            self.session_dir,
            self.instruction.value,
        )


class PostTranscriptionView(discord.ui.View):
    """
    Menu wyświetlane po zakończeniu transkrypcji.
    """

    def __init__(
        self,
        *,
        session_dir: Path,
        transcript_md: Path,
        transcript_json: Path,
        owner_id: int,
        action_handler: AnalysisHandler,
    ) -> None:
        # Przyciski będą aktywne przez godzinę.
        super().__init__(timeout=3600)

        self.session_dir = session_dir
        self.transcript_md = transcript_md
        self.transcript_json = transcript_json
        self.owner_id = owner_id
        self.action_handler = action_handler

    async def interaction_check(
        self,
        interaction: discord.Interaction,
    ) -> bool:
        """
        Na razie tylko osoba rozpoczynająca nagranie
        może uruchamiać analizy.
        """

        if interaction.user.id == self.owner_id:
            return True

        await interaction.response.send_message(
            "Tylko osoba, która rozpoczęła nagrywanie, "
            "może wybrać sposób analizy tej sesji.",
            ephemeral=True,
        )

        return False

    @discord.ui.button(
        label="Wyślij transkrypt",
        emoji="📄",
        style=discord.ButtonStyle.secondary,
        row=0,
    )
    async def send_transcript(
        self,
        button: discord.ui.Button,
        interaction: discord.Interaction,
    ) -> None:
        await interaction.response.defer(
            ephemeral=True,
        )

        if not self.transcript_md.exists():
            await interaction.followup.send(
                "Nie znaleziono pliku transkryptu.",
                ephemeral=True,
            )
            return

        files = [
            discord.File(
                str(self.transcript_md),
                filename=self.transcript_md.name,
            ),
        ]

        if self.transcript_json.exists():
            files.append(
                discord.File(
                    str(self.transcript_json),
                    filename=self.transcript_json.name,
                )
            )

        await interaction.channel.send(
            content=(
                f"📄 Transkrypt sesji "
                f"`{self.session_dir.name}`"
            ),
            files=files,
        )

        await interaction.followup.send(
            "Transkrypt został wysłany.",
            ephemeral=True,
        )

    @discord.ui.button(
        label="Podsumowanie",
        emoji="📝",
        style=discord.ButtonStyle.primary,
        row=0,
    )
    async def summary(
        self,
        button: discord.ui.Button,
        interaction: discord.Interaction,
    ) -> None:
        await interaction.response.defer(
            ephemeral=True,
        )

        await self.action_handler(
            interaction,
            "summary",
            self.session_dir,
            None,
        )

    @discord.ui.button(
        label="Następne spotkanie",
        emoji="🧭",
        style=discord.ButtonStyle.success,
        row=0,
    )
    async def next_meeting(
        self,
        button: discord.ui.Button,
        interaction: discord.Interaction,
    ) -> None:
        await interaction.response.defer(
            ephemeral=True,
        )

        await self.action_handler(
            interaction,
            "next_meeting",
            self.session_dir,
            None,
        )

    @discord.ui.button(
        label="Własna analiza",
        emoji="✍️",
        style=discord.ButtonStyle.secondary,
        row=1,
    )
    async def custom_analysis(
        self,
        button: discord.ui.Button,
        interaction: discord.Interaction,
    ) -> None:
        modal = CustomAnalysisModal(
            session_dir=self.session_dir,
            action_handler=self.action_handler,
        )

        await interaction.response.send_modal(modal)