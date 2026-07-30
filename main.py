import json
import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from post_transcription_view import PostTranscriptionView
from transcribe_session import process_session
import asyncio
from timestamped_sink import TimestampedWaveSink

import discord
from dotenv import load_dotenv


load_dotenv()
transcription_lock = asyncio.Lock()
background_tasks: set[asyncio.Task] = set()

SESSIONS_DIR = Path("data") / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

discord_token = os.getenv("DISCORD_TOKEN")
guild_id_text = os.getenv("DISCORD_GUILD_ID")

if not discord_token:
    raise RuntimeError(
        "Nie znaleziono DISCORD_TOKEN w pliku .env."
    )

if not guild_id_text:
    raise RuntimeError(
        "Nie znaleziono DISCORD_GUILD_ID w pliku .env."
    )

try:
    guild_id = int(guild_id_text)
except ValueError as error:
    raise RuntimeError(
        "DISCORD_GUILD_ID musi być liczbą."
    ) from error

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
)

intents = discord.Intents.default()
intents.voice_states = True

bot = discord.Bot(intents=intents)


@bot.event
async def on_ready() -> None:
    print("=" * 50)
    print(f"Bot jest uruchomiony jako: {bot.user}")
    print(f"ID bota: {bot.user.id if bot.user else 'brak'}")
    print("=" * 50)

async def handle_analysis_action(
    interaction: discord.Interaction,
    action: str,
    session_dir: Path,
    custom_prompt: str | None,
) -> None:
    """
    Tymczasowa obsługa przycisków.

    W kolejnym etapie tutaj zostanie podłączony model językowy.
    """

    action_names = {
        "summary": "Podsumowanie spotkania",
        "next_meeting": "Scope następnego spotkania",
        "custom": "Własna analiza",
    }

    action_name = action_names.get(
        action,
        action,
    )

    print("=" * 60)
    print("Wybrano analizę")
    print(f"Sesja: {session_dir.name}")
    print(f"Rodzaj: {action}")
    print(f"Polecenie: {custom_prompt}")
    print("=" * 60)

    message = (
        f"Wybrano działanie: **{action_name}**\n"
        f"Sesja: `{session_dir.name}`"
    )

    if custom_prompt:
        message += (
            "\n\nInstrukcja użytkownika:\n"
            f"> {custom_prompt}"
        )

    await interaction.channel.send(message)

    await interaction.followup.send(
        f"Zlecenie **{action_name}** zostało przyjęte.",
        ephemeral=True,
    )

def load_session_owner_id(
    session_dir: Path,
) -> int:
    session_json_path = session_dir / "session.json"

    if not session_json_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku: {session_json_path}"
        )

    session_data = json.loads(
        session_json_path.read_text(
            encoding="utf-8",
        )
    )

    started_by_id = session_data.get(
        "started_by_id",
    )

    if not started_by_id:
        raise ValueError(
            "session.json nie zawiera started_by_id."
        )

    return int(started_by_id)

async def transcribe_session_in_background(
    session_dir: Path,
    text_channel: discord.TextChannel,
) -> None:
    """
    Uruchamia transkrypcję poza główną pętlą bota.
    """

    try:
        await text_channel.send(
            f"⏳ Rozpoczynam transkrypcję sesji "
            f"`{session_dir.name}`."
        )

        async with transcription_lock:
            json_path, markdown_path = await asyncio.to_thread(
                process_session,
                session_dir,
            )

        owner_id = load_session_owner_id(
            session_dir,
        )

        view = PostTranscriptionView(
            session_dir=session_dir,
            transcript_md=markdown_path,
            transcript_json=json_path,
            owner_id=owner_id,
            action_handler=handle_analysis_action,
        )

        await text_channel.send(
            content=(
                f"✅ Zakończono transkrypcję sesji "
                f"`{session_dir.name}`.\n\n"
                "Co zrobić z transkrypcją?"
            ),
            view=view,
        )

    except Exception as error:
        print(
            f"Błąd automatycznej transkrypcji "
            f"{session_dir.name}: {error!r}"
        )

        await text_channel.send(
            f"❌ Nie udało się przetworzyć sesji "
            f"`{session_dir.name}`.\n"
            f"Błąd: `{type(error).__name__}`"
        )

async def recording_finished(
    sink: TimestampedWaveSink,
    text_channel: discord.TextChannel,
    session_dir_text: str,
) -> None:
    session_dir = Path(session_dir_text)
    saved_files: list[str] = []
    participants: list[dict] = []

    print("=" * 60)
    print("CALLBACK RECORDING_FINISHED ZOSTAŁ URUCHOMIONY")
    print(f"Katalog sesji: {session_dir}")
    print(f"Liczba użytkowników w sinku: {len(sink.audio_data)}")
    print(f"Klucze audio_data: {list(sink.audio_data.keys())}")

    for user, audio_data in sink.audio_data.items():
        user_id = int(getattr(user, "id", user))

        member = text_channel.guild.get_member(user_id)

        if member is not None:
            display_name = member.display_name
            username = member.name
        else:
            display_name = f"Użytkownik {user_id}"
            username = str(user_id)

        output_path = session_dir / f"user_{user_id}.wav"

        try:
            audio_data.file.seek(0)
            audio_bytes = audio_data.file.read()

            print(
                f"Użytkownik {display_name} ({user_id}): "
                f"odebrano {len(audio_bytes)} bajtów"
            )

            with output_path.open("wb") as output_file:
                output_file.write(audio_bytes)

            saved_files.append(output_path.name)

            participants.append(
                {
                    "user_id": str(user_id),
                    "username": username,
                    "display_name": display_name,
                    "wav_file": output_path.name,
                    "size_bytes": len(audio_bytes),
                }
            )

            print(f"Zapisano plik: {output_path.resolve()}")

        except Exception as error:
            print(
                f"Błąd zapisu użytkownika "
                f"{display_name} ({user_id}): {error!r}"
            )

    session_json_path = session_dir / "session.json"

    try:
        if session_json_path.exists():
            session_metadata = json.loads(
                session_json_path.read_text(encoding="utf-8")
            )
        else:
            session_metadata = {
                "session_id": session_dir.name,
            }

        session_metadata["finished_at"] = (
            datetime.now(timezone.utc).isoformat()
        )
        session_metadata["participants"] = participants
        session_metadata["recorded_users_count"] = len(participants)

        session_json_path.write_text(
            json.dumps(
                session_metadata,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"Zaktualizowano metadane: {session_json_path}")

    except Exception as error:
        print(f"Błąd zapisu session.json: {error!r}")

    if saved_files:
        file_list = "\n".join(
            f"- `{filename}`"
            for filename in saved_files
        )

        await text_channel.send(
            f"Nagrywanie zakończone.\n"
            f"Zapisano **{len(saved_files)}** plików:\n"
            f"{file_list}"
        )
    else:
        await text_channel.send(
            "Nagrywanie zakończone, ale sink nie zawierał audio."
        )

    transcription_task = asyncio.create_task(
        transcribe_session_in_background(
            session_dir=session_dir,
            text_channel=text_channel,
        ),
        name=f"transcription-{session_dir.name}",
    )

    # Przechowujemy referencję do czasu uruchomienia zadania.
    # Zapobiega to przedwczesnemu usunięciu obiektu zadania.
    background_tasks.add(transcription_task)
    transcription_task.add_done_callback(
        background_tasks.discard
    )

    timeline_path = session_dir / "audio_timeline.json"

    timeline_data = {
        "session_id": session_dir.name,
        "gap_ms": sink.gap_ms,
        "events": sink.get_timeline(),
    }

    timeline_path.write_text(
        json.dumps(
            timeline_data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Zapisano oś czasu: {timeline_path.resolve()}"
    )
    print(
        f"Liczba wypowiedzi: "
        f"{len(timeline_data['events'])}"
    )

@bot.slash_command(
    name="join",
    description="Dołącza do kanału głosowego użytkownika.",
    guild_ids=[guild_id],
)
async def join(ctx: discord.ApplicationContext) -> None:
    if ctx.guild is None:
        await ctx.respond(
            "Tej komendy można używać tylko na serwerze.",
            ephemeral=True,
        )
        return

    voice_state = getattr(ctx.author, "voice", None)

    if voice_state is None or voice_state.channel is None:
        await ctx.respond(
            "Najpierw wejdź na kanał głosowy.",
            ephemeral=True,
        )
        return

    # Informujemy Discorda w ciągu 3 sekund, że komenda jest przetwarzana.
    # Po defer() używamy send_followup(), a nie respond().
    await ctx.defer(ephemeral=True)

    target_channel = voice_state.channel
    voice_client = ctx.guild.voice_client

    try:
        if voice_client is not None and voice_client.is_connected():
            if voice_client.channel.id == target_channel.id:
                await ctx.send_followup(
                    f"Bot jest już na kanale **{target_channel.name}**."
                )
                return

            await voice_client.move_to(target_channel)
            action = "Przeniesiono bota"
        else:
            voice_client = await target_channel.connect()
            action = "Dołączono bota"

        # Bezpieczne sprawdzenie, czy dana wersja Pycorda
        # udostępnia metodę is_dave_connection().
        dave_checker = getattr(
            voice_client,
            "is_dave_connection",
            None,
        )

        if callable(dave_checker):
            dave_status = (
                "aktywne"
                if dave_checker()
                else "nieaktywne lub jeszcze nieuzgodnione"
            )
        else:
            dave_status = "brak informacji"

        await ctx.send_followup(
            f"{action} do kanału **{target_channel.name}**.\n"
            f"DAVE: **{dave_status}**"
        )

    except discord.Forbidden:
        await ctx.send_followup(
            "Bot nie ma uprawnienia do połączenia z tym kanałem."
        )

    except Exception as error:
        print(f"Błąd podczas łączenia z kanałem: {error!r}")

        await ctx.send_followup(
            "Nie udało się połączyć z kanałem. "
            "Szczegóły znajdują się w terminalu."
        )

@bot.slash_command(
    name="leave",
    description="Odłącza bota od kanału głosowego.",
    guild_ids=[guild_id],
)
async def leave(ctx: discord.ApplicationContext) -> None:
    if ctx.guild is None:
        await ctx.respond(
            "Tej komendy można używać tylko na serwerze.",
            ephemeral=True,
        )
        return

    voice_client = ctx.guild.voice_client

    if voice_client is None or not voice_client.is_connected():
        await ctx.respond(
            "Bot nie jest obecnie na kanale głosowym.",
            ephemeral=True,
        )
        return

    if voice_client.is_recording():
        await ctx.respond(
            "Najpierw zatrzymaj nagrywanie komendą `/record_stop`.",
            ephemeral=True,
        )
        return

    await ctx.defer(ephemeral=True)

    try:
        channel_name = voice_client.channel.name

        await voice_client.disconnect()

        await ctx.send_followup(
            f"Odłączono bota od kanału **{channel_name}**."
        )

    except Exception as error:
        print(f"Błąd podczas odłączania: {error!r}")

        await ctx.send_followup(
            "Nie udało się prawidłowo odłączyć bota. "
            "Szczegóły znajdują się w terminalu."
        )

@bot.slash_command(
    name="record_start",
    description="Rozpoczyna nagrywanie kanału głosowego.",
    guild_ids=[guild_id],
)
async def record_start(
    ctx: discord.ApplicationContext,
) -> None:
    if ctx.guild is None:
        await ctx.respond(
            "Tej komendy można używać tylko na serwerze.",
            ephemeral=True,
        )
        return

    voice_state = getattr(ctx.author, "voice", None)

    if voice_state is None or voice_state.channel is None:
        await ctx.respond(
            "Najpierw wejdź na kanał głosowy.",
            ephemeral=True,
        )
        return

    # Łączenie może potrwać dłużej niż 3 sekundy.
    await ctx.defer(ephemeral=True)

    voice_client = ctx.guild.voice_client
    target_channel = voice_state.channel

    try:
        # Jeżeli bot nie jest jeszcze połączony, dołączamy.
        if voice_client is None or not voice_client.is_connected():
            voice_client = await target_channel.connect()

        # Jeżeli bot jest na innym kanale, przenosimy go.
        elif voice_client.channel.id != target_channel.id:
            await voice_client.move_to(target_channel)

        if voice_client.is_recording():
            await ctx.send_followup(
                "Nagrywanie już trwa."
            )
            return

        session_id = datetime.now().strftime(
            "%Y-%m-%d_%H-%M-%S"
        )

        session_dir = SESSIONS_DIR / session_id
        session_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        session_metadata = {
            "session_id": session_id,
            "guild_id": str(ctx.guild.id),
            "guild_name": ctx.guild.name,
            "voice_channel_id": str(target_channel.id),
            "voice_channel_name": target_channel.name,
            "text_channel_id": str(ctx.channel.id),
            "started_by_id": str(ctx.author.id),
            "started_by_name": ctx.author.display_name,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "participants": [],
        }

        session_json_path = session_dir / "session.json"

        session_json_path.write_text(
            json.dumps(
                session_metadata,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        sink = TimestampedWaveSink(
            gap_ms=900,
        )

        voice_client.start_recording(
            sink,
            recording_finished,
            ctx.channel,
            str(session_dir),
        )

        dave_status = (
            "aktywne"
            if voice_client.is_dave_connection()
            else "nieaktywne"
        )

        print("=" * 60)
        print("Rozpoczęto nagrywanie")
        print(f"Sesja: {session_id}")
        print(f"Kanał: {target_channel.name}")
        print(f"DAVE: {dave_status}")
        print(f"Katalog: {session_dir.resolve()}")

        await ctx.send_followup(
            f"🔴 Rozpoczęto nagrywanie kanału "
            f"**{target_channel.name}**.\n"
            f"Sesja: `{session_id}`\n"
            f"DAVE: **{dave_status}**"
        )

        await ctx.channel.send(
            "🔴 **Rozpoczęto nagrywanie rozmowy.**\n"
            "Każdy uczestnik powinien wiedzieć, że rozmowa jest nagrywana."
        )

    except Exception as error:
        print(
            f"Błąd podczas rozpoczynania nagrywania: {error!r}"
        )

        await ctx.send_followup(
            "Nie udało się rozpocząć nagrywania. "
            "Szczegóły znajdują się w terminalu."
        )

@bot.slash_command(
    name="record_stop",
    description="Zatrzymuje nagrywanie kanału głosowego.",
    guild_ids=[guild_id],
)
async def record_stop(
    ctx: discord.ApplicationContext,
) -> None:
    if ctx.guild is None:
        await ctx.respond(
            "Tej komendy można używać tylko na serwerze.",
            ephemeral=True,
        )
        return

    voice_client = ctx.guild.voice_client

    if voice_client is None or not voice_client.is_connected():
        await ctx.respond(
            "Bot nie jest połączony z kanałem głosowym.",
            ephemeral=True,
        )
        return

    if not voice_client.is_recording():
        await ctx.respond(
            "Nagrywanie obecnie nie trwa.",
            ephemeral=True,
        )
        return

    await ctx.defer(ephemeral=True)

    try:
        voice_client.stop_recording()

        await ctx.send_followup(
            "Zatrzymano nagrywanie. "
            "Pliki WAV zostaną zapisane, a następnie rozpocznie się transkrypcja."
        )

    except Exception as error:
        print(
            f"Błąd podczas zatrzymywania nagrywania: {error!r}"
        )

        await ctx.send_followup(
            "Nie udało się poprawnie zatrzymać nagrywania. "
            "Szczegóły znajdują się w terminalu."
        )

bot.run(discord_token)