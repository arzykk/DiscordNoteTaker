from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import discord


@dataclass
class TimelineEvent:
    """
    Jedna wypowiedź użytkownika.

    global_start_ms/global_end_ms:
        czas względem początku całego nagrania.

    local_start_byte/local_end_byte:
        pozycja surowego PCM w ścieżce danego użytkownika.
    """

    user_id: str
    sequence: int

    global_start_ms: int
    global_end_ms: int

    local_start_byte: int
    local_end_byte: int


class TimestampedWaveSink(discord.sinks.WaveSink):
    """
    WaveSink zapisujący dodatkowo chronologiczną oś rozmowy.

    Nowa wypowiedź rozpoczyna się, gdy przerwa pomiędzy
    paczkami audio użytkownika przekroczy gap_ms.
    """

    def __init__(
        self,
        *,
        gap_ms: int = 900,
        filters: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(filters=filters)

        self.gap_ms = gap_ms
        self.recording_started_at = time.perf_counter()

        self._lock = threading.Lock()

        # Liczba zapisanych bajtów PCM dla każdego użytkownika.
        self._bytes_by_user: dict[str, int] = {}

        # Ostatni moment odebrania audio użytkownika.
        self._last_packet_ms: dict[str, int] = {}

        # Aktualnie otwarte wypowiedzi.
        self._active_events: dict[str, TimelineEvent] = {}

        # Gotowe wypowiedzi.
        self._events: list[TimelineEvent] = []

        # Numer wypowiedzi danego użytkownika.
        self._sequence_by_user: dict[str, int] = {}

        self._timeline_finalized = False

    def _current_time_ms(self) -> int:
        elapsed = time.perf_counter() - self.recording_started_at
        return int(elapsed * 1000)

    @staticmethod
    def _get_user_id(user: object) -> str:
        return str(getattr(user, "id", user))

    def _finish_event(
        self,
        user_id: str,
        global_end_ms: int,
    ) -> None:
        event = self._active_events.pop(user_id, None)

        if event is None:
            return

        event.global_end_ms = max(
            global_end_ms,
            event.global_start_ms,
        )

        event.local_end_byte = self._bytes_by_user.get(
            user_id,
            event.local_start_byte,
        )

        # Pomijamy całkowicie puste zdarzenia.
        if event.local_end_byte > event.local_start_byte:
            self._events.append(event)

    def write(
            self,
            data: object,
            user: object,
    ) -> None:
        """
        Zapisuje audio do WaveSink i rejestruje jego położenie
        na osi czasu całego spotkania.

        Pycord przekazuje obiekt VoiceData.
        Właściwe bajty PCM znajdują się w data.pcm.
        """

        if user is None:
            return

        pcm_data = getattr(data, "pcm", None)

        # Zabezpieczenie na wypadek starszego API,
        # które przekazywało bezpośrednio bytes.
        if pcm_data is None and isinstance(
                data,
                (bytes, bytearray, memoryview),
        ):
            pcm_data = data

        if isinstance(pcm_data, memoryview):
            pcm_data = pcm_data.tobytes()

        if not isinstance(pcm_data, (bytes, bytearray)):
            raise TypeError(
                f"Nieobsługiwany format audio. "
                f"data={type(data).__name__}, "
                f"pcm={type(pcm_data).__name__}"
            )

        user_id = self._get_user_id(user)
        current_time_ms = self._current_time_ms()

        with self._lock:
            current_byte = self._bytes_by_user.get(
                user_id,
                0,
            )

            last_packet_ms = self._last_packet_ms.get(
                user_id,
            )

            active_event = self._active_events.get(
                user_id,
            )

            starts_new_event = (
                    active_event is None
                    or last_packet_ms is None
                    or current_time_ms - last_packet_ms > self.gap_ms
            )

            if starts_new_event:
                if active_event is not None:
                    self._finish_event(
                        user_id=user_id,
                        global_end_ms=(
                            last_packet_ms
                            if last_packet_ms is not None
                            else current_time_ms
                        ),
                    )

                sequence = (
                        self._sequence_by_user.get(user_id, 0) + 1
                )

                self._sequence_by_user[user_id] = sequence

                self._active_events[user_id] = TimelineEvent(
                    user_id=user_id,
                    sequence=sequence,
                    global_start_ms=current_time_ms,
                    global_end_ms=current_time_ms,
                    local_start_byte=current_byte,
                    local_end_byte=current_byte,
                )

            # WaveSink zapisuje oryginalny obiekt VoiceData.
            super().write(data, user)

            # Tutaj musi być pcm_data, a nie data.
            new_byte_position = current_byte + len(pcm_data)

            self._bytes_by_user[user_id] = new_byte_position
            self._last_packet_ms[user_id] = current_time_ms

            current_event = self._active_events[user_id]
            current_event.global_end_ms = current_time_ms
            current_event.local_end_byte = new_byte_position

    def _finalize_timeline(self) -> None:
        if self._timeline_finalized:
            return

        with self._lock:
            for user_id in list(self._active_events):
                end_time = self._last_packet_ms.get(
                    user_id,
                    self._current_time_ms(),
                )

                self._finish_event(
                    user_id=user_id,
                    global_end_ms=end_time,
                )

            self._timeline_finalized = True

    def cleanup(self) -> None:
        """
        Finalizuje oś czasu, a następnie standardowe pliki WAV.
        """

        self._finalize_timeline()
        super().cleanup()

    def get_timeline(self) -> list[dict]:
        """
        Zwraca zdarzenia posortowane chronologicznie.
        """

        self._finalize_timeline()

        events = sorted(
            self._events,
            key=lambda event: (
                event.global_start_ms,
                event.user_id,
                event.sequence,
            ),
        )

        return [
            asdict(event)
            for event in events
        ]