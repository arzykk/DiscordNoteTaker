SUMMARY_PROMPT = """
Przeanalizuj poniższy chronologiczny transkrypt spotkania.

Przygotuj odpowiedź w języku polskim w następującej strukturze:

# Podsumowanie spotkania

## Cel spotkania
Krótko opisz główny cel rozmowy.

## Najważniejsze omawiane tematy
Wypisz najważniejsze obszary dyskusji.

## Podjęte decyzje
Wypisz tylko decyzje, które rzeczywiście wynikają z transkryptu.

## Zadania
Dla każdego zadania podaj:
- opis,
- osobę odpowiedzialną, jeśli ją wskazano,
- termin, jeśli został wskazany.

## Otwarte pytania
Wypisz kwestie, które nie zostały rozstrzygnięte.

## Ryzyka i blokery
Wypisz zauważone problemy lub zależności.

## TL;DR
Przygotuj maksymalnie pięć krótkich punktów.

Nie wymyślaj informacji. Jeżeli czegoś nie ustalono, napisz to wprost.

TRANSKRYPT:
{transcript}
"""


NEXT_MEETING_PROMPT = """
Na podstawie poniższego chronologicznego transkryptu przygotuj
scope następnego spotkania.

Użyj struktury:

# Plan następnego spotkania

## Główny cel

## Tematy wymagające kontynuacji

## Otwarte pytania do rozstrzygnięcia

## Co uczestnicy powinni przygotować

## Dane lub dokumenty potrzebne przed spotkaniem

## Proponowana agenda

## Oczekiwane rezultaty spotkania

Nie wymyślaj ustaleń, których nie ma w transkrypcie.

TRANSKRYPT:
{transcript}
"""


CUSTOM_PROMPT = """
Wykonaj polecenie użytkownika na podstawie podanego transkryptu.

Nie dodawaj informacji, których nie można wywnioskować z rozmowy.
Jeżeli polecenie wymaga informacji nieobecnych w transkrypcie,
napisz to wprost.

POLECENIE UŻYTKOWNIKA:
{instruction}

TRANSKRYPT:
{transcript}
"""