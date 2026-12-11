"""Ustawienia całego pipeline'u. Studenci nie muszą tu nic zmieniać."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("TRANSIT_DATA_DIR", ROOT / "data"))          # rt/, labels/, gtfs/zips/
RESULTS_DIR = Path(os.environ.get("TRANSIT_RESULTS_DIR", ROOT / "results"))  # wyniki uruchomień modeli
PUBLIC_DIR = Path(os.environ.get("TRANSIT_PUBLIC_DIR", ROOT / "competition" / "public"))  # strona rankingu
TZ = "Europe/Warsaw"

# Skąd studenci pobierają dane (python -m transit.download); paczkę buduje transit.pack na serwerze
DATA_URL = os.environ.get("TRANSIT_DATA_URL", "https://vps-f0fe9047.vps.ovh.net/dane/tramwaje-dane.zip")

# Z jakim wyprzedzeniem zadajemy pytania "czy tramwaj będzie opóźniony?"
HORIZONS_MIN = (15, 60, 180, 360, 1440)

# Jaki ułamek PLANOWYCH przyjazdów (z rozkładu) zamieniamy w pytania (deterministycznie, po hashu).
# 0.1 ≈ 8 tys. przyjazdów → ~40 tys. pytań na dobę. Obserwacje (stream.Observation) dostają
# wszystkie przyjazdy, niezależnie od próbki.
SAMPLE_FRAC = 0.1

# Od ilu sekund opóźnienia uznajemy tramwaj za "spóźniony"
LATE_THRESHOLD_S = 180

# Etykiety spoza zakresu to artefakty feedu (np. pojazd przypisany do złego kursu)
DELAY_RANGE_S = (-600, 3600)

# Pytanie bez odpowiedzi po tylu godzinach od planowego przyjazdu wygasa (np. przystanek
# pominięty przez feed); nie liczy się do metryk. Używane przy przenoszeniu stanu między dobami.
QUESTION_EXPIRY_H = 36

# Limit rozmiaru zapisanego stanu modelu (model.pkl) po każdej dobie
MAX_STATE_MB = 300
