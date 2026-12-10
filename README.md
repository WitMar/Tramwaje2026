# Czy tramwaj przyjedzie na czas? Uczenie strumieniowe z River

Przewidujemy opóźnienie tramwajów MPK Poznań na przystanku, do 24 h naprzód,
modelem uczonym przyrostowo (online) w bibliotece [River](https://riverml.xyz).

**Ty piszesz tylko dwa pliki:** [`student/features.py`](student/features.py) i [`student/model.py`](student/model.py).
Cała reszta (zbieranie danych, etykiety, pytania, strumień, ewaluacja, dashboard) jest gotowa.

## Praca lokalna krok po kroku

### 0. Instalacja (raz)

```bash
git clone https://github.com/WitMar/Tramwaje2026.git && cd Tramwaje2026
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # Python 3.11+
```

### 1. Szybki test na próbce (od razu po sklonowaniu, kilka sekund)

```bash
python -m transit.check
```

W repozytorium jest mała próbka (`transit/sample/`, ~4,4 tys. pytań z jednego dnia),
więc test działa bez pobierania czegokolwiek. `check` sprawdza to samo co serwer:

| Co | ✅ gdy |
|---|---|
| import i `build_model()` | model ma `predict_one` i `learn_one` |
| przebieg strumienia | brak wyjątków, wszystkie prognozy są skończonymi liczbami (bez NaN i inf) |
| zapis modelu | model da się zapisać (pickle) |
| porównanie | tabela MAE Twojego modelu i modeli odniesienia **na tych samych pytaniach** |
| czas | szacowany pełny przebieg na serwerze mieści się w limicie 30 min |

Kod wyjścia 0 oznacza „gotowe do zgłoszenia”, 1 oznacza, że trzeba coś poprawić.
Wyniki na próbce są orientacyjne, bo to tylko kilka godzin danych.

### 2. Pełne dane (dokładnie te, na których liczony jest ranking publiczny)

```bash
python -m transit.download          # ~10–50 MB, odświeżane co noc; uruchom ponownie po nowe dni
python -m transit.check --full      # walidacja na wszystkich dniach
```

### 3. Eksperymenty

```bash
python -m transit.run --all-baselines        # modele odniesienia (raz)
python -m transit.run --name v1_godzina      # Twój model; nazwij wersję, żeby je porównać
python -m transit.run --name v2_targetagg --days 2026-11-25:2026-11-30   # szybciej: część dni
streamlit run dashboard/app.py               # porównanie wersji, błąd wg horyzontu i godziny, mapa
```

**Wynik lokalny = wynik na serwerze.** Serwer uruchamia dokładnie ten sam kod (`python -m transit.run`)
na tych samych pytaniach. Jeśli lokalnie masz MAE 64,7 s na tych samych dniach, w rankingu też będzie 64,7 s.

### 4. Zgłoszenie

```bash
python -m transit.check --full && git add student/ && git commit -m "opis zmiany" && git push
```

Wynik pojawi się na **https://vps-f0fe9047.vps.ovh.net/** w ciągu kilku minut
(szczegóły w sekcji „Zgłaszanie rozwiązań” poniżej).

## Zadanie

Dla pytania *„tramwaj linii L ma być na przystanku S o godzinie T; jakie będzie opóźnienie?”*,
zadanego **15 min, 1 h, 3 h, 6 h lub 24 h** przed T, model zwraca opóźnienie w sekundach.
Z prognozy liczymy też klasyfikację *„spóźniony”* (> 180 s).

### Jak działa strumień

```
czas ──────────────────────────────────────────────────────────►
  Query(x)   Query(x)  Answer(y)   Query(x)   Answer(y)  ...
     │                    ▲
     └── predict_one(x) ──┘── learn_one(x, y)  (dopiero gdy tramwaj minie przystanek)
```

Pytania i odpowiedzi przychodzą w kolejności czasowej. Na pytanie z horyzontem
24 h odpowiedź przychodzi dobę później, a model w tym czasie odpowiada na tysiące
innych pytań. Model nigdy nie widzi przyszłości: to samo dzieje się na żywo.

### Co dostaje model (`x`)

| pole | opis |
|---|---|
| `route_id`, `direction_id`, `headsign` | linia, kierunek, cel kursu |
| `stop_id`, `stop_name`, `stop_sequence` | przystanek i jego numer w kursie |
| `scheduled_dt`, `asked_dt` | planowy przyjazd i chwila pytania (`datetime`, Europe/Warsaw) |
| `horizon_min` | ile minut przed przyjazdem pada pytanie |
| `trip_delay_s`, `trip_stops_to_go` | bieżące opóźnienie tego kursu i ile przystanków zostało; `None`, jeśli kurs jeszcze nie wyjechał |
| `line_delay_s`, `network_delay_s` | średnie bieżące opóźnienie linii i całej sieci; `None`, gdy brak danych |

### Pomysły (od łatwych)

1. Godzina doby, dzień tygodnia, szczyt (z `scheduled_dt`).
2. One-hot przystanku / linii + kierunku.
3. `feature_extraction.TargetAgg`: historyczne średnie opóźnienie dla (linia, przystanek, godzina). Podpowiedź jest w `features.py`.
4. Interakcje: bieżące opóźnienie ma znaczenie przy krótkim horyzoncie, a przy 24 h nie.
5. Inne optymalizatory i learning rate, `l2`. Dla chętnych drzewa (`tree.HoeffdingTreeRegressor`) i dryf (`drift.ADWIN`).

### Przydatne opcje

```bash
python -m transit.run --eval-from 2026-12-01   # metryki tylko od tej daty (model uczy się od początku):
                                               # symulacja rankingu prywatnego na „przyszłych” dniach
```

Wyniki: `results/<nazwa>/` (`summary.csv`, `predictions.parquet`, `model.pkl`).
Nie zmieniaj `transit/config.py`: inne ustawienia dadzą inne pytania niż na serwerze.

### Pułapki

- **SGD i skala cech**: utrzymuj cechy w zakresie ~[-5, 5] (minuty zamiast sekund, horyzont w dobach).
  Przy cechach rzędu 24 lub 600 model „wybucha” (MAE ~10¹²).
- **`None`**: model liniowy go nie przyjmie. Zamień na 0 i dodaj flagę.
- **Nie modyfikuj `x`** w miejscu. Używaj `def` zamiast `lambda`, inaczej model nie zapisze się do `model.pkl`.

## Zgłaszanie rozwiązań (ranking)

Zgłoszeniem jest **commit w gałęzi `main` Twojego repozytorium zespołu**:

```bash
git add student/ && git commit -m "TargetAgg dla przystanku" && git push
```

- Serwer sprawdza repozytoria co 5 minut i ocenia **tylko katalog `student/`**.
  Zmiany w innych plikach nie mają wpływu.
- Ocena odbywa się bez dostępu do internetu, z limitem 2 GB RAM, 1 CPU i 30 minut.
  Dostępne są tylko biblioteki z `requirements.txt`.
- Limit: **5 zgłoszeń na dobę**. Nieudane zgłoszenie nie psuje wyniku, bo liczy się ostatnie udane.
  Log błędu znajdziesz w rankingu („historia i logi”).
- Najpierw sprawdź lokalnie: `python -m transit.run`. Jeśli działa u Ciebie, zadziała na serwerze.
- **Ranking końcowy** jest liczony na dniach **po terminie oddania**, których nikt jeszcze nie widział.
  Dopasowywanie się do rankingu publicznego nic nie da.

## Struktura

```
student/     ← TU PRACUJESZ (tylko ten katalog jest oceniany)
transit/     infrastruktura: dane, pytania, strumień, ewaluacja, modele odniesienia, check, download
dashboard/   Streamlit: porównanie modeli, zapytaj model, mapa i statystyki danych
data/        po transit.download: questions/ (pytania), labels/ (etykiety), gtfs/zips/ (rozkład)
results/     wyniki Twoich uruchomień
```

Dane pochodzą z otwartych danych ZTM Poznań (GTFS i GTFS-Realtime), zbieranych przez serwer kursu co 10 s.

Parametry (horyzonty, próg spóźnienia, próbkowanie) są w [`transit/config.py`](transit/config.py).
