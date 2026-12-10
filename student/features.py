"""TU PRACUJESZ: przetwarzanie cech w River.

Model dostaje dla każdego pytania słownik x, np.:

    {
      "route_id": "16", "direction_id": "0", "headsign": "Os. Sobieskiego",
      "stop_id": "1770", "stop_name": "Rondo Kaponiera", "stop_sequence": 20,
      "horizon_min": 60,                  # ile minut przed przyjazdem pada pytanie
      "scheduled_dt": datetime(2026, 11, 26, 8, 13, tzinfo=Europe/Warsaw),  # planowy przyjazd
      "asked_dt":     datetime(2026, 11, 26, 7, 13, tzinfo=Europe/Warsaw),  # chwila pytania
      "trip_delay_s": 45.0,               # bieżące opóźnienie TEGO kursu (None, jeśli jeszcze nie jedzie)
      "trip_stops_to_go": 7,              # ile przystanków zostało do celu (None jw.)
      "line_delay_s": 30.5,               # średnie bieżące opóźnienie tramwajów tej linii (None, gdy brak danych)
      "network_delay_s": 12.1,            # średnie bieżące opóźnienie wszystkich tramwajów (None, gdy brak danych)
    }

Zasady:
  * nie modyfikuj słownika x w miejscu; zwracaj nowy słownik,
  * używaj zwykłych funkcji (def), nie lambd, żeby model dało się zapisać (pickle),
  * None oznacza "nie wiadomo": model liniowy nie przyjmie None, zamień go na liczbę
    i dodaj cechę-flagę "czy wiadomo".
"""
from river import compose, preprocessing


def numeric_features(x: dict) -> dict:
    """Cechy liczbowe w rozsądnej skali (minuty, godziny). Brak wartości → 0 + flaga.

    Uwaga: SGD jest wrażliwe na skalę. preprocessing.StandardScaler na początku
    strumienia (kilka obserwacji, wariancja ~0) potrafi dać ogromne wartości
    i "wysadzić" model, dlatego tu skalujemy ręcznie."""
    out = {"horizon_days": x["horizon_min"] / 1440}   # 0.01 … 1
    for k in ("trip_delay_s", "line_delay_s", "network_delay_s"):
        known = x[k] is not None
        out[k.replace("_s", "_min")] = x[k] / 60 if known else 0.0
        out[f"{k}_known"] = float(known)
    # TODO: godzina doby i dzień tygodnia z x["scheduled_dt"]
    #       (np. sin/cos godziny, czy weekend, czy szczyt 7-9 / 15-18)
    # TODO: interakcje, np. trip_delay_s * (krótki horyzont)
    return out


def categorical_features(x: dict) -> dict:
    """Cechy kategoryczne (stringi) → kodowane one-hot."""
    return {"route_id": x["route_id"]}
    # TODO: przystanek (stop_id), kierunek, linia+kierunek, ...


def build_features():
    """Transformator River: x → cechy dla modelu."""
    numeric = compose.FuncTransformer(numeric_features)
    categorical = compose.FuncTransformer(categorical_features) | preprocessing.OneHotEncoder()
    return numeric + categorical
    # TODO: historyczna średnia opóźnienia dla grupy (najsilniejsza cecha!), np.:
    #
    #   def group_keys(x):
    #       return {"route_id": x["route_id"], "stop_id": x["stop_id"], "hour": x["scheduled_dt"].hour}
    #   def seconds_to_minutes(x):
    #       return {k: v / 60 for k, v in x.items()}
    #
    #   history = (compose.FuncTransformer(group_keys)
    #              | feature_extraction.TargetAgg(by=["route_id", "stop_id", "hour"], how=stats.Mean())
    #              | compose.FuncTransformer(seconds_to_minutes))
    #   return numeric + categorical + history
    #
    # TargetAgg aktualizuje się w learn_one, czyli dopiero po poznaniu odpowiedzi:
    # nie ma wycieku przyszłości.
