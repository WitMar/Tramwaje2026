"""Strumień zdarzeń w kolejności czasowej: obserwacje, pytania i (później) odpowiedzi.

    for ev in replay(["2026-11-25", "2026-11-26"]):
        if isinstance(ev, Observation): ...  # model.observe_one(ev.obs)   (jeśli model ją ma)
        elif isinstance(ev, Query):     ...  # model.predict_one(ev.x)
        else:                           ...  # model.learn_one(x_z_pytania, ev.y)

Zdarzenia:
  * Observation: tramwaj minął przystanek (KAŻDY przyjazd z etykiet, nie tylko te z pytań),
  * Query: pytanie o przyjazd z rozkładu, zadane horyzont minut przed planowym czasem,
  * Answer: faktyczne opóźnienie dla pytania, w chwili gdy tramwaj minął przystanek
    (od kilkunastu minut do 24 h po pytaniu).

Strumień jest podzielony na okna = doby kalendarzowe (Europe/Warsaw) według czasu
zdarzenia. replay(days) to po prostu kolejne okna, więc ocena „wszystko naraz”
i „okno po oknie, co noc” widzi dokładnie te same zdarzenia w tej samej kolejności.
W jednej chwili kolejność: obserwacja → odpowiedź → pytanie.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterator
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, data, questions as qmod

TZ = ZoneInfo(config.TZ)

# pola pytania, które dostaje model (słownik x) + scheduled_dt i asked_dt
FEATURES = ["route_id", "direction_id", "headsign", "trip_id", "stop_id", "stop_name", "stop_sequence",
            "horizon_min"]
# pola obserwacji (słownik obs) + scheduled_dt i observed_dt
OBS_FIELDS = ["trip_id", "route_id", "direction_id", "headsign", "stop_id", "stop_name", "stop_sequence",
              "delay_s", "vehicle_id"]
META = ["asked_ts", "scheduled_ts", "horizon_min", "route_id", "stop_id", "stop_name", "trip_id", "service_date"]

_OBS, _ANS, _QRY = 0, 1, 2   # kolejność zdarzeń z tą samą chwilą


@dataclass(slots=True)
class Observation:
    ts: int          # chwila, w której tramwaj minął przystanek (unix)
    obs: dict        # co się stało: kurs, przystanek, planowy czas, opóźnienie


@dataclass(slots=True)
class Query:
    qid: str
    ts: int          # chwila zadania pytania (unix)
    x: dict          # cechy dostępne w tej chwili
    meta: dict       # informacje do ewaluacji/wizualizacji (nie dla modelu)


@dataclass(slots=True)
class Answer:
    qid: str
    ts: int          # chwila, w której znamy odpowiedź
    y: float         # faktyczne opóźnienie [s]


def _dt(ts) -> dt.datetime:
    return dt.datetime.fromtimestamp(int(ts), TZ)


def _none(v):
    return None if v is None or (isinstance(v, float) and v != v) else v


def make_x(row: dict) -> dict:
    """Słownik cech pytania dla modelu."""
    x = {k: _none(row[k]) for k in FEATURES}
    x["scheduled_dt"] = _dt(row["scheduled_ts"])   # planowy przyjazd
    x["asked_dt"] = _dt(row["asked_ts"])           # chwila pytania
    return x


def make_obs(row: dict) -> dict:
    """Słownik obserwacji: tramwaj minął przystanek."""
    o = {k: _none(row[k]) for k in OBS_FIELDS}
    o["delay_s"] = float(o["delay_s"])
    o["scheduled_dt"] = _dt(row["scheduled_ts"])
    o["observed_dt"] = _dt(row["observed_ts"])
    return o


def day_bounds(day: str) -> tuple[int, int]:
    """[początek, koniec) doby kalendarzowej w Europe/Warsaw jako unix (uwzględnia zmianę czasu)."""
    d = dt.date.fromisoformat(day)
    start = dt.datetime.combine(d, dt.time(), TZ)
    end = dt.datetime.combine(d + dt.timedelta(days=1), dt.time(), TZ)
    return int(start.timestamp()), int(end.timestamp())


def _shift(day: str, n: int) -> str:
    return (dt.date.fromisoformat(day) + dt.timedelta(days=n)).isoformat()


def window_frames(day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tabele zdarzeń okna `day`: (pytania zadane w tej dobie, odpowiedzi, obserwacje).

    * obserwacje: etykiety z tej doby (pliki rt/ i labels/ są dzielone po dobie kalendarzowej),
    * pytania: z dób kursowych day-1, day, day+1 (horyzont do 24 h, kursy po północy),
      te z asked_ts w tej dobie,
    * odpowiedzi: etykiety z tej doby, które są przyjazdami z pytań (doby kursowe day-1 i day)."""
    start, end = day_bounds(day)
    q = pd.concat([qmod.questions(_shift(day, k)) for k in (-1, 0, 1)], ignore_index=True)
    asked = q[(q["asked_ts"] >= start) & (q["asked_ts"] < end)]

    obs = data.load_labels(day) if data.has_labels(day) else pd.DataFrame(
        columns=OBS_FIELDS + ["service_date", "scheduled_ts", "observed_ts"])
    obs = obs[(obs["observed_ts"] >= start) & (obs["observed_ts"] < end)]

    key = ["service_date", "trip_id", "stop_sequence"]
    ans = q[key + ["qid", "asked_ts"]].merge(obs[key + ["observed_ts", "delay_s"]], on=key)
    ans = ans[ans["observed_ts"] > ans["asked_ts"]]   # odpowiedź zawsze po pytaniu
    return asked, ans, obs


def events_from_frames(asked: pd.DataFrame, ans: pd.DataFrame, obs: pd.DataFrame) -> list:
    """Zdarzenia posortowane po (czas, rodzaj, id)."""
    ev = []
    for r in obs.to_dict("records"):
        ev.append((int(r["observed_ts"]), _OBS, f'{r["trip_id"]}|{r["stop_sequence"]}',
                   Observation(int(r["observed_ts"]), make_obs(r))))
    for r in ans.to_dict("records"):
        ev.append((int(r["observed_ts"]), _ANS, r["qid"], Answer(r["qid"], int(r["observed_ts"]), float(r["delay_s"]))))
    for r in asked.to_dict("records"):
        ev.append((int(r["asked_ts"]), _QRY, r["qid"],
                   Query(r["qid"], int(r["asked_ts"]), make_x(r), {k: r[k] for k in META})))
    ev.sort(key=lambda e: e[:3])
    return [e[3] for e in ev]


def window_events(day: str) -> list[Observation | Query | Answer]:
    """Wszystkie zdarzenia jednej doby, w kolejności."""
    return events_from_frames(*window_frames(day))


def replay(days: list[str]) -> Iterator[Observation | Query | Answer]:
    """Kolejne okna. Odpowiedzi na pytania zadane przed pierwszym dniem są pomijane przez ewaluację."""
    for d in days:
        yield from window_events(d)
