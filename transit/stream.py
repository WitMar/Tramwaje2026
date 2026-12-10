"""Strumień zdarzeń w kolejności czasowej: pytania i (później) odpowiedzi.

    for ev in replay(["2026-11-25", "2026-11-26"]):
        if isinstance(ev, Query):  ...  # ev.x  -> model.predict_one(ev.x)
        else:                      ...  # ev.y  -> model.learn_one(x_z_pytania, ev.y)

Odpowiedź na pytanie przychodzi dopiero w chwili, gdy tramwaj minął przystanek,
czyli od kilkunastu minut do 24 h po pytaniu. W tym czasie model odpowiada
na wiele innych pytań: to jest uczenie z opóźnioną etykietą.
"""
from __future__ import annotations

import datetime as dt
import heapq
import math
from dataclasses import dataclass
from typing import Iterator
from zoneinfo import ZoneInfo

import pandas as pd

from . import config, questions as qmod

TZ = ZoneInfo(config.TZ)

# pola, które dostaje model (słownik x)
FEATURES = [
    "route_id", "direction_id", "headsign", "stop_id", "stop_name", "stop_sequence",
    "horizon_min", "trip_delay_s", "trip_stops_to_go", "line_delay_s", "network_delay_s",
]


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


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def make_x(row: dict) -> dict:
    """Słownik cech dla modelu. Brakujący kontekst = None."""
    x = {k: _clean(row[k]) for k in FEATURES}
    x["scheduled_dt"] = dt.datetime.fromtimestamp(int(row["scheduled_ts"]), TZ)  # planowy przyjazd
    x["asked_dt"] = dt.datetime.fromtimestamp(int(row["asked_ts"]), TZ)          # chwila pytania
    return x


def replay(days: list[str], rebuild: bool = False) -> Iterator[Query | Answer]:
    frames = [qmod.questions(d, rebuild=rebuild) for d in days]
    return replay_frame(pd.concat(frames, ignore_index=True))


def replay_frame(q: pd.DataFrame) -> Iterator[Query | Answer]:
    """Strumień z gotowej tabeli pytań (kolumny jak questions.QUESTION_COLUMNS)."""
    q = q.sort_values(["asked_ts", "qid"], kind="stable")
    pending: list[tuple[int, str, float]] = []  # kopiec odpowiedzi wg answer_ts
    for row in q.to_dict("records"):
        t = int(row["asked_ts"])
        while pending and pending[0][0] <= t:
            ts, qid, y = heapq.heappop(pending)
            yield Answer(qid, ts, y)
        meta = {k: row[k] for k in ("asked_ts", "answer_ts", "scheduled_ts", "horizon_min",
                                    "route_id", "stop_id", "stop_name", "trip_id", "service_date")}
        yield Query(row["qid"], t, make_x(row), meta)
        heapq.heappush(pending, (int(row["answer_ts"]), row["qid"], float(row["delay_s"])))
    while pending:
        ts, qid, y = heapq.heappop(pending)
        yield Answer(qid, ts, y)
