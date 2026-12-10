"""Budowanie pytań i odpowiedzi.

Pytanie (Query): "o godzinie T tramwaj linii L ma być na przystanku S;
jakie będzie opóźnienie?", zadane w chwili asked_ts = T - horyzont.
Odpowiedź (Answer): faktyczne opóźnienie, znane dopiero w chwili answer_ts,
gdy tramwaj minął przystanek.

Każde pytanie zawiera wyłącznie informacje dostępne w chwili asked_ts:
rozkład oraz stan sieci z ostatniego snapshotu przed asked_ts (bez wycieku przyszłości).
"""
from __future__ import annotations

import hashlib
import os
import zlib

import numpy as np
import pandas as pd

from . import config, data

QUESTION_COLUMNS = [
    "qid", "asked_ts", "answer_ts", "horizon_min", "service_date",
    "trip_id", "route_id", "direction_id", "headsign", "stop_id", "stop_name", "stop_sequence",
    "scheduled_ts", "trip_delay_s", "trip_stops_to_go", "line_delay_s", "network_delay_s",
    "delay_s",
]


def _signature() -> str:
    s = f"v1|{config.HORIZONS_MIN}|{config.SAMPLE_FRAC}|{config.DELAY_RANGE_S}|{config.CONTEXT_MAX_AGE_S}"
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _sampled(df: pd.DataFrame) -> pd.Series:
    keys = df["service_date"] + "|" + df["trip_id"] + "|" + df["stop_sequence"].astype(str)
    return keys.map(lambda k: zlib.crc32(k.encode()) % 10_000 < config.SAMPLE_FRAC * 10_000)


# ---------------------------------------------------------------- kontekst "na żywo"

def build_context(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Z surowych snapshotów: opóźnienie każdego kursu, średnie linii i całej sieci w czasie.
    Pomijamy tramwaje stojące na pętli (stop_sequence == 0) i artefakty."""
    lo, hi = config.DELAY_RANGE_S
    r = raw[(raw["stop_sequence"] > 0) & raw["delay_s"].between(lo, hi)]
    trip = r[["feed_ts", "trip_id", "stop_sequence", "delay_s"]].rename(
        columns={"delay_s": "trip_delay_s", "stop_sequence": "current_seq"})
    line = r.groupby(["feed_ts", "route_id"], as_index=False)["delay_s"].mean().rename(
        columns={"delay_s": "line_delay_s"})
    net = r.groupby("feed_ts", as_index=False)["delay_s"].mean().rename(columns={"delay_s": "network_delay_s"})
    return {"trip": trip.sort_values("feed_ts"), "line": line.sort_values("feed_ts"),
            "net": net.sort_values("feed_ts")}


def attach_context(q: pd.DataFrame, ctx: dict[str, pd.DataFrame] | None) -> pd.DataFrame:
    """Dokleja do pytań stan sieci z ostatniego snapshotu <= asked_ts (lub NaN, gdy go brak)."""
    q = q.sort_values("asked_ts").reset_index(drop=True)
    if ctx is None or ctx["net"].empty:
        for c in ["trip_delay_s", "trip_stops_to_go", "line_delay_s", "network_delay_s"]:
            q[c] = np.nan
        return q
    tol = config.CONTEXT_MAX_AGE_S
    q["asked_ts"] = q["asked_ts"].astype("int64")
    for key in ("trip", "line", "net"):
        ctx[key]["feed_ts"] = ctx[key]["feed_ts"].astype("int64")
    q = pd.merge_asof(q, ctx["trip"], left_on="asked_ts", right_on="feed_ts", by="trip_id",
                      tolerance=tol, direction="backward").drop(columns="feed_ts")
    q["trip_stops_to_go"] = q["stop_sequence"] - q["current_seq"]
    q = q.drop(columns="current_seq")
    q = pd.merge_asof(q, ctx["line"], left_on="asked_ts", right_on="feed_ts", by="route_id",
                      tolerance=tol, direction="backward").drop(columns="feed_ts")
    q = pd.merge_asof(q, ctx["net"], left_on="asked_ts", right_on="feed_ts",
                      tolerance=tol, direction="backward").drop(columns="feed_ts")
    return q


def load_context(days: list[str]) -> dict[str, pd.DataFrame] | None:
    raws = [r for d in days if (r := data.load_raw(d)) is not None]
    return build_context(pd.concat(raws, ignore_index=True)) if raws else None


# ---------------------------------------------------------------- pytania dla jednego dnia

def build_questions(day: str) -> pd.DataFrame:
    lab = data.load_labels(day)
    lab = lab[_sampled(lab)]

    parts = []
    for h in config.HORIZONS_MIN:
        q = lab.copy()
        q["horizon_min"] = h
        q["asked_ts"] = q["scheduled_ts"] - h * 60
        parts.append(q[q["asked_ts"] < q["observed_ts"]])  # pytanie musi paść przed odpowiedzią
    q = pd.concat(parts, ignore_index=True)
    q["answer_ts"] = q["observed_ts"]

    # kierunek i cel kursu z rozkładu
    q["direction_id"], q["headsign"] = None, None
    for version, idx in q.groupby("gtfs_version").groups.items():
        info = data.trips(version).set_index("trip_id")[["direction_id", "headsign"]]
        q.loc[idx, ["direction_id", "headsign"]] = info.reindex(q.loc[idx, "trip_id"]).to_numpy()

    # kontekst z dni, w których padają pytania (24 h wcześniej = poprzedni dzień)
    asked_days = sorted({d.date().isoformat() for d in
                         pd.to_datetime(q["asked_ts"], unit="s", utc=True).dt.tz_convert(config.TZ)})
    q = attach_context(q, load_context(asked_days))

    q["qid"] = (q["service_date"] + "|" + q["trip_id"] + "|" + q["stop_sequence"].astype(str)
                + "|" + q["horizon_min"].astype(str))
    return q[QUESTION_COLUMNS].sort_values("asked_ts").reset_index(drop=True)


def questions(day: str, rebuild: bool = False) -> pd.DataFrame:
    """Pytania dla dnia z cache (data/questions/), przebudowywane gdy etykiety są nowsze."""
    cache = config.DATA_DIR / "questions" / f"{day}__{_signature()}.parquet"
    labels = config.DATA_DIR / "labels" / f"{day}.parquet"
    raw = config.DATA_DIR / "rt" / f"{day}.csv.gz"
    # paczka danych dla studentów ma gotowe pytania, ale nie ma surowych snapshotów (rt/)
    if not rebuild and cache.exists() and (not raw.exists() or cache.stat().st_mtime >= labels.stat().st_mtime):
        return pd.read_parquet(cache)
    q = build_questions(day)
    try:  # zapis atomowy; w piaskownicy (dane tylko do odczytu) po prostu pomijamy cache
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        q.to_parquet(tmp, index=False)
        os.replace(tmp, cache)
    except OSError:
        pass
    return q
