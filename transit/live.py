"""Pytania "na żywo": jakie będzie opóźnienie linii L na przystanku S około godziny X?

Buduje dokładnie te same cechy co replay (stream.make_x), tylko z chwilą pytania = teraz.
"""
from __future__ import annotations

import datetime as dt
import time

import pandas as pd

from . import config, data, questions, stream


def context_now() -> tuple[dict | None, int | None]:
    """Kontekst z dzisiejszych snapshotów + czas ostatniego snapshotu."""
    today = dt.datetime.now(stream.TZ).date().isoformat()
    ctx = questions.load_context([today])
    last = int(ctx["net"]["feed_ts"].max()) if ctx is not None and not ctx["net"].empty else None
    return ctx, last


def queries_for(route_id: str, stop_id: str, target_ts: int, ctx: dict | None,
                now_ts: int | None = None, window_min: int = 30) -> pd.DataFrame:
    """Zaplanowane przyjazdy linii na przystanku w oknie ±window_min wokół target_ts,
    z kolumną 'x' (słownik cech dla modelu)."""
    now_ts = int(now_ts or time.time())
    target_day = dt.datetime.fromtimestamp(target_ts, stream.TZ).date()
    frames = []
    for d in (target_day - dt.timedelta(days=1), target_day):  # kursy po północy należą do poprzedniej doby
        try:
            frames.append(data.scheduled_arrivals(d.isoformat(), route_id, stop_id))
        except FileNotFoundError:
            pass
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[((df["scheduled_ts"] - target_ts).abs() <= window_min * 60) & (df["scheduled_ts"] > now_ts)]
    if df.empty:
        return df
    df = df.assign(asked_ts=now_ts, horizon_min=((df["scheduled_ts"] - now_ts) / 60).round().astype(int))
    df = questions.attach_context(df, ctx).sort_values("scheduled_ts")
    df["x"] = [stream.make_x(r) for r in df.to_dict("records")]
    return df.reset_index(drop=True)
