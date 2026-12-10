"""Modele odniesienia, z którymi porównujemy modele studentów.

    python -m transit.run --model baseline:zero
"""
from __future__ import annotations

from collections import defaultdict

from river import base, dummy, stats


class Constant(base.Regressor):
    """Zawsze ta sama prognoza (domyślnie 0 s = "przyjedzie punktualnie")."""

    def __init__(self, value: float = 0.0):
        self.value = value

    def learn_one(self, x, y):
        pass

    def predict_one(self, x):
        return self.value


class CurrentDelay(base.Regressor):
    """"Będzie tak, jak jest teraz": bieżące opóźnienie kursu, jeśli już jedzie,
    w przeciwnym razie średnie bieżące opóźnienie linii, a gdy brak, 0."""

    def learn_one(self, x, y):
        pass

    def predict_one(self, x):
        for k in ("trip_delay_s", "line_delay_s"):
            if x.get(k) is not None:
                return x[k]
        return 0.0


class GroupMean(base.Regressor):
    """Średnie dotychczasowe opóźnienie w grupie (np. linia + przystanek + godzina).
    Dla rzadkich grup średnia globalna."""

    def __init__(self, by: tuple[str, ...] = ("route_id", "stop_id", "hour"), min_count: int = 3):
        self.by = by
        self.min_count = min_count
        self._groups: dict = defaultdict(stats.Mean)
        self._global = stats.Mean()

    def _key(self, x):
        return tuple(x["scheduled_dt"].hour if k == "hour" else x[k] for k in self.by)

    def learn_one(self, x, y):
        self._groups[self._key(x)].update(y)
        self._global.update(y)

    def predict_one(self, x):
        g = self._groups.get(self._key(x))
        return g.get() if g is not None and g.n >= self.min_count else self._global.get()


BASELINES = {
    "zero": lambda: Constant(0.0),
    "mean": lambda: dummy.StatisticRegressor(stats.Mean()),
    "current_delay": CurrentDelay,
    "stop_hour_mean": lambda: GroupMean(("route_id", "stop_id", "hour")),
}
