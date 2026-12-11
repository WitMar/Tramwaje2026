"""TU PRACUJESZ: model.

build_model() zwraca obiekt z metodami:
  * observe_one(obs)  (opcjonalna) tramwaj minął przystanek: każdy przyjazd, w kolejności czasu,
  * predict_one(x)    prognoza opóźnienia [s] dla pytania,
  * learn_one(x, y)   odpowiedź na wcześniejsze pytanie x: faktyczne opóźnienie y [s].
Klasyfikacja "spóźniony" (y > 180 s) jest liczona automatycznie z prognozy.

Uruchomienie:  python -m transit.run          (zgłoszenie: python -m transit.run --export)
"""
import datetime as dt

from river import linear_model, optim

from student.features import LiveState, build_features


def _key(x: dict) -> tuple:
    return x["trip_id"], x["stop_sequence"], x["horizon_min"], x["scheduled_dt"]


class TramModel:
    """Stan sieci z obserwacji (LiveState) + regresja River na cechach."""

    def __init__(self):
        self.live = LiveState()
        # Regresja liczy w MINUTACH (cel y/60, prognoza ×60); dane i ranking są w sekundach.
        # SGD jest stabilne, gdy lr * ||x||^2 < 2: cechy do 30 min → lr 0.0005
        self.regressor = build_features() | linear_model.LinearRegression(optimizer=optim.SGD(0.0005))
        # TODO: ranking liczy MAE, a domyślna strata to błąd kwadratowy: spróbuj loss=optim.losses.Absolute()
        # TODO: porównaj inne optymalizatory (optim.Adam, optim.AdaGrad), learning rate, l2
        # TODO: (dla chętnych) tree.HoeffdingTreeRegressor, forest.ARFRegressor
        self._asked: dict = {}   # pytanie -> cechy LiveState z chwili pytania (do learn_one)

    def observe_one(self, obs: dict) -> None:
        self.live.update(obs)

    def predict_one(self, x: dict) -> float:
        live = self.live.features(x)
        # Odpowiedź przyjdzie później, a do tego czasu stan sieci się zmieni (zobaczymy nawet
        # obserwację tego właśnie przyjazdu). Uczymy się więc na cechach z CHWILI PYTANIA:
        # zapamiętujemy tylko je (kilka liczb), resztę przyniesie x w learn_one.
        self._asked[_key(x)] = live
        return self.regressor.predict_one({**x, **live}) * 60   # minuty → sekundy

    def learn_one(self, x: dict, y: float) -> None:
        live = self._asked.pop(_key(x), None)
        if live is None:   # pytanie sprzed startu modelu
            live = self.live.features(x)
        self.regressor.learn_one({**x, **live}, y / 60)          # sekundy → minuty
        # pytania bez odpowiedzi (przystanek pominięty w danych) nie mogą zostawać w pamięci w nieskończoność
        if len(self._asked) > 150_000:
            limit = x["asked_dt"] - dt.timedelta(days=2)
            self._asked = {k: v for k, v in self._asked.items() if k[3] >= limit}


def build_model():
    return TramModel()
