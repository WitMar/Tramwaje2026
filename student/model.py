"""TU PRACUJESZ: model River.

build_model() musi zwrócić obiekt z metodami predict_one(x) i learn_one(x, y),
gdzie y to opóźnienie w sekundach. Klasyfikacja "spóźniony" (y > 180 s) jest
liczona automatycznie z prognozy regresji.

Uruchomienie:  python -m transit.run
"""
from river import linear_model, optim

from student.features import build_features


def build_model():
    # SGD jest stabilne, gdy lr * ||x||^2 < 2: trzymaj cechy w skali ~[-5, 5]
    return build_features() | linear_model.LinearRegression(optimizer=optim.SGD(0.005))
    # TODO: porównaj inne optymalizatory (optim.Adam, optim.AdaGrad), learning rate, l2
    # TODO: (dla chętnych) tree.HoeffdingTreeRegressor, forest.ARFRegressor
