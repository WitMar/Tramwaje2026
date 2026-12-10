"""Uruchomienie modelu na strumieniu pytań i zapis wyników.

Przykłady (z katalogu tramwaje/):
    python -m transit.run                                  # model studenta, wszystkie dni
    python -m transit.run --model baseline:current_delay
    python -m transit.run --model student.model:build_model --name v2 --days 2026-11-25:2026-12-10
    python -m transit.run --all-baselines                  # wszystkie modele odniesienia

Wyniki: results/<nazwa>/predictions.parquet, summary.csv, model.pkl
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import sys
import time

import pandas as pd

from . import config, data, evaluate, stream
from .baselines import BASELINES


def load_model(spec: str):
    """'baseline:<nazwa>' albo '<moduł>:<funkcja>' zwracająca model River."""
    mod, _, fn = spec.partition(":")
    if mod == "baseline":
        return BASELINES[fn]()
    return getattr(importlib.import_module(mod), fn or "build_model")()


def run_one(spec: str, name: str, days: list[str], eval_from: str | None, save_model: bool) -> pd.DataFrame:
    model = load_model(spec)
    for m in ("predict_one", "learn_one"):
        if not hasattr(model, m):
            sys.exit(f"Model z {spec} nie ma metody {m}()")
    print(f"\n=== {name}  ({spec})  dni: {days[0]} … {days[-1]} ({len(days)})")
    t0 = time.time()
    pred = evaluate.run(model, stream.replay(days))
    eval_ts = int(pd.Timestamp(eval_from, tz=config.TZ).timestamp()) if eval_from else None
    summary = evaluate.summarize(pred, eval_from_ts=eval_ts)

    out = config.RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    summary.to_csv(out / "summary.csv")
    (out / "run.json").write_text(json.dumps({
        "model": spec, "days": days, "eval_from": eval_from, "seconds": round(time.time() - t0, 1),
        "late_threshold_s": config.LATE_THRESHOLD_S, "created": pd.Timestamp.now(tz=config.TZ).isoformat(),
    }, indent=2))
    if save_model:
        try:
            (out / "model.pkl").write_bytes(pickle.dumps(model))
        except Exception as e:  # np. lambdy w FuncTransformer
            print(f"  (nie zapisano modelu: {e}; używaj zwykłych funkcji zamiast lambd)")

    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160,
                           "display.max_columns", None):
        print(summary)
    print(f"  czas: {time.time() - t0:.0f} s  →  {out}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="student.model:build_model")
    p.add_argument("--name", help="nazwa uruchomienia (domyślnie z --model)")
    p.add_argument("--days", help="zakres 'od:do' lub lista 'd1,d2' (domyślnie wszystkie dni)")
    p.add_argument("--eval-from", help="liczyć metryki tylko dla pytań od tej daty (model uczy się od początku)")
    p.add_argument("--all-baselines", action="store_true")
    p.add_argument("--no-save-model", action="store_true")
    a = p.parse_args()

    days = data.parse_days(a.days)
    if not days:
        sys.exit(f"Brak etykiet w {config.DATA_DIR / 'labels'} dla --days={a.days}")
    specs = [f"baseline:{b}" for b in BASELINES] if a.all_baselines else [a.model]
    for spec in specs:
        name = a.name if a.name and len(specs) == 1 else spec.replace("baseline:", "baseline_").replace(
            "student.model:build_model", "student").replace(":", "_")
        run_one(spec, name, days, a.eval_from, not a.no_save_model)


if __name__ == "__main__":
    main()
