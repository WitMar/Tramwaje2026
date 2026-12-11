"""Uruchomienie modelu na strumieniu, doba po dobie, tak jak na serwerze.

Przykłady (z katalogu tramwaje/):
    python -m transit.run                                  # model studenta, wszystkie dni
    python -m transit.run --model baseline:current_delay
    python -m transit.run --name v2 --days 2026-11-25:2026-12-10
    python -m transit.run --all-baselines                  # wszystkie modele odniesienia
    python -m transit.run --export                         # + zapisz student/model.pkl do zgłoszenia
    python -m transit.run --init student/model.pkl --days 2026-12-11:   # dalej od zapisanego modelu

Każda doba to transit.daily.process_day: po dobie stan (model + pytania bez odpowiedzi)
jest zapisywany przez pickle i odczytywany na następną dobę, dokładnie jak na serwerze.

Wyniki: results/<nazwa>/predictions.parquet, summary.csv, run.json, model.pkl, state/
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from . import config, daily, data, evaluate
from .baselines import BASELINES
from .daily import load_model  # noqa: F401  (używane też przez check.py)

SUBMISSION_PKL = config.ROOT / "student" / "model.pkl"
SUBMISSION_META = config.ROOT / "student" / "model.json"
MAX_SUBMISSION_MB = 200   # limit na serwerze (competition.toml: max_model_mb)


def run_one(spec: str, name: str, days: list[str], eval_from: str | None, save_model: bool,
            init: Path | None = None, export: bool = False) -> pd.DataFrame:
    out = config.RESULTS_DIR / name
    state_dir = out / "state"
    shutil.rmtree(state_dir, ignore_errors=True)
    src = f"{init} (start)" if init else spec
    print(f"\n=== {name}  ({src})  dni: {days[0]} … {days[-1]} ({len(days)})")
    t0 = time.time()
    state = daily.new_state(spec, init)   # daily.DailyError → obsługa w main()
    preds = []
    for d in days:
        pred, state = daily.process_day(state_dir, d, spec, init, state=state)
        preds.append(pred)
    pred = pd.concat(preds, ignore_index=True)
    eval_ts = int(pd.Timestamp(eval_from, tz=config.TZ).timestamp()) if eval_from else None
    summary = evaluate.summarize(pred, eval_from_ts=eval_ts)

    pred.to_parquet(out / "predictions.parquet", index=False)
    summary.to_csv(out / "summary.csv")
    (out / "run.json").write_text(json.dumps({
        "model": spec, "init": str(init) if init else None, "days": days, "eval_from": eval_from,
        "seconds": round(time.time() - t0, 1), "late_threshold_s": config.LATE_THRESHOLD_S,
        "created": pd.Timestamp.now(tz=config.TZ).isoformat(),
        "model_mb": state["meta"]["history"][-1]["model_mb"],
    }, indent=2))
    model_pkl = state_dir / "model.pkl"
    if save_model:
        shutil.copyfile(model_pkl, out / "model.pkl")
    if export:
        shutil.copyfile(model_pkl, SUBMISSION_PKL)
        SUBMISSION_META.write_text(json.dumps({
            "trained_until": days[-1], "model": spec, "init": str(init) if init else None,
            "created": pd.Timestamp.now(tz=config.TZ).isoformat()}, indent=2))
        mb = SUBMISSION_PKL.stat().st_size / 1e6
        print(f"  zapisano {SUBMISSION_PKL.relative_to(config.ROOT)} ({mb:.1f} MB, nauczony do {days[-1]})")
        if mb > MAX_SUBMISSION_MB:
            print(f"  UWAGA: plik większy niż {MAX_SUBMISSION_MB} MB, serwer go nie przyjmie")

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
    p.add_argument("--init", type=Path, help="zacznij od zapisanego modelu (.pkl) zamiast build_model()")
    p.add_argument("--export", action="store_true", help="zapisz model po ostatniej dobie do student/model.pkl")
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
        try:
            run_one(spec, name, days, a.eval_from, not a.no_save_model, a.init,
                    a.export and not a.all_baselines)
        except daily.DailyError as e:
            print(f"BŁĄD: {e}", file=sys.stderr)
            sys.exit(e.code)


if __name__ == "__main__":
    main()
