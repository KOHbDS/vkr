#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Dict, Any, List

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    if not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def load_by_uid(path: str) -> Dict[str, Dict[str, Any]]:
    return {row.get("uid"): row for row in read_jsonl(path) if row.get("uid")}

def winner_label(row: Dict[str, Any]) -> str:
    """
    Возвращает лейбл победителя в терминах 'модели' (не A/B), либо 'tie'.
    Предпочитает поле winner_model, иначе маппит winner через models.
    """
    if not row:
        return "tie"
    wm = row.get("winner_model")
    if isinstance(wm, str) and wm:
        return wm
    w = row.get("winner")
    if w not in ("A", "B"):
        return "tie"
    models = row.get("models") or {}
    label = models.get(w)
    return label if isinstance(label, str) and label else "tie"

def infer_models(normal_records: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """
    Берём первые доступные labels моделей из normal.jsonl:
    models = {"A": nameA, "B": nameB}
    """
    for _, row in normal_records.items():
        models = row.get("models")
        if isinstance(models, dict) and "A" in models and "B" in models:
            a = models.get("A")
            b = models.get("B")
            if isinstance(a, str) and isinstance(b, str) and a and b:
                return {"A": a, "B": b}
    return {"A": "model_A", "B": "model_B"}

def aggregate_scores(scores_dir: str, normal_name: str = "normal.jsonl", inverted_name: str = "inverted.jsonl", out_name: str = "summary.json") -> Dict[str, Any]:
    normal_path = os.path.join(scores_dir, normal_name)
    inverted_path = os.path.join(scores_dir, inverted_name)

    norm = load_by_uid(normal_path)
    inv  = load_by_uid(inverted_path)

    if not norm or not inv:
        raise RuntimeError(f"Нет данных: normal: {len(norm)} записей, inverted: {len(inv)} записей")

    # labels моделей (как они фигурируют в результатах судьи)
    models_ab = infer_models(norm)
    nameA = models_ab["A"]
    nameB = models_ab["B"]

    # Счётчики
    wins = {nameA: 0, nameB: 0, "tie": 0}
    considered = 0
    missing_normal = 0
    missing_inverted = 0

    # Пересекаем по uid
    uids = set(norm.keys()) & set(inv.keys())
    for uid in uids:
        rn = norm.get(uid)
        ri = inv.get(uid)
        if not rn:
            missing_normal += 1
            continue
        if not ri:
            missing_inverted += 1
            continue

        wn = winner_label(rn)  # label модели или "tie"
        wi = winner_label(ri)

        # Правило:
        # - победа модели засчитывается только если wn == wi == <та же модель>
        # - любые остальные комбинации — tie
        if wn == wi and wn not in ("tie", "", None):
            wins[wn] = wins.get(wn, 0) + 1
        else:
            wins["tie"] += 1

        considered += 1

    total_pairs = considered  # только те, у кого есть обе стороны
    rates = {}
    if total_pairs > 0:
        for k, v in wins.items():
            rates[k] = v / total_pairs
    else:
        rates = {k: 0.0 for k in wins.keys()}

    summary = {
        "scores_dir": os.path.abspath(scores_dir),
        "files": {"normal": normal_path, "inverted": inverted_path},
        "models": {"A": nameA, "B": nameB},
        "totals": {
            "pairs_considered": total_pairs,
            "missing_normal": missing_normal,
            "missing_inverted": missing_inverted
        },
        "wins": wins,
        "win_rate": rates
    }

    out_path = os.path.join(scores_dir, out_name)
    os.makedirs(scores_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary

def build_argparser():
    p = argparse.ArgumentParser(description="Агрегатор итогового скора по результатам судейства (normal + inverted).")
    p.add_argument("--scores-dir", required=True, help="Папка, где лежат normal.jsonl и inverted.jsonl.")
    p.add_argument("--normal-filename", default="normal.jsonl", help="Имя файла для normal-порядка.")
    p.add_argument("--inverted-filename", default="inverted.jsonl", help="Имя файла для inverted-порядка.")
    p.add_argument("--out-filename", default="summary.json", help="Имя финального JSON с результатом.")
    return p

def main():
    args = build_argparser().parse_args()
    summary = aggregate_scores(
        scores_dir=args.scores_dir,
        normal_name=args.normal_filename,
        inverted_name=args.inverted_filename,
        out_name=args.out_filename
    )

    # Краткий вывод
    nameA = summary["models"]["A"]
    nameB = summary["models"]["B"]
    wins = summary["wins"]
    pairs = summary["totals"]["pairs_considered"]
    print(f"Models: A={nameA}, B={nameB}")
    print(f"Pairs considered: {pairs}")
    print(f"Wins: {nameA}={wins.get(nameA,0)}, {nameB}={wins.get(nameB,0)}, tie={wins.get('tie',0)}")
    print(f"Summary saved to: {os.path.join(summary['scores_dir'], 'summary.json')}")

if __name__ == "__main__":
    main()
