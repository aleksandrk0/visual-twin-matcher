#!/usr/bin/env python3
"""Прогон бенчмарка: сравнение сигналов по отдельности и fusion + сборка групп.

Воспроизводит КАЧЕСТВЕННЫЕ выводы прод-калибровки на синтетическом сете:
геометрия разделяет; наивный max-гейт ловит template-leak (FP); робастная
агрегация это чинит; текст бесполезен; VLM один шумит; fusion — лучшая точность.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # консоль cp1252
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vtm.synth import make_pairs                                   # noqa: E402
from vtm.fusion import (Thresholds, decide_pair,                  # noqa: E402
                        robust_geom_verified, naive_geom_verified)
from vtm.evaluate import confusion, group_purity                  # noqa: E402
from vtm.grouping import assemble_groups                          # noqa: E402

th = Thresholds()
pairs, items = make_pairs(seed=0)
pos = sum(1 for p in pairs if p.same)
print(f"пар: {len(pairs)} | SAME={pos} ({pos/len(pairs):.0%})  DIFF={len(pairs)-pos}\n")


def _fusion(p):
    return decide_pair(p.cos, robust_geom_verified(p.view_pairs, th), p.vlm_same, th) == "twin"


signals = [
    ("cos>=0.90 (один)",             lambda p: p.cos >= th.cos_hi),
    ("text-гард txt>=0.97",          lambda p: p.txt >= 0.97),
    ("VLM один",                     lambda p: p.vlm_same == 1),
    ("geom наивный (max>=90)",       lambda p: naive_geom_verified(p.geom_inliers, th)),
    ("geom РОБАСТНЫЙ (>=2 ракурса)",  lambda p: robust_geom_verified(p.view_pairs, th)),
    ("FUSION (cos & robust-geom & не-veto)", _fusion),
]

print(f"{'сигнал':<40}{'P':>7}{'R':>7}{'F1':>7}{'acc':>7}{'FP':>5}{'FN':>5}")
print("-" * 71)
for name, fn in signals:
    m = confusion(pairs, fn)
    print(f"{name:<40}{m['prec']:>7.1%}{m['rec']:>7.1%}{m['f1']:>7.1%}"
          f"{m['acc']:>7.1%}{m['fp']:>5}{m['fn']:>5}")

# Сборка групп из fusion-рёбер
twin_pairs = [(p.a, p.b) for p in pairs if _fusion(p)]
groups = assemble_groups(twin_pairs)
purity, pure = group_purity(groups, items)
print(f"\nгрупп собрано: {len(groups)} | чистых (один товар): {pure} ({purity:.0%})")
