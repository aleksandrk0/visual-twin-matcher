#!/usr/bin/env python3
"""Прогон РЕАЛЬНОГО CV-пайплайна на синтетических изображениях (не на сигналах).

В отличие от bench/run_eval.py (закодированные сигналы), здесь геометрия
вычисляется НА ПИКСЕЛЯХ: ORB-фичи + BFMatcher(Hamming) + findHomography(RANSAC).
Пайплайн:
  изображения (imagery)
    → image-эмбеддинг (HOG⊕цвет⊕Hu) → косинус-предфильтр   [cv_backend]
    → ORB+RANSAC инлайнеры по парам ракурсов                [cv_backend]
    → robust_geom_verified (анти-template-leak)             [fusion, ядро-IP]
    → decide_pair (геометрия-гейт, VLM-вето)                [fusion, ядро-IP]
    → assemble_groups (union-find + clique)                 [grouping, ядро-IP]

VLM здесь не подключён (нет GPU/модели) → vlm_same=-1 (не проверяли, не вето).
Пороги откалиброваны под МАСШТАБ реальных ORB-инлайнеров на этих изображениях
(они на порядок меньше, чем синтетические сигналы synth.py), но САМА fusion-
логика и methods из src/vtm/fusion.py не меняются — только Thresholds-конфиг.
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # консоль cp1252
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import itertools                                              # noqa: E402

from vtm.imagery import make_product_views, make_template_leak_pair  # noqa: E402
from vtm import cv_backend as cv                              # noqa: E402
from vtm.fusion import (Thresholds, decide_pair,              # noqa: E402
                        robust_geom_verified, naive_geom_verified)
from vtm.grouping import assemble_groups                      # noqa: E402
from vtm.evaluate import confusion                            # noqa: E402

# Пороги под масштаб реальных ORB-инлайнеров (см. калибровку в README/тестах):
#   diff-пары ракурсов <= ~20 инлайнеров, same-пары >= ~80 → запас огромный.
IMG_TH = Thresholds(
    cos_hi=0.24,                 # косинус-предфильтр: высокий recall (не решает)
    geom_min_inliers=60,         # наивный max-гейт (для сравнения)
    robust_struct_inliers=60,    # «пара ракурсов структурно совпала»
    robust_min_pairs=2,          # twin, если >=2 пар ракурсов совпали
)


class ProdPair:
    """Пара ТОВАРОВ с реально вычисленными CV-сигналами (под confusion)."""

    __slots__ = ("a", "b", "same", "cos", "geom_inliers", "view_pairs", "vlm_same")

    def __init__(self, a, b, same, cos, view_pairs):
        self.a = a
        self.b = b
        self.same = same
        self.cos = cos
        self.view_pairs = view_pairs
        self.geom_inliers = max(view_pairs) if view_pairs else 0
        self.vlm_same = -1                               # VLM не подключён


def _max_emb_cos(views_a, embs_a, views_b, embs_b):
    """Лучший косинус по парам ракурсов (предфильтр работает по любому ракурсу)."""
    best = -1.0
    for ea in embs_a:
        for eb in embs_b:
            best = max(best, cv.cosine(ea, eb))
    return best


def main():
    N_PRODUCTS = 6
    VIEWS_PER = 3
    print("РЕАЛЬНЫЙ CV-пайплайн на изображениях (ORB+RANSAC, без torch)\n")
    print(f"товаров: {N_PRODUCTS} × ракурсов: {VIEWS_PER}  → "
          f"{N_PRODUCTS * VIEWS_PER} изображений")

    # 1. датасет: товар → ракурсы
    views = make_product_views(N_PRODUCTS, VIEWS_PER, seed=0)
    pids = sorted(views)
    embs = {p: [cv.embed(im) for im in views[p]] for p in pids}

    pairs = []

    # 2. ВСЕ пары товаров: позитивы (тот же id невозможен) → берём same=False кросс,
    #    а позитивы строим как «товар сам с собой через разные ракурсы».
    #    Позитив = две непересекающиеся половины ракурсов одного товара.
    for p in pids:
        vs = views[p]
        if len(vs) >= 2:
            half = len(vs) // 2
            va, vb = vs[:half] or vs[:1], vs[half:] or vs[-1:]
            ea, eb = embs[p][:half] or embs[p][:1], embs[p][half:] or embs[p][-1:]
            vp = cv.view_pair_inliers(va, vb)
            cos = _max_emb_cos(va, ea, vb, eb)
            pairs.append(ProdPair(p, f"{p}b", True, cos, vp))

    # 3. кросс-товарные негативы (easy): разные товары
    for a, b in itertools.combinations(pids, 2):
        vp = cv.view_pair_inliers(views[a], views[b])
        cos = _max_emb_cos(views[a], embs[a], views[b], embs[b])
        pairs.append(ProdPair(a, b, False, cos, vp))

    # 4. hard-негатив: template-leak (общий шаблон продавца у 2 разных товаров)
    leak_pairs = [(0, 1), (2, 3)]
    for k, (a, b) in enumerate(leak_pairs):
        va, vb = make_template_leak_pair(a, b, views_per=VIEWS_PER, seed=100 + k)
        vp = cv.view_pair_inliers(va, vb)
        ea = [cv.embed(im) for im in va]
        eb = [cv.embed(im) for im in vb]
        cos = _max_emb_cos(va, ea, vb, eb)
        pairs.append(ProdPair(f"leak{a}", f"leak{b}", False, cos, vp))

    pos = sum(1 for p in pairs if p.same)
    print(f"пар товаров: {len(pairs)} | SAME={pos}  DIFF={len(pairs) - pos} "
          f"(в т.ч. template-leak={len(leak_pairs)})\n")

    # 5. сигналы по отдельности vs fusion
    def _prefilter(p):
        return p.cos >= IMG_TH.cos_hi

    def _fusion(p):
        if not _prefilter(p):                            # дешёвый предфильтр
            return False
        gv = robust_geom_verified(p.view_pairs, IMG_TH)  # робаст-геометрия
        return decide_pair(p.cos, gv, p.vlm_same, IMG_TH) == "twin"

    signals = [
        ("эмбеддинг-предфильтр (cos>=0.24)", _prefilter),
        ("geom наивный (max inliers>=60)",
         lambda p: naive_geom_verified(p.geom_inliers, IMG_TH)),
        ("geom РОБАСТНЫЙ (>=2 ракурса>=60)",
         lambda p: robust_geom_verified(p.view_pairs, IMG_TH)),
        ("FUSION (предфильтр ∧ robust-geom)", _fusion),
    ]

    print(f"{'сигнал':<38}{'P':>7}{'R':>7}{'F1':>7}{'acc':>7}{'FP':>5}{'FN':>5}")
    print("-" * 69)
    for name, fn in signals:
        m = confusion(pairs, fn)
        print(f"{name:<38}{m['prec']:>7.1%}{m['rec']:>7.1%}{m['f1']:>7.1%}"
              f"{m['acc']:>7.1%}{m['fp']:>5}{m['fn']:>5}")

    # 6. диагностика инлайнеров (доказать реальную разделимость)
    same_max = [p.geom_inliers for p in pairs if p.same]
    diff_max = [p.geom_inliers for p in pairs if not p.same]
    print("\nmax-инлайнеры по парам ракурсов:")
    print(f"  SAME товары: min={min(same_max)} max={max(same_max)}")
    print(f"  DIFF товары: min={min(diff_max)} max={max(diff_max)}  "
          f"(template-leak: {[p.geom_inliers for p in pairs if str(p.a).startswith('leak')]})")

    # 7. сборка групп из fusion-рёбер
    twin_pairs = [(p.a, p.b) for p in pairs if _fusion(p)]
    groups = assemble_groups(twin_pairs)
    print(f"\ntwin-рёбер (fusion): {len(twin_pairs)} | групп собрано: {len(groups)}")


if __name__ == "__main__":
    main()
