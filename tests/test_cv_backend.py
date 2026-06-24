"""Тесты реального CV-бэкенда: ORB+RANSAC геометрия, эмбеддинг, e2e-пайплайн.

Гоняют НАСТОЯЩУЮ геометрию на синтетических изображениях. Требуют optional
deps [backends] (numpy, opencv-python, Pillow); если их нет — skip (CI ставит
их отдельным шагом, ядро остаётся stdlib).
"""
import itertools

import pytest

cv = pytest.importorskip("cv2")          # skip без opencv
np = pytest.importorskip("numpy")
pytest.importorskip("PIL")

from vtm import cv_backend as cvb        # noqa: E402
from vtm.imagery import (make_product_views, make_template_leak_pair,   # noqa: E402
                         render_product, augment_listing)
from vtm.fusion import (Thresholds, decide_pair,                        # noqa: E402
                        robust_geom_verified, naive_geom_verified)
from vtm.grouping import assemble_groups                                # noqa: E402

# Пороги под масштаб реальных ORB-инлайнеров на этих изображениях.
IMG_TH = Thresholds(cos_hi=0.24, geom_min_inliers=60,
                    robust_struct_inliers=60, robust_min_pairs=2)


def test_orb_more_inliers_on_same_than_different():
    """ORB+RANSAC: листинги одного товара дают БОЛЬШЕ инлайнеров, чем разные."""
    base0 = render_product(0)
    base1 = render_product(1)
    a1 = augment_listing(base0, seed=11)
    a2 = augment_listing(base0, seed=22)          # тот же товар, др. аугментация
    b1 = augment_listing(base1, seed=33)          # другой товар

    same_inl = cvb.geom_inliers(a1, a2)
    diff_inl = cvb.geom_inliers(a1, b1)

    assert same_inl > diff_inl                     # геометрия разделяет
    assert same_inl >= IMG_TH.robust_struct_inliers   # same проходит гейт
    assert diff_inl < IMG_TH.robust_struct_inliers    # diff не проходит


def test_geom_separation_across_dataset():
    """На наборе товаров: min(same-инлайнеры) > max(diff-инлайнеры) — чистый разрыв."""
    views = make_product_views(n_products=4, views_per=2, seed=0)
    pids = sorted(views)
    flat = [(p, im) for p in pids for im in views[p]]

    same, diff = [], []
    for (pa, ia), (pb, ib) in itertools.combinations(flat, 2):
        inl = cvb.geom_inliers(ia, ib)
        (same if pa == pb else diff).append(inl)

    assert min(same) > max(diff)                   # полное разделение классов


def test_robust_rejects_template_leak_real_pixels():
    """template-leak на реальных пикселях: 1 сильная пара ракурсов обманывает наив,
    но не робаст (нужно >=2)."""
    va, vb = make_template_leak_pair(0, 1, views_per=3, seed=100)
    vp = cvb.view_pair_inliers(va, vb)

    strong = [x for x in vp if x >= IMG_TH.robust_struct_inliers]
    assert len(strong) == 1                        # ровно один общий шаблон
    assert naive_geom_verified(max(vp), IMG_TH) is True       # наив обманут
    assert robust_geom_verified(vp, IMG_TH) is False          # робаст отверг


def test_embedding_prefilter_high_recall():
    """Эмбеддинг-предфильтр (cos>=cos_hi) сохраняет recall на истинных парах."""
    views = make_product_views(n_products=4, views_per=2, seed=0)
    for p, vs in views.items():
        c = cvb.embed_cosine(vs[0], vs[1])         # тот же товар
        assert c >= IMG_TH.cos_hi                  # предфильтр не режет истинные


def test_pipeline_end_to_end():
    """Полный e2e: эмбеддинг → ORB+RANSAC → robust → decide_pair → assemble_groups."""
    views = make_product_views(n_products=4, views_per=3, seed=0)
    pids = sorted(views)
    embs = {p: [cvb.embed(im) for im in views[p]] for p in pids}

    def best_cos(a, b):
        return max(cvb.cosine(ea, eb) for ea in embs[a] for eb in embs[b])

    twin_pairs = []
    # позитивы: товар сам с собой (две половины ракурсов)
    for p in pids:
        vs = views[p]
        h = len(vs) // 2
        vp = cvb.view_pair_inliers(vs[:h], vs[h:])
        cos = max(cvb.cosine(ea, eb) for ea in embs[p][:h] for eb in embs[p][h:])
        gv = robust_geom_verified(vp, IMG_TH)
        if cos >= IMG_TH.cos_hi and decide_pair(cos, gv, -1, IMG_TH) == "twin":
            twin_pairs.append((p, f"{p}_b"))
    # негативы: разные товары не должны давать twin
    for a, b in itertools.combinations(pids, 2):
        vp = cvb.view_pair_inliers(views[a], views[b])
        cos = best_cos(a, b)
        gv = robust_geom_verified(vp, IMG_TH)
        verdict = (cos >= IMG_TH.cos_hi
                   and decide_pair(cos, gv, -1, IMG_TH) == "twin")
        assert verdict is False                    # разные товары → не twin

    groups = assemble_groups(twin_pairs)
    assert len(twin_pairs) == len(pids)            # каждый товар склеил свои половины
    assert len(groups) == len(pids)                # по группе на товар
    assert all(len(g) == 2 for g in groups)        # каждая группа = (товар, товар_b)


def test_determinism_fixed_seed():
    """Детерминизм: те же seed → те же изображения, эмбеддинги и инлайнеры."""
    v1 = make_product_views(n_products=3, views_per=2, seed=7)
    v2 = make_product_views(n_products=3, views_per=2, seed=7)

    for p in v1:
        for im1, im2 in zip(v1[p], v2[p]):
            a1 = np.asarray(im1)
            a2 = np.asarray(im2)
            assert a1.shape == a2.shape
            assert np.array_equal(a1, a2)          # пиксельный детерминизм

    # инлайнеры тоже детерминированы
    i1 = cvb.geom_inliers(v1[0][0], v1[0][1])
    i2 = cvb.geom_inliers(v2[0][0], v2[0][1])
    assert i1 == i2

    # эмбеддинг детерминирован
    e1 = cvb.embed(v1[0][0])
    e2 = cvb.embed(v2[0][0])
    assert np.allclose(e1, e2)
