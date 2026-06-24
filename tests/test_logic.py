"""Тесты решающей логики, робастной агрегации, сборки групп и бенчмарка."""
from vtm.fusion import (Thresholds, decide_pair,
                        robust_geom_verified, naive_geom_verified)
from vtm.grouping import assemble_groups
from vtm.synth import make_pairs
from vtm.evaluate import confusion, group_purity

th = Thresholds()


def test_decide_pair_geometry_mandatory():
    assert decide_pair(0.99, False, 1, th) == "reject"   # нет геометрии → reject
    assert decide_pair(0.80, True, 1, th) == "reject"    # cos ниже порога → reject
    assert decide_pair(0.99, True, 0, th) == "reject"    # VLM-вето
    assert decide_pair(0.99, True, 1, th) == "twin"      # всё прошло
    assert decide_pair(0.99, True, -1, th) == "twin"     # VLM не проверяли → не вето


def test_robust_beats_naive_on_template_leak():
    vp = [300, 20, 15]                                   # одна сильная пара (шаблон)
    assert naive_geom_verified(max(vp), th) is True      # наив обманут
    assert robust_geom_verified(vp, th) is False         # робаст отверг
    assert robust_geom_verified([300, 200, 15], th) is True   # две сильные → twin


def test_grouping_clique_refinement():
    pairs = [(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4), (1, 5)]
    groups = assemble_groups(pairs, min_group_size=2)
    assert len(groups) == 1
    assert groups[0] == {1, 2, 3, 4}                     # фантом 5 отсечён


def test_benchmark_separability_and_fusion_precision():
    pairs, items = make_pairs(seed=0)

    def fusion(p):
        return decide_pair(p.cos, robust_geom_verified(p.view_pairs, th),
                           p.vlm_same, th) == "twin"

    mf = confusion(pairs, fusion)
    assert mf["prec"] >= 0.95 and mf["rec"] >= 0.80      # fusion: высокая точность
    mr = confusion(pairs, lambda p: robust_geom_verified(p.view_pairs, th))
    mn = confusion(pairs, lambda p: naive_geom_verified(p.geom_inliers, th))
    assert mr["prec"] > mn["prec"]                       # робаст точнее наивного
    assert confusion(pairs, lambda p: p.txt >= 0.97)["prec"] < 0.6   # текст бесполезен

    twin_pairs = [(p.a, p.b) for p in pairs if fusion(p)]
    purity, _ = group_purity(assemble_groups(twin_pairs), items)
    assert purity >= 0.95


def test_determinism():
    a, _ = make_pairs(seed=0)
    b, _ = make_pairs(seed=0)
    assert [p.geom_inliers for p in a] == [p.geom_inliers for p in b]
