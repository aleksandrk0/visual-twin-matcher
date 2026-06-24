"""visual-twin-matcher: калиброванный мультисигнальный матчинг near-duplicate.

Геометрия-решающая, VLM — только вето, текст вне решения; робастная
мульти-ракурсная агрегация против template-leakage; сборка групп union-find +
clique-refinement. Бэкенды эмбеддинга/геометрии/VLM — подключаемые адаптеры.
"""
from .fusion import Thresholds, decide_pair, robust_geom_verified
from .grouping import UnionFind, assemble_groups, refine_clique

__all__ = [
    "Thresholds", "decide_pair", "robust_geom_verified",
    "UnionFind", "assemble_groups", "refine_clique",
]
