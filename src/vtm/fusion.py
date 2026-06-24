"""Калиброванное правило пары: геометрия-решающая, VLM — только вето.

Эмпирический вывод из прод-калибровки (на реальных маркетплейс-данных, не в репо):
  - geom (LightGlue+RANSAC inliers) — ЧИСТЫЙ разделитель → обязательный гейт;
  - VLM на полных инфографиках врёт ('same' для разных брендов) → только ВЕТО;
  - text (E5 косинус) недискриминативен (generic-заголовки) → в решении НЕ участвует;
  - max-пара ракурсов обманывается общим шаблоном продавца → робастная агрегация.
"""
from dataclasses import dataclass


@dataclass
class Thresholds:
    cos_hi: float = 0.90            # DINOv2 косинус: дешёвый предфильтр
    geom_min_inliers: int = 90     # наивный одиночный гейт (центр разрыва 40|134)
    robust_struct_inliers: int = 150   # «пара ракурсов структурно совпала»
    robust_min_pairs: int = 2      # twin, если >= стольких пар ракурсов совпали
    vlm_veto_min_conf: float = 0.6


def decide_pair(cos: float, geom_verified: bool, vlm_same: int,
                th: Thresholds = Thresholds()) -> str:
    """Вердикт пары: 'twin' | 'reject'. Геометрия — обязательный гейт.

    cos: DINOv2 косинус | geom_verified: геометрия подтвердила (наивно/робастно)
    vlm_same: -1 не проверяли / 0 нет / 1 да (VLM только ветирует).
    """
    if cos < th.cos_hi:            # 1. дешёвый предфильтр
        return "reject"
    if not geom_verified:          # 2. геометрия обязательна
        return "reject"
    if vlm_same == 0:              # 3. VLM-вето (только отвергает)
        return "reject"
    return "twin"                  # 4. geom прошёл И VLM не отверг


def robust_geom_verified(view_pair_inliers, th: Thresholds = Thresholds()) -> bool:
    """Робастная агрегация: twin, если >= min_pairs пар ракурсов структурно совпали.

    Растворяет template-leakage: одна общая страница-шаблон продавца даёт ОДНУ
    высоко-инлайнерную пару и обманывает max-агрегацию; требование >=2 сильных
    пар ракурсов это убирает.
    """
    strong = sum(1 for x in view_pair_inliers if x >= th.robust_struct_inliers)
    return strong >= th.robust_min_pairs


def naive_geom_verified(geom_inliers: int, th: Thresholds = Thresholds()) -> bool:
    """Наивный одиночный гейт (для сравнения с робастным)."""
    return geom_inliers >= th.geom_min_inliers
