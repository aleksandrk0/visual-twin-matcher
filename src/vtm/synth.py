"""Синтетический бенчмарк near-duplicate: сигналы по парам с эмпирической разделимостью.

ЭТО НЕ реальные маркетплейс-данные. Бенчмарк кодирует КАЧЕСТВЕННЫЕ характеристики
сигналов, наблюдённые в проде, и служит для проверки КОРРЕКТНОСТИ fusion-логики и
МЕТОДИКИ оценки — а не для рекламы абсолютного скора. Закодированные факты:
  - geom разделяет чисто (истинные двойники >> разные по structural inliers);
  - hard-негативы (общий шаблон продавца) дают ОДНУ высоко-инлайнерную пару ракурсов
    → обманывают наивный max-гейт, но не робастную агрегацию (нужно >=2 сильных);
  - text (E5) недискриминативен (generic-заголовки ~0.88 и у same, и у diff);
  - VLM асимметрично шумит: врёт 'same' на hard-инфографиках → годен только как вето.
"""
import random
from dataclasses import dataclass, field


@dataclass
class Pair:
    a: int
    b: int
    same: bool
    cos: float                       # DINOv2 косинус
    geom_inliers: int                # max по парам ракурсов (наивный сигнал)
    txt: float                       # E5 косинус (недискриминативен)
    vlm_same: int                    # -1/0/1 вердикт VLM
    view_pairs: list = field(default_factory=list)   # инлайнеры по парам ракурсов


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _gen(rng, a, b, same, kind="easy"):
    """kind для негативов: 'easy' | 'template' (шаблон-leak) | 'geom_fool' (похожий экстерьер)."""
    if same:
        n = rng.randint(2, 5)
        vp = [int(_clip(rng.lognormvariate(5.5, 0.4), 150, 1500)) for _ in range(n)]
        cos = _clip(rng.gauss(0.95, 0.02), 0.80, 0.999)
        txt = _clip(rng.gauss(0.90, 0.03), 0.70, 0.99)
        vlm = 1 if rng.random() < 0.92 else 0           # изредка ошибается → вето стоит recall
    elif kind == "template":                            # 1 сильная пара ракурсов (общий шаблон)
        n = rng.randint(2, 5)
        vp = ([int(_clip(rng.lognormvariate(5.4, 0.4), 150, 500))]
              + [int(_clip(rng.gauss(20, 8), 2, 45)) for _ in range(n - 1)])
        cos = _clip(rng.gauss(0.91, 0.02), 0.80, 0.97)
        txt = _clip(rng.gauss(0.88, 0.04), 0.60, 0.98)
        vlm = 1 if rng.random() < 0.45 else 0           # VLM врёт 'same' на шаблоне
    elif kind == "geom_fool":                           # разные товары, похожий экстерьер: >=2 сильных
        n = rng.randint(3, 5)
        strong = max(2, n // 2)
        vp = ([int(_clip(rng.lognormvariate(5.4, 0.4), 150, 600)) for _ in range(strong)]
              + [int(_clip(rng.gauss(25, 8), 2, 45)) for _ in range(n - strong)])
        cos = _clip(rng.gauss(0.93, 0.02), 0.80, 0.99)
        txt = _clip(rng.gauss(0.88, 0.04), 0.60, 0.98)
        vlm = 0 if rng.random() < 0.85 else 1           # VLM надёжно ловит 'different' (деталь видна)
    else:                                               # easy: всё низкое
        n = rng.randint(2, 5)
        vp = [int(_clip(rng.gauss(20, 8), 2, 45)) for _ in range(n)]
        cos = _clip(rng.gauss(0.60, 0.15), 0.20, 0.92)
        txt = _clip(rng.gauss(0.88, 0.04), 0.60, 0.98)
        vlm = 0 if rng.random() < 0.90 else 1
    return Pair(a, b, same, cos, max(vp), txt, vlm, vp)


def make_pairs(n_items=80, template_frac=0.30, geom_fool_frac=0.12, seed=0):
    """Возвращает (pairs, items): пары с сигналами + список GT-товаров (списки артикулов)."""
    rng = random.Random(seed)
    pairs, items, aid = [], [], 0
    # 1. позитивы: пары листингов одного товара
    for _ in range(n_items):
        k = rng.randint(1, 3)
        members = list(range(aid, aid + k))
        aid += k
        items.append(members)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append(_gen(rng, members[i], members[j], True))
    # 2. негативы: easy / template (шаблон-leak) / geom_fool (похожий экстерьер)
    flat = [m for ms in items for m in ms]
    for _ in range(len(pairs)):                          # баланс ~50/50
        a, b = rng.sample(flat, 2)
        r = rng.random()
        kind = "geom_fool" if r < geom_fool_frac else (
            "template" if r < geom_fool_frac + template_frac else "easy")
        pairs.append(_gen(rng, a, b, False, kind=kind))
    return pairs, items
