"""Генерация синтетических «товарных» изображений для реального CV-пайплайна.

ЭТО НЕ реальные маркетплейс-фото. Модуль рисует узнаваемый «товар» (богатый
текстурой паттерн со множеством углов/контуров — чтобы ORB нашёл фичи) и
порождает несколько «листингов» через реалистичные аугментации: кроп, поворот,
смена фона, наложение стикеров/бейджей, JPEG-перекомпрессия, лёгкая перспектива.

Разные товары = разные базовые паттерны/цвета/формы → у ORB+RANSAC мало
инлайнеров между ними и много между листингами одного товара. Так демо гоняет
НАСТОЯЩУЮ геометрию, а не закодированные числа.

Зависит от numpy + Pillow (optional deps [backends]). Детерминирован при seed.
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------- базовый товар

def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _palette(rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Случайная палитра из 4 насыщенных цветов (разная у разных товаров)."""
    base = rng.integers(0, 360, size=4)
    cols = []
    for h in base:
        # HSV → RGB вручную (без зависимости от colorsys-точности)
        s, v = 0.75, 0.85
        c = v * s
        x = c * (1 - abs((h / 60.0) % 2 - 1))
        m = v - c
        h = int(h)
        if h < 60:
            r, g, b = c, x, 0
        elif h < 120:
            r, g, b = x, c, 0
        elif h < 180:
            r, g, b = 0, c, x
        elif h < 240:
            r, g, b = 0, x, c
        elif h < 300:
            r, g, b = x, 0, c
        else:
            r, g, b = c, 0, x
        cols.append((int((r + m) * 255), int((g + m) * 255), int((b + m) * 255)))
    return cols


def render_product(product_id: int, size: int = 320, seed: int | None = None) -> Image.Image:
    """Базовое изображение товара: уникальный по product_id богатый паттерн.

    Рисует решётку из разноцветных геометрических примитивов (прямоугольники,
    эллипсы, линии, треугольники) с уникальным расположением — даёт сотни
    стабильных ORB-углов. Идентичен при одинаковом product_id.
    """
    if seed is None:
        seed = 1000 + product_id * 9973                 # детерминизм по товару
    rng = _rng(seed)
    cols = _palette(rng)
    bg = tuple(int(c) for c in rng.integers(225, 256, size=3))
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)

    # 1. сетка ячеек со случайными примитивами (углы → ORB-фичи)
    cells = 6
    step = size // cells
    kinds = rng.integers(0, 5, size=cells * cells)
    rot = rng.uniform(0, math.pi, size=cells * cells)
    k = 0
    for cy in range(cells):
        for cx in range(cells):
            x0, y0 = cx * step + 6, cy * step + 6
            x1, y1 = x0 + step - 12, y0 + step - 12
            col = cols[(cx + cy + product_id) % len(cols)]
            kind = kinds[k]
            if kind == 0:
                d.rectangle([x0, y0, x1, y1], outline=col, width=3)
                d.rectangle([x0 + 5, y0 + 5, x1 - 5, y1 - 5], fill=col)
            elif kind == 1:
                d.ellipse([x0, y0, x1, y1], outline=col, width=4)
            elif kind == 2:
                cxm, cym = (x0 + x1) / 2, (y0 + y1) / 2
                r = (x1 - x0) / 2
                pts = [(cxm + r * math.cos(rot[k] + a),
                        cym + r * math.sin(rot[k] + a))
                       for a in (0, 2.094, 4.188)]
                d.polygon(pts, fill=col)
            elif kind == 3:
                d.line([x0, y0, x1, y1], fill=col, width=4)
                d.line([x0, y1, x1, y0], fill=col, width=4)
            else:
                d.rectangle([x0, y0, x1, y1], outline=col, width=2)
                d.line([x0, (y0 + y1) // 2, x1, (y0 + y1) // 2], fill=col, width=3)
            k += 1

    # 2. диагональный «логотип»-маркер (уникальная подпись товара)
    sig = cols[product_id % len(cols)]
    for i in range(0, size, 24):
        shade = ((i // 24 + product_id) % 2)
        if shade:
            d.line([0, i, i, 0], fill=sig, width=1)
    return img


# ------------------------------------------------------------------ аугментации

def _add_background(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Подложить случайный фон (товар обычно не на белом)."""
    w, h = img.size
    bg = Image.new("RGB", (w, h),
                   tuple(int(c) for c in rng.integers(40, 220, size=3)))
    bd = ImageDraw.Draw(bg)
    for _ in range(int(rng.integers(2, 6))):           # шумовые пятна фона
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        x1, y1 = x0 + rng.integers(20, 120), y0 + rng.integers(20, 120)
        bd.rectangle([int(x0), int(y0), int(x1), int(y1)],
                     fill=tuple(int(c) for c in rng.integers(40, 220, size=3)))
    scale = float(rng.uniform(0.78, 0.95))
    sw, sh = int(w * scale), int(h * scale)
    small = img.resize((sw, sh), Image.BILINEAR)
    ox, oy = int(rng.integers(0, w - sw + 1)), int(rng.integers(0, h - sh + 1))
    bg.paste(small, (ox, oy))
    return bg


def _add_stickers(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Наложить бейджи/стикеры маркетплейса (скидка, «хит», иконки)."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, h = img.size
    try:
        font = ImageFont.load_default()
    except Exception:                                  # шрифт недоступен
        font = None
    labels = ["-30%", "ХИТ", "NEW", "★", "-50%"]
    for _ in range(int(rng.integers(1, 4))):
        x = int(rng.integers(0, max(1, w - 60)))
        y = int(rng.integers(0, max(1, h - 30)))
        col = tuple(int(c) for c in rng.integers(180, 256, size=3))
        d.rectangle([x, y, x + 52, y + 22],
                    fill=tuple(int(c) for c in rng.integers(180, 256, size=3)))
        lbl = labels[int(rng.integers(0, len(labels)))]
        if font is not None:
            d.text((x + 4, y + 4), lbl, fill=col, font=font)
        else:
            d.text((x + 4, y + 4), lbl, fill=col)
    return img


def _perspective(img: Image.Image, rng: np.random.Generator,
                 strength: float = 0.06) -> Image.Image:
    """Лёгкая перспективная деформация (товар сфотографирован под углом)."""
    w, h = img.size
    m = strength
    dst = [(rng.uniform(0, m) * w, rng.uniform(0, m) * h),
           (w - rng.uniform(0, m) * w, rng.uniform(0, m) * h),
           (w - rng.uniform(0, m) * w, h - rng.uniform(0, m) * h),
           (rng.uniform(0, m) * w, h - rng.uniform(0, m) * h)]
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    coeffs = _perspective_coeffs(dst, src)
    return img.transform((w, h), Image.PERSPECTIVE, coeffs,
                         Image.BILINEAR, fillcolor=(255, 255, 255))


def _perspective_coeffs(src, dst):
    """8 коэффициентов проективного преобразования (PIL: src→dst отображение)."""
    a = []
    b = []
    for (sx, sy), (dx, dy) in zip(src, dst):
        a.append([dx, dy, 1, 0, 0, 0, -sx * dx, -sx * dy])
        a.append([0, 0, 0, dx, dy, 1, -sy * dx, -sy * dy])
        b.append(sx)
        b.append(sy)
    A = np.array(a, dtype=np.float64)
    B = np.array(b, dtype=np.float64)
    res = np.linalg.solve(A, B)
    return res.tolist()


def _jpeg_recompress(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """JPEG-перекомпрессия с низким качеством (артефакты как на маркетплейсе)."""
    q = int(rng.integers(30, 70))
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def augment_listing(base: Image.Image, seed: int,
                    heavy: bool = True) -> Image.Image:
    """Один «листинг» того же товара через цепочку реалистичных аугментаций.

    Порядок: кроп → поворот → перспектива → фон → стикеры → JPEG.
    Геометрия (кроп/поворот/перспектива) сохраняет планарную структуру товара,
    поэтому ORB+RANSAC находит гомографию; фон/стикеры/JPEG добавляют outlier'ы.
    """
    rng = _rng(seed)
    img = base.copy()
    w, h = img.size

    # 1. кроп (случайное окно товара)
    cw = int(w * rng.uniform(0.80, 1.0))
    ch = int(h * rng.uniform(0.80, 1.0))
    ox = int(rng.integers(0, w - cw + 1))
    oy = int(rng.integers(0, h - ch + 1))
    img = img.crop((ox, oy, ox + cw, oy + ch)).resize((w, h), Image.BILINEAR)

    # 2. поворот
    ang = float(rng.uniform(-18, 18))
    img = img.rotate(ang, resample=Image.BILINEAR, fillcolor=(255, 255, 255))

    # 3. лёгкая перспектива
    if heavy:
        img = _perspective(img, rng, strength=0.05)

    # 4. фон
    img = _add_background(img, rng)

    # 5. стикеры/бейджи
    if heavy:
        img = _add_stickers(img, rng)

    # 6. JPEG-перекомпрессия
    img = _jpeg_recompress(img, rng)
    return img


# ---------------------------------------------------------------- датасет

def make_image_dataset(n_products: int = 6, listings_per: int = 3,
                       size: int = 320, seed: int = 0):
    """Синтетический набор: товары × листинги.

    Возвращает (images, labels):
      images[i]  — PIL.Image листинга;
      labels[i]  — product_id (ground-truth товар).
    Детерминирован при фикс. seed.
    """
    rng = _rng(seed)
    images, labels = [], []
    for pid in range(n_products):
        base = render_product(pid, size=size)
        k = int(rng.integers(max(1, listings_per - 1), listings_per + 1))
        for j in range(k):
            s = int(rng.integers(0, 2**31 - 1))
            images.append(augment_listing(base, seed=s))
            labels.append(pid)
    return images, labels


def make_product_views(n_products: int = 6, views_per: int = 3,
                       size: int = 320, seed: int = 0):
    """Набор «товар → его ракурсы»: для робастной мульти-ракурсной агрегации.

    Возвращает views: dict {product_id: [PIL.Image, ...]} — у каждого товара
    несколько листингов-ракурсов одного и того же базового паттерна.
    Детерминирован при фикс. seed.
    """
    rng = _rng(seed)
    views: dict[int, list[Image.Image]] = {}
    for pid in range(n_products):
        base = render_product(pid, size=size)
        vs = []
        for _ in range(views_per):
            s = int(rng.integers(0, 2**31 - 1))
            vs.append(augment_listing(base, seed=s))
        views[pid] = vs
    return views


def make_template_leak_pair(product_a: int, product_b: int, views_per: int = 3,
                            size: int = 320, seed: int = 0):
    """Два РАЗНЫХ товара с одной общей «шаблонной» страницей продавца.

    Имитирует template-leak: один ракурс у обоих товаров — один и тот же
    шаблон продавца (даёт ОДНУ высоко-инлайнерную пару ракурсов), остальные
    ракурсы — собственные паттерны товаров. Наивный max-гейт обманывается,
    робастная агрегация (нужно >=2 сильных пар) — нет.

    Возвращает (views_a, views_b): списки изображений-ракурсов.
    """
    rng = _rng(seed)
    base_a = render_product(product_a, size=size)
    base_b = render_product(product_b, size=size)
    template = render_product(9000 + seed, size=size)   # общий шаблон продавца

    def _views(base, tag):
        vs = []
        for _ in range(views_per - 1):
            s = int(rng.integers(0, 2**31 - 1))
            vs.append(augment_listing(base, seed=s))
        # 1 общий шаблонный ракурс (детерминированный для обоих товаров)
        vs.append(augment_listing(template, seed=7777 + tag))
        return vs

    return _views(base_a, 0), _views(base_b, 0)         # tag=0 → один и тот же шаблон
