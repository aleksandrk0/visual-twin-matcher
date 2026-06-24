"""Реальный CPU CV-бэкенд: ORB+RANSAC геометрия и torch-free image-эмбеддинг.

Это НАСТОЯЩАЯ геометрия на пикселях (не закодированные сигналы из synth.py):
  - ORB-фичи + BFMatcher(Hamming, crossCheck) → грубые соответствия;
  - cv2.findHomography с RANSAC → число инлайнеров (геометрически согласованных
    точек) для пары изображений;
  - инлайнеры по парам ракурсов → робастная агрегация (fusion.robust_geom_verified);
  - дешёвый image-эмбеддинг на CPU (HOG-градиенты + цветовая гистограмма + Hu-
    моменты, L2-норма) → косинус-предфильтр перед дорогой геометрией.

Зависит от numpy + opencv-python (optional deps [backends]). Без torch.
В проде эмбеддинг = DINOv2/3 ViT, геометрия = LightGlue/RoMa — здесь дешёвые
CPU-аналоги, чтобы пайплайн гонялся в CI без GPU и без скачиваний.
"""
from __future__ import annotations

import numpy as np

try:                                                   # optional [backends]
    import cv2
except ImportError as e:                               # pragma: no cover
    raise ImportError(
        "cv_backend требует opencv-python: pip install -e \".[backends]\""
    ) from e


# ----------------------------------------------------------------- утилиты

def to_gray(img) -> np.ndarray:
    """PIL.Image | np.ndarray → uint8 grayscale (для ORB/HOG)."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.shape[2] == 4:                              # RGBA → RGB
        arr = arr[:, :, :3]
    return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)


def to_rgb(img) -> np.ndarray:
    """PIL.Image | np.ndarray → uint8 RGB."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        return arr[:, :, :3].astype(np.uint8)
    return arr.astype(np.uint8)


# ----------------------------------------------------------- ORB + RANSAC

def _orb(n_features: int = 1200) -> "cv2.ORB":
    # детерминизм ORB обеспечивается фиксированным входом (без рандома в детекте)
    return cv2.ORB_create(nfeatures=n_features, fastThreshold=7, edgeThreshold=15)


def detect_features(img, n_features: int = 1200):
    """ORB keypoints + дескрипторы. Возвращает (keypoints, descriptors|None)."""
    gray = to_gray(img)
    orb = _orb(n_features)
    kps, desc = orb.detectAndCompute(gray, None)
    return kps, desc


def geom_inliers(img_a, img_b, n_features: int = 1200,
                 ratio: float = 0.75, ransac_thresh: float = 5.0) -> int:
    """Число RANSAC-инлайнеров гомографии между двумя изображениями.

    Высоко для листингов одного товара (планарная структура совпадает),
    низко для разных товаров. Это сигнал для fusion-логики.
    """
    ka, da = detect_features(img_a, n_features)
    kb, db = detect_features(img_b, n_features)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return 0

    # 1. KNN-матчинг + Lowe ratio test (Hamming для бинарного ORB)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(da, db, k=2)
    good = []
    for m_n in knn:
        if len(m_n) < 2:
            continue
        m, n = m_n
        if m.distance < ratio * n.distance:            # Lowe ratio
            good.append(m)
    if len(good) < 4:                                  # findHomography требует >=4
        return 0

    # 2. RANSAC-гомография → маска инлайнеров
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh,
                                 maxIters=2000, confidence=0.995)
    if H is None or mask is None:
        return 0
    return int(mask.sum())


def view_pair_inliers(views_a, views_b, n_features: int = 1200) -> list[int]:
    """Инлайнеры по всем парам ракурсов (списки изображений) → для робаст-агрегации.

    Каждый «товар» в проде имеет несколько ракурсов/фото; здесь это listings.
    Возвращает плоский список инлайнеров по парам — вход для
    fusion.robust_geom_verified (нужно >=2 структурно совпавших пар).
    """
    out = []
    for va in views_a:
        for vb in views_b:
            out.append(geom_inliers(va, vb, n_features))
    return out


# ---------------------------------------------------- torch-free эмбеддинг

def _hog_descriptor(gray: np.ndarray, cells: int = 8, bins: int = 9) -> np.ndarray:
    """Грубый HOG: гистограмма ориентаций градиента по сетке cells×cells."""
    g = cv2.resize(gray, (128, 128)).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0)     # 0..180 (знак не важен)
    h = 128 // cells
    feat = []
    for cy in range(cells):
        for cx in range(cells):
            m = mag[cy * h:(cy + 1) * h, cx * h:(cx + 1) * h].ravel()
            a = ang[cy * h:(cy + 1) * h, cx * h:(cx + 1) * h].ravel()
            hist, _ = np.histogram(a, bins=bins, range=(0, 180), weights=m)
            feat.append(hist)
    return np.concatenate(feat).astype(np.float32)


def _color_hist(rgb: np.ndarray, bins: int = 8) -> np.ndarray:
    """Цветовая гистограмма в HSV (устойчивее к яркости)."""
    hsv = cv2.cvtColor(cv2.resize(rgb, (128, 128)), cv2.COLOR_RGB2HSV)
    feats = []
    ranges = [(0, 180), (0, 256), (0, 256)]
    for ch in range(3):
        hist, _ = np.histogram(hsv[:, :, ch].ravel(), bins=bins, range=ranges[ch])
        feats.append(hist.astype(np.float32))
    return np.concatenate(feats)


def _hu_moments(gray: np.ndarray) -> np.ndarray:
    """Hu-моменты силуэта (инвариант к повороту/масштабу), log-сжатые."""
    g = cv2.resize(gray, (128, 128))
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hu = cv2.HuMoments(cv2.moments(th)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.nan_to_num(hu).astype(np.float32)


def embed(img) -> np.ndarray:
    """CPU image-эмбеддинг: HOG ⊕ цвет-гистограмма ⊕ Hu, L2-нормированный.

    Дешёвый аналог DINOv2-вектора для косинус-предфильтра. Блоки нормируются
    раздельно (чтобы один блок не доминировал), затем общий L2.
    """
    gray = to_gray(img)
    rgb = to_rgb(img)
    parts = [_hog_descriptor(gray), _color_hist(rgb), _hu_moments(gray)]
    normed = []
    for p in parts:
        nrm = np.linalg.norm(p)
        normed.append(p / nrm if nrm > 1e-8 else p)
    v = np.concatenate(normed)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 1e-8 else v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Косинусная близость двух эмбеддингов (оба уже L2-нормированы)."""
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def embed_cosine(img_a, img_b) -> float:
    """Косинус между эмбеддингами двух изображений (предфильтр)."""
    return cosine(embed(img_a), embed(img_b))
