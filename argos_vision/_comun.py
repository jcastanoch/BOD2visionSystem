"""Utilidades compartidas por los algoritmos de medición del ancho.

Estimadores robustos (Huber), estadísticas de las clases de Otsu, corrección de la
iluminación, interpolación subpíxel de máximos y detección de la polaridad.
"""

from __future__ import annotations

import numpy as np


def huber_localizacion(x: np.ndarray, k: float = 1.5, iteraciones: int = 20):
    """M-estimador de localización de Huber con escala MAD. Devuelve ``(mu, escala)``.

    Minimiza ``sum rho_k((x_i - mu)/s)``: se comporta como la media para los datos
    cercanos a ``mu`` y como la mediana para los alejados.
    """
    x = np.asarray(x, dtype=float)
    mu = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - mu)))
    if s < 1e-9:
        s = float(np.std(x))
    if s < 1e-9:
        return mu, 0.0
    for _ in range(iteraciones):
        r = (x - mu) / s
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        nuevo = float(np.sum(w * x) / np.sum(w))
        if abs(nuevo - mu) < 1e-9 * (1 + abs(mu)):
            mu = nuevo
            break
        mu = nuevo
    return mu, s


def recta_robusta(y: np.ndarray, x: np.ndarray, k: float = 1.5, iteraciones: int = 15):
    """Ajuste robusto ``x = a + b y`` por mínimos cuadrados reponderados (pesos de Huber)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ym = y.mean()
    A = np.c_[np.ones_like(y), y - ym]
    w = np.ones_like(y)
    a = b = 0.0
    for _ in range(iteraciones):
        sw = np.sqrt(w)
        sol = np.linalg.lstsq(A * sw[:, None], x * sw, rcond=None)[0]
        a, b = float(sol[0]), float(sol[1])
        r = x - A @ sol
        s = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        if s < 1e-9:
            break
        w = np.where(np.abs(r) <= k * s, 1.0, k * s / np.maximum(np.abs(r), 1e-12))
    return a - b * ym, b


def estadisticas_otsu(img: np.ndarray, t: float):
    """Medias, desviaciones y medianas de las dos clases que separa el umbral ``t``."""
    hist = np.bincount(img.ravel(), minlength=256).astype(float)
    niveles = np.arange(256)
    abajo = niveles <= t
    out = []
    for sel in (abajo, ~abajo):
        n = hist[sel].sum()
        if n <= 0:
            return None
        mu = (hist[sel] * niveles[sel]).sum() / n
        var = (hist[sel] * (niveles[sel] - mu) ** 2).sum() / n
        acum = np.cumsum(hist[sel])
        med = niveles[sel][np.searchsorted(acum, n / 2.0)]
        out.append((n, mu, np.sqrt(var), float(med)))
    return out


def aplanar_iluminacion(img: np.ndarray, oscuro: bool, flotante: bool = False) -> np.ndarray:
    """Divide la imagen por una estimación del fondo para compensar la luz desigual.

    El fondo se estima a baja resolución con un cierre morfológico (si el cordón es
    oscuro) o una apertura (si es claro) cuyo elemento es tan ancho como la ROI:
    eso borra el cordón y deja el brillo de la cama, que luego se suaviza.
    Devuelve uint8, o float32 sin redondear si ``flotante`` (para medir bordes
    con precisión subpíxel).
    """
    import cv2

    h, w = img.shape
    f = max(1, int(round(min(h, w) / 120.0)))          # trabaja con ~120 px de lado menor
    peq = cv2.resize(img.astype(np.float32), (max(w // f, 8), max(h // f, 8)), interpolation=cv2.INTER_AREA)
    ph, pw = peq.shape
    kx = pw | 1
    ky = max(3, (ph // 8) | 1)
    elem = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    fondo = cv2.morphologyEx(peq, cv2.MORPH_CLOSE if oscuro else cv2.MORPH_OPEN, elem,
                             borderType=cv2.BORDER_REPLICATE)
    s = max(3, (min(ph, pw) // 4) | 1)
    fondo = cv2.GaussianBlur(fondo, (s, s), 0, borderType=cv2.BORDER_REPLICATE)
    fondo = cv2.resize(fondo, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    ref = float(np.median(fondo))
    plano = np.clip(img.astype(np.float32) * (ref / np.maximum(fondo, 1.0)), 0, 255)
    return plano if flotante else plano.astype(np.uint8)


def refinar_pico(E: np.ndarray, fila_idx: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Desplazamiento subpíxel del máximo ``j`` de cada fila.

    La derivada de un escalón desenfocado tiene forma de campana gaussiana, y la
    parábola que pasa por el logaritmo de tres muestras de una gaussiana tiene su
    vértice exactamente en el centro de la campana. Por eso se ajusta la parábola
    a ``log E`` (interpolación gaussiana), lo que evita el sesgo hacia el píxel
    entero de la parábola sobre ``E``; si alguna de las tres muestras no es
    positiva, se usa la parábola sobre ``E``.
    """
    W = E.shape[1]
    jm, jp = np.clip(j - 1, 0, W - 1), np.clip(j + 1, 0, W - 1)
    e0, em, ep = E[fila_idx, j], E[fila_idx, jm], E[fila_idx, jp]
    interior = (j > 0) & (j < W - 1)
    positivos = interior & (e0 > 0) & (em > 0) & (ep > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        l0, lm, lp = (np.log(np.where(positivos, v, 1.0)) for v in (e0, em, ep))
        den_g = lm - 2.0 * l0 + lp
        den_p = em - 2.0 * e0 + ep
        gauss = positivos & (den_g < -1e-12)
        parab = interior & ~gauss & (den_p < -1e-12)
        delta = np.where(gauss, 0.5 * (lm - lp) / np.where(gauss, den_g, -1.0),
                         np.where(parab, 0.5 * (em - ep) / np.where(parab, den_p, -1.0), 0.0))
    return np.clip(delta, -0.5, 0.5)


def polaridad_auto(img: np.ndarray) -> str:
    """El fondo es la clase de Otsu que domina las franjas laterales de la ROI."""
    import cv2

    t0, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    W = img.shape[1]
    b = max(2, W // 16)
    lados = np.concatenate([img[:, :b].ravel(), img[:, -b:].ravel()])
    return "claro" if np.mean(lados <= t0) > 0.5 else "oscuro"


def a_gris(imagen: np.ndarray) -> np.ndarray:
    """Imagen en escala de grises a partir de gris, gris con un canal, BGR o BGRA."""
    import cv2

    imagen = np.asarray(imagen)
    if imagen.ndim == 2:
        return imagen
    if imagen.ndim == 3 and imagen.shape[2] == 1:
        return imagen[:, :, 0]
    if imagen.ndim == 3 and imagen.shape[2] == 4:
        return cv2.cvtColor(imagen, cv2.COLOR_BGRA2GRAY)
    if imagen.ndim == 3 and imagen.shape[2] == 3:
        return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"forma de imagen no admitida: {imagen.shape}")
