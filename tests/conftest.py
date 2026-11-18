import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def roi_sintetica(ancho_px=60.0, alto=200, ancho=240, centro=120.0, inclinacion_grados=0.0, fondo=215.0,
                  cordon=70.0, desenfoque=1.2, ruido=2.0, sombra=0.0, ancho_sombra=20.0, gradiente=0.0,
                  hueco=None, semilla=0):
    """ROI en gris con un cordón de ancho conocido (medido en perpendicular al eje).

    En cada una de 4 subfilas por fila, la fracción de cada píxel cubierta por el
    cordón se calcula de forma exacta (intersección de intervalos), de modo que los
    bordes no quedan redondeados a una rejilla: el ancho de la imagen es el pedido.
    El píxel ``j`` ocupa ``[j - 0.5, j + 0.5]``.
    """
    import cv2

    sy = 4
    rng = np.random.default_rng(semilla)
    y = (np.arange(alto * sy) + 0.5) / sy - 0.5
    xc = np.arange(ancho, dtype=float)
    b = np.tan(np.radians(inclinacion_grados))
    c = centro + b * (y - alto / 2.0)
    medio = 0.5 * ancho_px / np.cos(np.radians(inclinacion_grados))
    izq, der = (c - medio)[:, None], (c + medio)[:, None]
    cobertura = np.clip(np.minimum(xc + 0.5, der) - np.maximum(xc - 0.5, izq), 0.0, 1.0)
    if hueco is not None:
        cobertura[(y >= hueco[0]) & (y <= hueco[1])] = 0.0
    cama = np.full(cobertura.shape, fondo, np.float64)
    if sombra > 0:
        # la sombra empieza en el borde derecho; en el píxel del borde se evalúa en el
        # centro de la parte de cama que queda fuera del cordón
        x_cama = np.where(xc[None, :] - 0.5 < der, 0.5 * (der + xc[None, :] + 0.5), xc[None, :])
        d = x_cama - der
        cama *= 1.0 - sombra * np.clip(1.0 - d / ancho_sombra, 0, 1) * (d > 0)
    img = cama * (1.0 - cobertura) + cordon * cobertura
    if gradiente:
        img *= 1.0 + gradiente * (xc[None, :] / ancho - 0.5) * 2.0
    img = img.reshape(alto, sy, ancho).mean(axis=1).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), desenfoque)
    img += rng.normal(0, ruido, img.shape).astype(np.float32)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


@pytest.fixture
def roi():
    return roi_sintetica
