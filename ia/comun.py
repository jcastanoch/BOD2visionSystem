"""Piezas compartidas del método con IA: recorte de trabajo y preprocesado.

Todo se trabaja en la imagen reducida a 960 px de ancho (como el método de
estrías), y la red ve solo un recorte fijo alrededor de la boquilla: así las
ranuras quedan a unos 8-15 px y la red es pequeña.
"""
import cv2
import numpy as np

ANCHO_TRABAJO = 960
# recorte (x0, y0, ancho, alto) en la imagen de 960 x 540; múltiplos de 16
RECORTE = (0, 200, 480, 272)


def a_trabajo(imagen):
    h, w = imagen.shape[:2]
    e = ANCHO_TRABAJO / w
    im = cv2.resize(imagen, (ANCHO_TRABAJO, round(h * e)), interpolation=cv2.INTER_AREA) if e != 1 else imagen
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im, g


def recortar(a):
    x0, y0, w, h = RECORTE
    return a[y0:y0 + h, x0:x0 + w]


def entrada_red(g_recorte):
    """Gris uint8 (alto x ancho) -> tensor float32 1x1xHxW normalizado."""
    x = g_recorte.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.25
    return x[None, None]
