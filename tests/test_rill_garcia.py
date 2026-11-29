import cv2
import numpy as np

from argos_vision.rill_garcia import ParametrosRG, _distancia_a, _pix_de_etiqueta, adelgazar, medir_fotograma


def fondo(semilla=0):
    rng = np.random.default_rng(semilla)
    return rng.normal(150, 3, (540, 960)).astype(np.float32)


def a_bgr(g):
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    return cv2.cvtColor(g.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_adelgazar_deja_un_pixel_de_grosor():
    b = np.zeros((40, 80), np.uint8)
    b[15:22, 10:70] = 1
    s = adelgazar(b)
    assert s.sum() > 40
    assert (s.sum(0)[15:65] == 1).all()


def test_etiqueta_de_distancia_es_el_pixel_mas_cercano():
    m = np.zeros((30, 30), bool)
    m[5, 5] = m[20, 25] = m[10, 15] = True
    _, idx = _distancia_a(m)
    for (y, x), esperado in [((6, 6), (5, 5)), ((19, 24), (20, 25)), ((11, 14), (10, 15))]:
        assert _pix_de_etiqueta(m, idx[y, x]) == esperado


def test_rectas_paralelas_dan_el_ancho():
    """6 líneas oscuras rectas separadas 10 px: 5 saltos de 10 px, W = 10 mm * 50 / 10 = 50 mm."""
    g = fondo()
    ang = np.radians(30)
    n = np.array([np.cos(ang), np.sin(ang)])
    c = np.array([175.0, 345.0]) + 70 * np.array([-np.sin(ang), np.cos(ang)])
    yy, xx = np.mgrid[0:540, 0:960]
    s = (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
    for k in range(6):
        g -= 45 * np.exp(-0.5 * ((s - (k - 2.5) * 10) / 1.3) ** 2)
    r = medir_fotograma(a_bgr(g))
    assert r.valido, r.motivo
    assert abs(r.ancho_mm - 50.0) < 2.5


def test_arcos_concentricos_dan_el_ancho_en_curva():
    """En una curva los saltos siguen siendo perpendiculares: arcos de radios separados 9 px."""
    g = fondo(2)
    yy, xx = np.mgrid[0:540, 0:960]
    rr = np.hypot(xx - 260.0, yy - 420.0)
    for k in range(6):
        g -= 45 * np.exp(-0.5 * ((rr - (60 + 9 * k)) / 1.3) ** 2)
    r = medir_fotograma(a_bgr(g))
    assert r.valido, r.motivo
    assert abs(r.ancho_mm - 50.0) < 2.5


def test_rechaza_ruido_sin_cordon():
    rng = np.random.default_rng(1)
    im = rng.normal(140, 12, (540, 960, 3)).clip(0, 255).astype(np.uint8)
    assert not medir_fotograma(im).valido


def test_rechaza_con_lineas_de_mas():
    g = fondo(3)
    yy, xx = np.mgrid[0:540, 0:960]
    for k in range(10):
        g -= 45 * np.exp(-0.5 * ((xx - (130 + 10 * k)) / 1.3) ** 2)
    r = medir_fotograma(a_bgr(g), ParametrosRG())
    assert not r.valido
