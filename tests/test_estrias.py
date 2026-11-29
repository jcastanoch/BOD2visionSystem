import numpy as np
import pytest

from argos_vision.estrias import ParametrosEstrias, ancho_de_perfil, medir_fotograma


def perfil_sintetico(p=9.0, borde=1.3, n=4, prof=40.0, ruido=0.0, semilla=0):
    """Cara superior con n ranuras separadas p y bordes a borde*p de las ranuras extremas."""
    u = np.arange(-80, 81, dtype=float)
    y = np.full_like(u, 120.0)
    centro = (n - 1) * p / 2
    lineas = [-centro - borde * p] + [-centro + k * p for k in range(n)] + [centro + borde * p]
    for c in lineas:
        y -= prof * np.exp(-0.5 * ((u - c) / 1.5) ** 2)
    y[u > lineas[-1] + 1.5] += 40  # cara lateral clara, como en la vista oblicua
    y += np.random.default_rng(semilla).normal(0, ruido, u.size)
    return y, lineas


@pytest.mark.parametrize("borde", [1.0, 1.3, 1.8])
def test_ancho_de_perfil_recupera_el_ancho(borde):
    par = ParametrosEstrias()
    y, lin = perfil_sintetico(borde=borde, ruido=1.0)
    res = ancho_de_perfil(y, par)
    assert res is not None
    w, _, p = res
    esperado = 10.0 * (lin[-1] - lin[0]) / 9.0
    assert abs(w - esperado) < 1.5
    assert abs(p - 9.0) < 0.5


def test_rechaza_perfil_con_ranuras_de_mas():
    par = ParametrosEstrias()
    y, _ = perfil_sintetico(n=6)
    assert ancho_de_perfil(y, par) is None


def test_rechaza_fotograma_sin_cordon():
    rng = np.random.default_rng(1)
    im = (rng.normal(140, 12, (540, 960, 3))).clip(0, 255).astype(np.uint8)
    r = medir_fotograma(im)
    assert not r.valido


def test_ancho_proyectivo_es_exacto_con_perspectiva():
    from argos_vision.perspectiva import ancho_proyectivo
    H = lambda X: (9.0 * X + 3) / (0.004 * X + 1)  # mm -> px, homografía de la recta  # noqa: E731
    xs = H(np.array([-25, -15, -5, 5, 15, 25.0]))
    assert abs(ancho_proyectivo(xs) - 50.0) < 1e-6
    afin = 10 * (xs[-1] - xs[0]) / np.mean(np.diff(xs[1:-1]))
    assert abs(afin - 50.0) > 0.2  # la regla afín sí se equivoca


def test_ancho_proyectivo_rechaza_ranuras_irregulares():
    from argos_vision.perspectiva import ancho_proyectivo
    assert ancho_proyectivo([0, 12, 20, 33, 39, 52]) is None


def test_es_recta_detecta_una_esquina():
    from argos_vision.estrias import es_recta
    par = ParametrosEstrias(max_curva_grados=12.0)
    m = np.ones((200, 200), np.float32)
    ang = np.zeros((200, 200), np.float32)  # ranuras verticales: normal horizontal
    assert es_recta(m, ang, 100, 100, par)
    ang[:90, :] = np.pi / 2  # arriba el cordón gira 90 grados
    assert not es_recta(m, ang, 100, 100, par)
