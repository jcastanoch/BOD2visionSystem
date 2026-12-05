import numpy as np
import pytest

from argos_vision.rasgado import _dif_angular, _franja, _franja_curva, estaciones_candidatas
from argos_vision.rasgado import ParametrosRasgado, ancho_de_perfil, leer_perfil, medir_fotograma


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
    par = ParametrosRasgado()
    y, lin = perfil_sintetico(borde=borde, ruido=1.0)
    res = ancho_de_perfil(y, par)
    assert res is not None
    w, _, p = res
    esperado = 10.0 * (lin[-1] - lin[0]) / 9.0
    assert abs(w - esperado) < 1.5
    assert abs(p - 9.0) < 0.5


def test_rechaza_perfil_con_ranuras_de_mas():
    par = ParametrosRasgado()
    y, _ = perfil_sintetico(n=6)
    assert ancho_de_perfil(y, par) is None


def test_rechaza_fotograma_sin_cordon():
    rng = np.random.default_rng(1)
    im = (rng.normal(140, 12, (540, 960, 3))).clip(0, 255).astype(np.uint8)
    r = medir_fotograma(im)
    assert not r.valido


def test_diferencia_angular_sin_sentido():
    assert abs(_dif_angular(0.0, np.pi) - 0.0) < 1e-9
    assert abs(_dif_angular(np.radians(5), np.radians(175)) - 10.0) < 1e-6
    assert abs(_dif_angular(0.0, np.pi / 2) - 90.0) < 1e-6


def test_franja_curva_igual_a_recta_en_cordon_recto():
    rng = np.random.default_rng(0)
    g = rng.normal(100, 10, (200, 200)).astype(np.float32)
    ang = np.full((200, 200), 0.3, np.float32)
    nrm = np.array([np.cos(0.3), np.sin(0.3)])
    us, recta = _franja(g, (100, 100), nrm, 40, 10)
    us2, curva, giro = _franja_curva(g, (100, 100), ang, (0, 0), 40, 10)
    assert giro < 1e-6
    assert np.allclose(recta, curva, atol=1e-3)


def test_franja_curva_mide_el_giro_en_una_curva():
    yy, xx = np.mgrid[0:300, 0:300]
    ang = np.arctan2(yy - 150.0, xx - 150.0).astype(np.float32)  # normales radiales: anillo
    g = np.zeros((300, 300), np.float32)
    _, _, giro = _franja_curva(g, (230, 150), ang, (0, 0), 20, 12)
    assert giro > 10  # 24 px de arco en un radio de 80 px ≈ 17°


def test_original_sigue_disponible():
    par = ParametrosRasgado(recorte=False, max_dif_direccion=None, max_giro=None, franja_curva=False)
    im = np.full((540, 960, 3), 140, np.uint8)
    motivo, _, _, cands = estaciones_candidatas(im, par)
    assert motivo and not cands


def test_lectura_rechazada_dice_por_que():
    par = ParametrosRasgado()
    y, _ = perfil_sintetico(n=6)
    lec = leer_perfil(y, par)
    assert lec.ancho_mm is None and lec.motivo


def test_diagnostico_guarda_las_etapas():
    rng = np.random.default_rng(1)
    im = (rng.normal(140, 12, (540, 960, 3))).clip(0, 255).astype(np.uint8)
    diag = {}
    medir_fotograma(im, diag=diag)
    for clave in ("gris", "util", "recorte", "valles", "coherencia", "mapa", "angulo", "malla"):
        assert clave in diag
