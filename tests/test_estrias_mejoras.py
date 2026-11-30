import numpy as np

from argos_vision.estrias import ParametrosEstrias, _dif_angular, _franja, _franja_curva, estaciones_candidatas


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
    par = ParametrosEstrias(recorte=False, max_dif_direccion=None, max_giro=None, franja_curva=False)
    im = np.full((540, 960, 3), 140, np.uint8)
    motivo, _, _, cands = estaciones_candidatas(im, par)
    assert motivo and not cands
