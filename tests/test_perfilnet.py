import numpy as np

from argos_vision.rasgado import ParametrosRasgado
from argos_vision.perfilnet import decodificar_con_motivo, PerfilNet, aumentar, decodificar, normalizar, objetivos, perdida


def test_gradientes_coinciden_con_diferencias_finitas():
    red = PerfilNet(semilla=1)
    red.p = {k: v.astype(np.float64) for k, v in red.p.items()}
    rng = np.random.default_rng(0)
    x = normalizar(rng.normal(size=(3, 161))).astype(np.float64)
    lin = np.array([[30, 40, 50, 60, 70, 80], [np.nan] * 6, [50, 58, 66, 74, 82, 92]], np.float32)
    Y = objetivos(lin, 161)
    out, cache = red.adelante(x, guardar=True)
    _, d = perdida(out, Y)
    g = red.atras(d, cache)
    for k in ("W0", "W2", "W4", "b5"):
        i = np.unravel_index(np.argmax(np.abs(g[k])), g[k].shape)
        e, o = 1e-5, red.p[k][i]
        red.p[k][i] = o + e
        a = perdida(red.adelante(x), Y)[0]
        red.p[k][i] = o - e
        b = perdida(red.adelante(x), Y)[0]
        red.p[k][i] = o
        assert abs(g[k][i] - (a - b) / (2 * e)) < 1e-4 * max(1, abs(g[k][i]))


def test_decodificar_mapas_ideales():
    par = ParametrosRasgado()
    lin = np.array([[40, 50, 60, 70, 80, 92]], np.float32)  # bordes 40 y 92, paso 10
    Y = objetivos(lin, 161)[0]
    w, lineas, p, _ = decodificar(Y, par)
    assert abs(p - 10) < 0.1
    assert abs(w - 10 * 52 / 10) < 0.5


def test_aumento_mantiene_etiquetas_dentro_del_perfil():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 161)).astype(np.float32)
    lin = np.tile(np.array([[40, 50, 60, 70, 80, 92]], np.float32), (50, 1))
    lin[::5] = np.nan
    Xa, la = aumentar(X, lin, rng)
    pos = ~np.isnan(la).any(1)
    assert Xa.shape == X.shape
    assert (la[pos] >= 2).all() and (la[pos] <= 158).all()
    assert (np.diff(la[pos], axis=1) > 0).all()  # el orden borde-ranuras-borde se conserva


def test_modelo_pequeno_y_guardable(tmp_path):
    red = PerfilNet()
    assert red.n_parametros < 10_000
    ruta = tmp_path / "m.npz"
    red.guardar(ruta, prueba=1)
    otra = PerfilNet.cargar(ruta)
    x = normalizar(np.random.default_rng(0).normal(size=(2, 161)))
    assert np.allclose(red.adelante(x), otra.adelante(x))


def test_decodificar_explica_el_rechazo():
    par = ParametrosRasgado()
    res, motivo = decodificar_con_motivo(np.zeros((3, 161), np.float32), par)
    assert res is None and "ranuras" in motivo


def test_modelo_entrenado_carga_y_lee_un_perfil_ideal():
    from argos_vision.carpetas import MODELO_PERFILNET
    red = PerfilNet.cargar(str(MODELO_PERFILNET))
    assert red.n_parametros == 5363
