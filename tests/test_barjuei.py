import numpy as np
import pytest

from argos_vision.barjuei import (ParametrosBarjuei, medir_fotograma_barjuei, ajustar_rectas_paralelas,
                                  RAZON_BARJUEI_MM_POR_PX)
from argos_vision.kazemian import MonitorExtrusion, PreparadorRazonFija, PreparadorCalibrado, calibrar_razon_fija, \
    dibujar_reporte
from argos_vision.modelo_camara import Camara
from argos_vision.rectificacion import PlanoCordon, Rectificador
from argos_vision.sintetico import camara_sobre_plano, PerfilCordon, EscenaCordon

from conftest import roi_sintetica

FIEL = ParametrosBarjuei(modo="fiel")                 # cordón claro sobre fondo oscuro, como la figura 3
ROB = ParametrosBarjuei(modo="robusto")
CLARO = dict(fondo=40.0, cordon=200.0)


def claro(ancho_px, **kw):
    return roi_sintetica(ancho_px, **{**CLARO, **kw})


# ----------------------------- ajuste de rectas paralelas -----------------------------

def _rectas(n_pts=200, angulo=10.0, c=100.0, w=40.0, ruido=0.3, semilla=0):
    rng = np.random.default_rng(semilla)
    th = np.radians(angulo)
    n = np.array([np.cos(th), -np.sin(th)])
    t = np.array([-n[1], n[0]])
    s = np.arange(n_pts, dtype=float)
    XL = (c - w / 2) * n + s[:, None] * t + rng.normal(0, ruido, (n_pts, 1)) * n
    XR = (c + w / 2) * n + s[:, None] * t + rng.normal(0, ruido, (n_pts, 1)) * n
    return XL, XR, n


def test_minimos_cuadrados_cumplen_kkt_y_rayleigh_ritz():
    XL, XR, n_v = _rectas()
    # con delta enorme la pérdida es cuadrática: es la proposición 4 (mínimos cuadrados)
    aj = ajustar_rectas_paralelas(XL, XR, delta=1e6, etapas=1)
    n, c, w = aj["n"], aj["c"], aj["w"]
    assert abs(np.linalg.norm(n) - 1) < 1e-12 and abs(w - 40.0) < 0.1 and abs(n @ n_v) > 0.9999
    # estacionariedad en c y w: los residuos de cada lado suman cero
    assert abs(aj["residuos_izq"].sum()) < 1e-8 and abs(aj["residuos_der"].sum()) < 1e-8
    # n es el mínimo global de n^T S n sobre la circunferencia (barrido fino del ángulo)
    gL, gR = XL.mean(0), XR.mean(0)
    S = (XL - gL).T @ (XL - gL) + (XR - gR).T @ (XR - gR)
    phis = np.linspace(0, np.pi, 20001)
    vals = [np.array([np.cos(f), np.sin(f)]) @ S @ np.array([np.cos(f), np.sin(f)]) for f in phis]
    assert n @ S @ n <= min(vals) + 1e-9
    # condición KKT: S n = lambda n
    assert np.linalg.norm(S @ n - (n @ S @ n) * n) < 1e-6 * np.linalg.norm(S)


def test_el_costo_nunca_aumenta_y_resiste_atipicos():
    XL, XR, n_v = _rectas(semilla=1)
    XL[::12] += 8.0 * n_v                       # 8 % de puntos atípicos en el borde izquierdo
    cuad = ajustar_rectas_paralelas(XL, XR, delta=1e6, etapas=1)
    rob = ajustar_rectas_paralelas(XL, XR)
    for h in rob["historial"]:                  # mayorización-minimización: costo no creciente
        assert np.all(np.diff(h) <= 1e-9 * h[0])
    assert abs(cuad["w"] - 40.0) > 0.5          # los mínimos cuadrados se desplazan
    assert abs(rob["w"] - 40.0) < 0.15


def test_ajuste_con_datos_insuficientes():
    with pytest.raises(ValueError):
        ajustar_rectas_paralelas(np.zeros((1, 2)), np.ones((5, 2)))


# ----------------------------- un fotograma -----------------------------

@pytest.mark.parametrize("ancho", [30.0, 60.3, 95.7])
def test_ancho_en_condiciones_limpias(ancho):
    g = claro(ancho)
    for p, tol in ((FIEL, 0.3), (ROB, 0.1)):   # el fiel usa solo los extremos de cada borde: más ruido
        m = medir_fotograma_barjuei(g, 1.0, p)
        assert m.valido, m.motivo
        assert abs(m.ancho_px - ancho) < tol


def test_precision_subpixel_sin_sesgo_hacia_el_pixel_entero():
    err = []
    for w in np.linspace(30, 31, 11):
        for c in (120.0, 120.37):
            err.append(medir_fotograma_barjuei(claro(w, centro=c, ruido=0.0), 1.0, ROB).ancho_px - w)
    assert np.max(np.abs(err)) < 0.06


@pytest.mark.parametrize("angulo", [-12.0, 6.0, 15.0])
def test_la_ecuacion_3_sobreestima_con_inclinacion(angulo):
    g = claro(50.0, inclinacion_grados=angulo)
    fiel = medir_fotograma_barjuei(g, 1.0, FIEL)
    rob = medir_fotograma_barjuei(g, 1.0, ROB)
    assert fiel.valido and rob.valido, (fiel.motivo, rob.motivo)
    assert abs(fiel.ancho_px - 50.0 / np.cos(np.radians(angulo))) < 0.3   # ec. (3): w / cos(theta)
    assert abs(rob.ancho_px - 50.0) < 0.15                               # distancia perpendicular
    assert abs(rob.inclinacion_grados - angulo) < 0.3


def test_una_salpicadura_en_el_extremo_engana_a_la_ecuacion_3():
    import cv2

    g = claro(60.0)
    cv2.circle(g, (60, 3), 4, 200, -1)          # mancha clara en el fondo, en la primera línea de búsqueda
    fiel = medir_fotograma_barjuei(g, 1.0, FIEL)
    rob = medir_fotograma_barjuei(g, 1.0, ROB)
    assert fiel.valido and fiel.ancho_px - 60.0 > 5.0     # A1 cae en la mancha y desplaza m1
    assert rob.valido and abs(rob.ancho_px - 60.0) < 0.15


def test_polaridad():
    g = roi_sintetica(60.0)                     # cordón oscuro sobre fondo claro (como Kazemian)
    assert medir_fotograma_barjuei(g, 1.0, FIEL).motivo == "bordes_cruzados"     # polaridad del artículo: no sirve
    m = medir_fotograma_barjuei(g, 1.0, ParametrosBarjuei(modo="fiel", polaridad="oscuro"))
    assert m.valido and abs(m.ancho_px - 60.0) < 0.15
    m = medir_fotograma_barjuei(g, 1.0, ROB)                                      # "auto" en modo robusto
    assert m.valido and abs(m.ancho_px - 60.0) < 0.1


def test_sombra_e_iluminacion_desigual():
    for kw in (dict(sombra=0.5), dict(gradiente=0.5)):
        m = medir_fotograma_barjuei(roi_sintetica(60.0, **kw), 1.0, ROB)
        assert m.valido and abs(m.ancho_px - 60.0) < 0.6, kw


@pytest.mark.parametrize("sombra", [0.7, 0.9])
def test_sombra_mas_oscura_que_el_cordon_no_da_medidas_falsas(sombra):
    # el canto real desaparece; el borde de la sombra es una rampa débil frente al
    # contraste del cordón y no pasa el umbral: se descarta en vez de medir la sombra
    for semilla in range(3):
        assert not medir_fotograma_barjuei(roi_sintetica(60.0, sombra=sombra, semilla=semilla), 1.0, ROB).valido


def test_fotogramas_sin_cordon_o_con_hueco():
    vacia = np.full((200, 240), 120, np.uint8)
    for p in (FIEL, ROB):
        assert not medir_fotograma_barjuei(vacia, 1.0, p).valido
        assert not medir_fotograma_barjuei(claro(60.0, hueco=(-10, 250)), 1.0, p).valido
    # hueco en mitad de la ROI: el artículo mide igual (solo usa los extremos); el robusto lo rechaza
    g = claro(60.0, hueco=(40, 160))
    assert medir_fotograma_barjuei(g, 1.0, FIEL).valido
    m = medir_fotograma_barjuei(g, 1.0, ROB)
    assert not m.valido and m.motivo == "no_cruza_la_roi"


def test_rango_fisico_inclinacion_y_entradas():
    p = ParametrosBarjuei(ancho_min_mm=20.0, ancho_max_mm=50.0)
    assert medir_fotograma_barjuei(claro(60.0), 0.5, p).valido          # 30 mm
    assert not medir_fotograma_barjuei(claro(60.0), 1.0, p).valido      # 60 mm
    m = medir_fotograma_barjuei(claro(40.0, inclinacion_grados=32.0, ancho=320), 1.0, ROB)
    assert not m.valido
    with pytest.raises(ValueError):
        medir_fotograma_barjuei(np.zeros((50, 50, 3), np.uint8), 1.0, ROB)
    with pytest.raises(ValueError):
        medir_fotograma_barjuei(claro(60.0), 0.0, ROB)
    for mal in (dict(modo="x"), dict(polaridad="x"), dict(nucleo=4), dict(paso_lineas=0),
                dict(ancho_min_mm=5, ancho_max_mm=4), dict(n_bandas=1)):
        with pytest.raises(ValueError):
            ParametrosBarjuei(**mal)
    assert medir_fotograma_barjuei(np.zeros((10, 10), np.uint8), 1.0, ROB).motivo == "roi_demasiado_pequena"


# ----------------------------- secuencias -----------------------------

class _Directo:
    mm_por_px = 0.5
    geometria = None

    def preparar(self, img):
        return img

    def roi_a_imagen(self, pts, forma=None):
        return np.asarray(pts, float)


def test_monitor_estados_y_rasgado():
    base = dict(ancho_objetivo_mm=30.0)
    for modo in ("fiel", "robusto"):
        mon = MonitorExtrusion(_Directo(), ParametrosBarjuei(modo=modo, **base))
        for k in range(4):
            rep = mon.procesar(claro(72.0, semilla=k))
        assert rep.estado == "SOBREEXTRUSION" and abs(rep.ancho_mm - 36.0) < 0.2
        for k in range(4):
            rep = mon.procesar(claro(60.0, semilla=k))
        assert rep.estado == "OK" and abs(rep.ancho_mm - 30.0) < 0.2
        vacio = np.full((200, 240), 40, np.uint8)
        for k in range(5):
            rep = mon.procesar(vacio)
        assert rep.estado == "RASGADO_O_SIN_DEPOSITO"
        rep = mon.procesar(claro(60.0))
        assert rep.estado == "OK"


def test_fiel_no_filtra_en_el_tiempo():
    mon = MonitorExtrusion(_Directo(), FIEL)
    mon.procesar(claro(60.0))
    rep = mon.procesar(claro(80.0))
    assert abs(rep.ancho_mm - 40.0) < 0.2       # cada fotograma se informa tal cual (10 Hz, sin promedio)


def test_razon_fija_preparador_y_dibujo():
    import cv2

    imgs = [claro(63.0, semilla=k) for k in range(3)]
    mmpx = calibrar_razon_fija(imgs, 38.1, tam_trabajo=None, parametros=ROB)
    assert abs(mmpx - 38.1 / 63.0) < 0.002
    g = claro(60.0, alto=480, ancho=640, centro=320.0)
    color = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    prep = PreparadorRazonFija(RAZON_BARJUEI_MM_POR_PX, roi=(200, 300, 240, 160), tam_trabajo=None)
    for p in (FIEL, ROB):
        rep = MonitorExtrusion(prep, p).procesar(color)
        assert rep.medida.valido and abs(rep.ancho_mm - 60.0 * RAZON_BARJUEI_MM_POR_PX) < 0.03
        vis = dibujar_reporte(color, rep, prep)
        assert vis.shape == color.shape and (vis != color).any()


CAM = Camara(660.0, 660.0, 0.0, 322.0, 238.0, -0.12, 0.05, 640, 480)


def test_vista_oblicua_rectificada():
    R, t = camara_sobre_plano(350.0, 40.0, acimut_grados=90.0, mira=(0.0, 40.0))
    perfil = PerfilCordon.crear(700.0, 38.1, np.random.default_rng(3), y0=-350.0, rugosidad_mm=0.4)
    escena = EscenaCordon(CAM, R, t, perfil, altura_mm=25.0, sombra=0.3, gradiente_luz=0.2)
    rect = Rectificador(CAM, PlanoCordon(R, t, 25.0), (-60.0, -20.0), (120.0, 110.0))
    prep = PreparadorCalibrado(rect)
    m = ROB.medir(prep.preparar(escena.fotograma(0.0)), prep.mm_por_px, prep.geometria)
    assert m.valido, m.motivo
    assert abs(m.ancho_mm - perfil.ancho_verdadero(-14.5, 84.5)) < 0.3


def test_estabilidad_con_una_sola_medida_por_reporte():
    # el modo fiel informa cada fotograma (n_promedio = 1): la regla de estabilidad usa las tres últimas medidas
    mon = MonitorExtrusion(_Directo(), FIEL)
    reps = [mon.procesar(claro(60.0, semilla=k)) for k in range(3)]
    assert not reps[1].estable and reps[2].estable
    rep = mon.procesar(claro(80.0))
    assert not rep.estable                      # 10 mm de dispersión entre las tres últimas


def test_una_medida_no_finita_nunca_entra_en_el_promedio():
    class Roto(ParametrosBarjuei):
        def medir(self, gris, mm_por_px, geometria=None):
            m = super().medir(gris, mm_por_px, geometria)
            m.ancho_mm = float("nan")
            return m

    mon = MonitorExtrusion(_Directo(), Roto())
    rep = mon.procesar(claro(60.0))
    assert not rep.medida.valido and rep.medida.motivo == "medida_no_finita" and rep.ancho_mm is None
