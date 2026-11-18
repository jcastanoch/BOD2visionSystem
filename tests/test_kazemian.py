import numpy as np
import pytest

from argos_vision.modelo_camara import Camara
from argos_vision.kazemian import (ParametrosKazemian, medir_fotograma, MonitorExtrusion, PreparadorRazonFija,
                                   PreparadorCalibrado, calibrar_razon_fija, dibujar_reporte)
from argos_vision.rectificacion import PlanoCordon, Rectificador
from argos_vision.sintetico import camara_sobre_plano, PerfilCordon, EscenaCordon

from conftest import roi_sintetica

FIEL = ParametrosKazemian(modo="fiel")
ROB = ParametrosKazemian(modo="robusto")


# ----------------------------- un fotograma -----------------------------

@pytest.mark.parametrize("ancho", [30.0, 60.3, 95.7])
def test_ancho_en_condiciones_limpias(ancho):
    g = roi_sintetica(ancho)
    for p, tol in ((FIEL, 1.2), (ROB, 0.25)):   # el modo fiel cuenta píxeles enteros
        m = medir_fotograma(g, 1.0, p)
        assert m.valido, m.motivo
        assert abs(m.ancho_px - ancho) < tol


def test_escala_a_milimetros():
    m = medir_fotograma(roi_sintetica(60.0), 0.605, ROB)
    assert abs(m.ancho_mm - 60.0 * 0.605) < 0.2 and abs(m.ancho_mm - m.ancho_px * 0.605) < 1e-9


def test_la_sombra_sesga_el_umbral_pero_no_el_gradiente():
    g = roi_sintetica(60.0, sombra=0.5)
    fiel = medir_fotograma(g, 1.0, FIEL)
    rob = medir_fotograma(g, 1.0, ROB)
    assert fiel.valido and fiel.ancho_px - 60.0 > 2.0       # el umbral se come parte de la sombra
    assert rob.valido and abs(rob.ancho_px - 60.0) < 0.7
    assert rob.halo_px > 2.0                                 # y el diagnóstico lo delata


@pytest.mark.parametrize("sombra", [0.7, 0.9])
def test_sombra_mas_oscura_que_el_cordon_se_rechaza(sombra):
    # la cama sombreada queda más oscura que el cordón: el canto real desaparece y la
    # máscara se extiende hasta el final de la sombra; medir ahí daría ~11 px de más
    for semilla in range(3):
        m = medir_fotograma(roi_sintetica(60.0, sombra=sombra, semilla=semilla), 1.0, ROB)
        assert not m.valido and m.motivo == "borde_difuso"
    # sin la comprobación de nitidez, el error sería grande: la prueba tiene sentido
    m = medir_fotograma(roi_sintetica(60.0, sombra=sombra), 1.0, ParametrosKazemian(nitidez_min_rel=None))
    assert m.valido and m.ancho_px - 60.0 > 5.0


def test_bordes_nitidos_en_condiciones_dificiles_legitimas():
    for kw in (dict(desenfoque=4.0), dict(gradiente=0.5), dict(fondo=150.0, cordon=105.0), dict(ruido=8.0)):
        m = medir_fotograma(roi_sintetica(60.0, **kw), 1.0, ROB)
        assert m.valido and m.frac_nitido > 0.9 and abs(m.ancho_px - 60.0) < 0.3, kw


def test_iluminacion_desigual():
    m = medir_fotograma(roi_sintetica(60.0, gradiente=0.5), 1.0, ROB)
    assert m.valido and abs(m.ancho_px - 60.0) < 0.5


@pytest.mark.parametrize("angulo", [-12.0, 6.0, 15.0])
def test_cordon_inclinado(angulo):
    g = roi_sintetica(50.0, inclinacion_grados=angulo)
    rob = medir_fotograma(g, 1.0, ROB)
    assert rob.valido, rob.motivo
    assert abs(rob.ancho_px - 50.0) < 0.4
    assert abs(rob.inclinacion_grados - angulo) < 0.5
    # el ancho por filas, sin corregir, sobrestima en 1/cos
    assert abs(rob.ancho_filas_px - 50.0 / np.cos(np.radians(angulo))) < 1.0


def test_inclinacion_excesiva_se_rechaza():
    m = medir_fotograma(roi_sintetica(40.0, inclinacion_grados=32.0, ancho=320), 1.0, ROB)
    assert not m.valido


def test_sin_cordon_no_hay_medida():
    rng = np.random.default_rng(0)
    vacio = np.clip(210 + rng.normal(0, 4, (200, 240)), 0, 255).astype(np.uint8)
    assert not medir_fotograma(vacio, 1.0, ROB).valido
    assert medir_fotograma(vacio, 1.0, ROB).motivo in ("sin_contraste", "sin_contorno", "area_fuera_de_rango")
    con_gradiente = roi_sintetica(0.0, gradiente=0.4)
    assert not medir_fotograma(con_gradiente, 1.0, ROB).valido
    plano = np.full((200, 240), 128, np.uint8)
    assert not medir_fotograma(plano, 1.0, ROB).valido
    assert not medir_fotograma(plano, 1.0, FIEL).valido


def test_cordon_interrumpido_se_rechaza():
    m = medir_fotograma(roi_sintetica(60.0, hueco=(80, 200)), 1.0, ROB)
    assert not m.valido and m.motivo == "no_cruza_la_roi"


def test_cordon_que_toca_el_borde_se_rechaza():
    m = medir_fotograma(roi_sintetica(60.0, centro=25.0), 1.0, ROB)
    assert not m.valido and m.motivo == "toca_borde_lateral"


def test_cordon_claro_sobre_fondo_oscuro():
    g = roi_sintetica(60.0, fondo=60.0, cordon=200.0)
    for pol in ("claro", "auto"):
        m = medir_fotograma(g, 1.0, ParametrosKazemian(polaridad=pol))
        assert m.valido and abs(m.ancho_px - 60.0) < 0.4
    auto = medir_fotograma(roi_sintetica(60.0), 1.0, ParametrosKazemian(polaridad="auto"))
    assert auto.valido and abs(auto.ancho_px - 60.0) < 0.4


def test_salpicaduras_y_brillos():
    import cv2

    g = roi_sintetica(60.0)
    rng = np.random.default_rng(1)
    for _ in range(12):                                   # manchas oscuras en la cama
        cv2.circle(g, (int(rng.uniform(5, 70)), int(rng.uniform(5, 195))), int(rng.uniform(2, 5)), 75, -1)
    for _ in range(25):                                   # brillos dentro del cordón
        cv2.circle(g, (int(rng.uniform(98, 142)), int(rng.uniform(5, 195))), 1, 240, -1)
    cv2.circle(g, (152, 100), 6, 75, -1)                  # una mancha pegada al borde derecho
    m = medir_fotograma(g, 1.0, ROB)
    assert m.valido and abs(m.ancho_px - 60.0) < 0.6


def test_rango_fisico():
    g = roi_sintetica(60.0)
    assert not medir_fotograma(g, 1.0, ParametrosKazemian(ancho_max_mm=50.0)).valido
    assert not medir_fotograma(g, 1.0, ParametrosKazemian(ancho_min_mm=70.0)).valido


def test_entradas_invalidas():
    assert medir_fotograma(np.zeros((8, 8), np.uint8), 1.0, ROB).motivo == "roi_demasiado_pequena"
    with pytest.raises(ValueError):
        medir_fotograma(np.zeros((100, 100, 3), np.uint8), 1.0, ROB)
    with pytest.raises(ValueError):
        medir_fotograma(roi_sintetica(60.0), 0.0, ROB)
    with pytest.raises(ValueError):
        ParametrosKazemian(modo="otro")
    with pytest.raises(ValueError):
        ParametrosKazemian(nucleo_gauss=4)
    with pytest.raises(ValueError):
        ParametrosKazemian(n_promedio=0)


# ----------------------------- la secuencia -----------------------------

class _Directo:
    """Preparador trivial: la imagen ya es la ROI en gris."""
    mm_por_px = 0.5
    geometria = None

    def preparar(self, img):
        return img

    def roi_a_imagen(self, pts, forma=None):
        return np.asarray(pts, float)


def test_muestreo_del_articulo():
    mon = MonitorExtrusion(_Directo(), ParametrosKazemian())
    g = roi_sintetica(60.0)
    procesados = [i for i in range(200) if mon.procesar(g) is not None]
    assert procesados == list(range(120, 200, 10))          # descarta 120 y toma uno de cada diez


def test_promedio_estados_y_rasgado():
    base = dict(descartar_iniciales=0, paso_fotogramas=1, ancho_objetivo_mm=30.0)
    for modo in ("fiel", "robusto"):
        mon = MonitorExtrusion(_Directo(), ParametrosKazemian(modo=modo, **base))
        rep = mon.procesar(np.full((200, 240), 128, np.uint8))
        assert rep.estado == "INICIANDO" and rep.ancho_mm is None
        for k in range(12):                                 # 72 px = 36 mm: +20 %
            rep = mon.procesar(roi_sintetica(72.0, semilla=k))
        assert rep.estado == "SOBREEXTRUSION" and abs(rep.ancho_mm - 36.0) < 0.6 and rep.n_validos == 10
        assert rep.estable
        for k in range(12):                                 # 60 px = 30 mm
            rep = mon.procesar(roi_sintetica(60.0, semilla=k))
        assert rep.estado == "OK" and abs(rep.ancho_mm - 30.0) < 0.6
        for k in range(12):                                 # 50 px = 25 mm: -17 %
            rep = mon.procesar(roi_sintetica(50.0, semilla=k))
        assert rep.estado == "SUBEXTRUSION"
        vacio = roi_sintetica(0.0)
        for k in range(4):
            rep = mon.procesar(vacio)
        if modo == "robusto":
            assert rep.estado == "SUBEXTRUSION" and rep.invalidos_seguidos == 4 and not rep.estable
            rep = mon.procesar(vacio)
            assert rep.estado == "RASGADO_O_SIN_DEPOSITO"       # quinto fallo seguido
            rep = mon.procesar(roi_sintetica(60.0))
            assert rep.estado == "OK" and rep.n_validos == 1     # la historia anterior se olvida
        mon.reiniciar()
        assert mon.procesar(roi_sintetica(60.0)).n_validos == 1


def test_filtro_de_saltos():
    p = ParametrosKazemian(descartar_iniciales=0, paso_fotogramas=1)
    mon = MonitorExtrusion(_Directo(), p)
    for k in range(6):
        rep = mon.procesar(roi_sintetica(60.0, semilla=k))
    # un fotograma aislado con un ancho muy distinto no entra en el promedio
    rep = mon.procesar(roi_sintetica(95.0))
    assert rep.medida.motivo == "salto_sin_confirmar" and abs(rep.ancho_mm - 30.0) < 0.3
    rep = mon.procesar(roi_sintetica(60.0))
    assert abs(rep.ancho_mm - 30.0) < 0.3 and rep.n_validos == 7
    # un cambio real (dos fotogramas seguidos de acuerdo) sí entra, con un fotograma de retraso
    mon.procesar(roi_sintetica(95.0, semilla=1))
    rep = mon.procesar(roi_sintetica(95.0, semilla=2))
    assert abs(rep.ancho_mm - 47.5) < 0.3 and rep.n_validos == 2


def test_el_monitor_no_se_cae_con_fotogramas_malos():
    prep = PreparadorRazonFija(0.5, roi=(0, 0, 240, 200), tam_trabajo=None)
    mon = MonitorExtrusion(prep, ParametrosKazemian(descartar_iniciales=0, paso_fotogramas=1))
    assert mon.procesar(None).medida.motivo == "sin_imagen"
    assert mon.procesar(np.zeros((0, 0), np.uint8)).medida.motivo == "sin_imagen"
    rep = mon.procesar(np.zeros((50, 50), np.uint8))          # la ROI no cabe
    assert not rep.medida.valido and rep.medida.motivo.startswith("error")
    rep = mon.procesar(roi_sintetica(60.0))
    assert rep.medida.valido and rep.tiempo_proceso_ms > 0


def test_preparador_razon_fija_y_dibujo():
    import cv2

    g = roi_sintetica(60.0, alto=480, ancho=640, centro=320.0)
    color = cv2.cvtColor(cv2.resize(g, (1280, 960)), cv2.COLOR_GRAY2BGR)       # cámara de 1280 x 960
    prep = PreparadorRazonFija(0.6, roi=(200, 140, 240, 200))
    assert prep.preparar(color).shape == (200, 240)
    mon = MonitorExtrusion(prep, ParametrosKazemian(descartar_iniciales=0, paso_fotogramas=1))
    rep = mon.procesar(color)
    assert rep.medida.valido and abs(rep.ancho_mm - 36.0) < 0.3
    vis = dibujar_reporte(color, rep, prep)
    assert vis.shape == color.shape and (vis != color).any()
    # el borde izquierdo dibujado cae sobre el borde real en la imagen original (2x)
    pts = prep.roi_a_imagen(np.c_[rep.medida.bordes[1], rep.medida.bordes[0]], color.shape)
    assert abs(np.median(pts[:, 0]) - 2 * (320 - 30)) < 3
    # cordón horizontal
    prep_h = PreparadorRazonFija(0.6, roi=(140, 200, 200, 240), tam_trabajo=None, horizontal=True)
    m = medir_fotograma(prep_h.preparar(np.ascontiguousarray(roi_sintetica(60.0, alto=640, ancho=480, centro=320.0).T)), 0.6, ROB)
    assert m.valido and abs(m.ancho_px - 60.0) < 0.5


def test_calibrar_razon_fija():
    imgs = [roi_sintetica(63.0, semilla=k) for k in range(3)]
    mmpx = calibrar_razon_fija(imgs, 38.1, tam_trabajo=None)
    assert abs(mmpx - 38.1 / 63.0) < 0.003                  # el artículo: 63 px para 38.1 mm
    with pytest.raises(ValueError):
        calibrar_razon_fija([np.full((200, 240), 128, np.uint8)], 38.1, tam_trabajo=None)


# ----------------------------- cámara calibrada -----------------------------

CAM = Camara(660.0, 660.0, 0.0, 322.0, 238.0, -0.12, 0.05, 640, 480)


def _escena(R, t, ancho, **kw):
    perfil = PerfilCordon.crear(700.0, ancho, np.random.default_rng(3), y0=-350.0, rugosidad_mm=0.4)
    return EscenaCordon(CAM, R, t, perfil, altura_mm=25.0, **kw), perfil


def test_vista_oblicua_rectificada():
    R, t = camara_sobre_plano(350.0, 40.0, acimut_grados=90.0, mira=(0.0, 40.0))
    escena, perfil = _escena(R, t, 38.1, sombra=0.3, gradiente_luz=0.2)
    rect = Rectificador(CAM, PlanoCordon(R, t, 25.0), (-60.0, -20.0), (120.0, 110.0))
    prep = PreparadorCalibrado(rect)
    m = medir_fotograma(prep.preparar(escena.fotograma(0.0)), prep.mm_por_px, ROB, prep.geometria)
    assert m.valido, m.motivo
    assert abs(m.ancho_mm - perfil.ancho_verdadero(-14.5, 84.5)) < 0.3
    # ida y vuelta entre la vista rectificada, el plano y la imagen
    pts = np.array([[10.0, 20.0], [100.5, 150.25]])
    XY = rect.px_a_plano(pts)
    assert np.allclose(PlanoCordon(R, t, 25.0).imagen_a_plano(CAM, rect.px_a_imagen(pts)), XY, atol=1e-6)


def test_correccion_de_pared_lateral():
    R, t = camara_sobre_plano(350.0, 35.0, acimut_grados=0.0)
    escena, perfil = _escena(R, t, 38.1)
    rect = Rectificador(CAM, PlanoCordon(R, t, 25.0), (-60.0, -55.0), (120.0, 110.0))
    prep = PreparadorCalibrado(rect)
    g = prep.preparar(escena.fotograma(0.0))
    verdad = perfil.ancho_verdadero(-49.5, 49.5)
    sin = medir_fotograma(g, prep.mm_por_px, ROB, prep.geometria)
    con = medir_fotograma(g, prep.mm_por_px, ParametrosKazemian(altura_pared_mm=25.0), prep.geometria)
    assert sin.ancho_mm - verdad > 10.0                     # la pared visible se cuenta como cordón
    assert abs(con.ancho_mm - verdad) < 0.4


def test_rectificador_rechaza_ventanas_imposibles():
    R, t = camara_sobre_plano(350.0, 0.0)
    plano = PlanoCordon(R, t, 25.0)
    with pytest.raises(ValueError):
        Rectificador(CAM, plano, (2000.0, 0.0), (100.0, 100.0))          # fuera de la imagen
    with pytest.raises(ValueError):
        Rectificador(CAM, plano, (0.0, 0.0), (0.0, 100.0))
    rect = Rectificador(CAM, plano, (-50.0, -50.0), (100.0, 100.0))
    with pytest.raises(ValueError):
        rect.rectificar(np.zeros((100, 100), np.uint8))                  # resolución distinta de la calibrada
    assert abs(plano.altura_camara_mm - 325.0) < 1e-9
    assert np.allclose(PlanoCordon.desde_dict(plano.a_dict()).matriz_plano(), plano.matriz_plano())
