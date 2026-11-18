"""Medición del ancho del cordón por visión: algoritmo de Kazemian et al. (2019).

Referencia: A. Kazemian, X. Yuan, O. Davtalab y B. Khoshnevis, «Computer vision
for real-time extrusion quality monitoring and control in robotic construction»,
Automation in Construction 101 (2019) 92-98, sección 3 y figura 2.

Los autores no publicaron código. Este módulo sigue el artículo paso a paso:

1. descartar los primeros 120 fotogramas y procesar uno de cada diez;
2. reducir a 640 x 480, pasar a gris y recortar la región de interés (ROI);
3. suavizar con un filtro gaussiano;
4. binarizar con el umbral de Otsu, invertido (el cordón oscuro queda en blanco);
5. extraer los contornos;
6. descartar contornos por tamaño (área) y por forma (*extent*: área del
   contorno entre área de su rectángulo envolvente);
7. medir el ancho del contorno en varias filas y promediar;
8. pasar de píxeles a longitud con una razón fija;
9. informar el promedio de los últimos 10 fotogramas válidos;
10. si 5 fotogramas procesados seguidos no tienen contorno válido, declarar
    «rasgado o sin depósito».

Hay dos modos (``ParametrosKazemian.modo``):

``"fiel"``
    Exactamente los pasos anteriores. Los valores que el artículo no publica
    (núcleo gaussiano, umbrales de área y de *extent*, número de filas) son
    parámetros con valores por defecto razonables.

``"robusto"`` (por defecto)
    Los mismos pasos con añadidos para que funcione fuera del laboratorio; cada
    uno se puede desactivar:

    * corrección de la iluminación desigual antes de Otsu;
    * comprobación de que la imagen es de verdad bimodal (Otsu siempre devuelve
      un umbral, haya cordón o no);
    * limpieza morfológica de la máscara (salpicaduras, poros, brillos);
    * validación adicional del contorno: debe atravesar la ROI de arriba abajo y
      no tocar sus bordes laterales; el *extent* se mide con el rectángulo
      girado de área mínima, para tolerar cordones inclinados;
    * bordes con precisión subpíxel, situados donde el gris cambia más deprisa al
      cruzar el cordón (insensible a sombras y a luz desigual), con el cruce del
      nivel medio entre cordón y fondo como respaldo;
    * prueba de nitidez: si en un lado casi ninguna fila tiene una derivada
      comparable al contraste, ese «borde» es una rampa (p. ej., una sombra más
      oscura que el cordón) y el fotograma se descarta (``borde_difuso``);
    * corrección del sesgo por inclinación (el ancho por filas de un cordón
      inclinado un ángulo ``theta`` sobrestima el ancho real en ``1/cos(theta)``);
    * estimador robusto del ancho por filas (M-estimador de Huber) en vez de la
      media, y media recortada en el tiempo;
    * filtro de saltos: una medida muy distinta de las recientes debe repetirse
      en el fotograma siguiente para entrar en el promedio;
    * con cámara calibrada, medida en milímetros sobre la imagen rectificada
      (:class:`argos_vision.rectificacion.Rectificador`) en vez de la razón fija,
      y corrección de la pared lateral visible en vistas oblicuas.

Dependencias: NumPy y OpenCV.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from ._comun import a_gris, aplanar_iluminacion, estadisticas_otsu, huber_localizacion, polaridad_auto, \
    recta_robusta, refinar_pico

__all__ = [
    "ParametrosKazemian",
    "MedidaFotograma",
    "medir_fotograma",
    "PreparadorRazonFija",
    "PreparadorCalibrado",
    "Reporte",
    "MonitorExtrusion",
    "dibujar_reporte",
    "calibrar_razon_fija",
    "ESTADOS",
]

ESTADOS = ("INICIANDO", "OK", "SOBREEXTRUSION", "SUBEXTRUSION", "RASGADO_O_SIN_DEPOSITO")


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------

@dataclass
class ParametrosKazemian:
    """Parámetros del algoritmo. Las longitudes en píxeles se refieren a la ROI.

    Muestreo y agregación temporal (valores del artículo):

    * ``descartar_iniciales`` = 120, ``paso_fotogramas`` = 10;
    * ``n_promedio`` = 10 fotogramas válidos por medida informada;
    * ``n_fallos_rasgado`` = 5 fotogramas procesados seguidos sin contorno válido;
    * ``tolerancia_rel`` = 0.10: banda de ±10 % alrededor del ancho objetivo;
    * ``tolerancia_estabilidad_mm`` = 2.54 (0.1 in): dispersión máxima de las tres
      últimas medidas para considerar la medida «estable» (el artículo solo
      actualiza la extrusión cuando lo es).
    """

    modo: str = "robusto"                 # "fiel" o "robusto"

    # --- muestreo ---
    descartar_iniciales: int = 120
    paso_fotogramas: int = 10

    # --- preprocesado ---
    nucleo_gauss: int = 5                 # tamaño impar del núcleo gaussiano (px); el artículo no lo publica
    sigma_gauss: float = 0.0              # 0: OpenCV lo deduce del núcleo
    polaridad: str = "oscuro"             # cordón "oscuro" sobre fondo claro (artículo), "claro" o "auto"

    # --- robustez de la segmentación ---
    corregir_iluminacion: bool | None = None   # None: sí en modo robusto
    contraste_min: float = 20.0           # diferencia mínima de gris entre cordón y fondo (0-255)
    separabilidad_min: float = 3.5        # índice d' mínimo entre las dos clases de Otsu
    apertura_px: int | None = None        # None: 3 en modo robusto, 0 en modo fiel
    cierre_px: int | None = None          # None: 5 en modo robusto, 0 en modo fiel

    # --- discriminación de contornos (el artículo no publica los umbrales) ---
    area_min_frac: float = 0.03           # área mínima, como fracción del área de la ROI
    area_max_frac: float = 0.85           # área máxima
    extent_min: float = 0.75              # área / área del rectángulo envolvente
    frac_alto_min: float = 0.85           # (robusto) el contorno debe cubrir esta fracción del alto de la ROI
    margen_lateral_px: int = 1            # (robusto) el contorno no puede llegar a este margen de los lados
    x_esperado_frac: float | None = None  # (robusto) posición transversal esperada del cordón (0-1)

    # --- medida del ancho ---
    n_filas: int = 10                     # (fiel) número de filas donde se mide
    margen_filas_frac: float = 0.05       # se ignora esta fracción del contorno arriba y abajo
    bordes: str | None = None             # "pixel" (fiel), "umbral" o "gradiente" (robusto); None: según el modo
    radio_busqueda_frac: float = 0.25     # (gradiente) búsqueda hacia dentro, como fracción del ancho
    nitidez_min_rel: float | None = 0.08  # (gradiente) un borde nítido tiene derivada >= esto * contraste; None: sin comprobar
    frac_nitido_min: float = 0.5          # (gradiente) fracción mínima de filas con borde nítido, en cada lado
    corregir_inclinacion: bool | None = None   # None: sí en modo robusto
    inclinacion_max_grados: float = 25.0  # (robusto) inclinación máxima admitida
    ancho_min_mm: float | None = None     # rango físico admisible del ancho (opcional)
    ancho_max_mm: float | None = None
    rugosidad_max_rel: float | None = None  # (opcional) desviación/ancho máxima por fotograma

    # --- vista oblicua (solo con cámara calibrada) ---
    altura_pared_mm: float = 0.0          # altura de la pared lateral visible; 0 desactiva la corrección

    # --- agregación temporal y diagnóstico ---
    n_promedio: int = 10
    n_fallos_rasgado: int = 5
    ancho_objetivo_mm: float | None = None
    tolerancia_rel: float = 0.10
    tolerancia_estabilidad_mm: float = 2.54
    salto_max_rel: float | None = 0.25    # (robusto) salto relativo que exige confirmación; None lo desactiva

    def __post_init__(self):
        if self.modo not in ("fiel", "robusto"):
            raise ValueError("modo debe ser 'fiel' o 'robusto'")
        if self.polaridad not in ("oscuro", "claro", "auto"):
            raise ValueError("polaridad debe ser 'oscuro', 'claro' o 'auto'")
        if self.nucleo_gauss % 2 == 0 and self.nucleo_gauss > 0:
            raise ValueError("nucleo_gauss debe ser impar")
        if self.bordes not in (None, "pixel", "umbral", "gradiente"):
            raise ValueError("bordes debe ser 'pixel', 'umbral' o 'gradiente'")
        if self.nucleo_gauss < 0:
            raise ValueError("nucleo_gauss no puede ser negativo")
        for nombre in ("n_promedio", "n_fallos_rasgado", "paso_fotogramas", "n_filas"):
            if int(getattr(self, nombre)) < 1:
                raise ValueError(f"{nombre} debe ser al menos 1")
        if self.descartar_iniciales < 0:
            raise ValueError("descartar_iniciales no puede ser negativo")
        if not (0.0 < self.area_min_frac < self.area_max_frac <= 1.0):
            raise ValueError("se requiere 0 < area_min_frac < area_max_frac <= 1")
        if not (0.0 < self.extent_min <= 1.0) or not (0.0 < self.frac_alto_min <= 1.0):
            raise ValueError("extent_min y frac_alto_min deben estar en (0, 1]")
        if not (0.0 <= self.margen_filas_frac < 0.5):
            raise ValueError("margen_filas_frac debe estar en [0, 0.5)")
        if self.ancho_objetivo_mm is not None and self.ancho_objetivo_mm <= 0:
            raise ValueError("ancho_objetivo_mm debe ser positivo")
        if (self.ancho_min_mm is not None and self.ancho_max_mm is not None
                and self.ancho_min_mm >= self.ancho_max_mm):
            raise ValueError("ancho_min_mm debe ser menor que ancho_max_mm")
        if not (0.0 < self.tolerancia_rel < 1.0):
            raise ValueError("tolerancia_rel debe estar en (0, 1)")
        if self.nitidez_min_rel is not None and self.nitidez_min_rel < 0:
            raise ValueError("nitidez_min_rel no puede ser negativo")
        if not (0.0 <= self.frac_nitido_min <= 1.0):
            raise ValueError("frac_nitido_min debe estar en [0, 1]")

    def medir(self, gris: np.ndarray, mm_por_px: float, geometria=None) -> "MedidaFotograma":
        """Mide un fotograma con estos parámetros (lo usa :class:`MonitorExtrusion`)."""
        return medir_fotograma(gris, mm_por_px, self, geometria)

    # valores efectivos de las opciones que dependen del modo
    def _op(self, nombre):
        v = getattr(self, nombre)
        if v is not None:
            return v
        robusto = self.modo == "robusto"
        return {"corregir_iluminacion": robusto, "apertura_px": 3 if robusto else 0,
                "cierre_px": 5 if robusto else 0, "bordes": "gradiente" if robusto else "pixel",
                "corregir_inclinacion": robusto}[nombre]


# ---------------------------------------------------------------------------
# Resultado de un fotograma
# ---------------------------------------------------------------------------

@dataclass
class MedidaFotograma:
    """Medida de un fotograma.

    * ``valido``: si se encontró un contorno de cordón aceptable.
    * ``motivo``: por qué se descartó (cadena vacía si es válido).
    * ``ancho_mm`` / ``ancho_px``: ancho del cordón en el fotograma.
    * ``ancho_filas_px``: media simple del ancho por filas, el estadístico del
      artículo, sin correcciones (para comparar).
    * ``desviacion_mm``: desviación típica del ancho entre filas (rugosidad).
    * ``inclinacion_grados``: ángulo del eje del cordón respecto a la vertical de la ROI.
    * ``umbral``: umbral de Otsu; ``contraste`` y ``separabilidad`` describen la
      bimodalidad de la imagen.
    * ``halo_px``: cuánto más adentro queda el borde por gradiente que el borde por
      umbral (mediana por lado, el mayor de los dos, en px); un valor de varios
      píxeles delata una sombra junto al cordón.
    * ``contorno``: contorno elegido, en píxeles de la ROI (N, 2).
    * ``bordes``: ``(y, x_izq, x_der)`` por fila usada, en píxeles de la ROI.
    * ``mascara``: imagen binaria tras la limpieza (cordón en 255).
    """

    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    ancho_px: float = float("nan")
    ancho_filas_px: float = float("nan")
    desviacion_mm: float = float("nan")
    inclinacion_grados: float = 0.0
    n_filas: int = 0
    umbral: float = float("nan")
    contraste: float = float("nan")
    separabilidad: float = float("nan")
    area_frac: float = float("nan")
    extent: float = float("nan")
    mm_por_px: float = float("nan")
    halo_px: float = 0.0
    frac_nitido: float = float("nan")        # fracción de filas con borde nítido, en el peor lado (gradiente)
    contorno: np.ndarray | None = None
    bordes: tuple | None = None
    mascara: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _cruces_subpixel(perfil: np.ndarray, x_borde: np.ndarray, nivel: float, lado: int, radio: int = 4):
    """Posición subpíxel donde cada fila cruza ``nivel`` cerca del borde entero ``x_borde``.

    ``perfil`` (F, W) son los niveles de gris de las filas, con el cordón por
    debajo de ``nivel``. ``lado`` = -1 para el borde izquierdo (fondo a la
    izquierda) y +1 para el derecho. Convención: el píxel ``j`` ocupa
    ``[j - 0.5, j + 0.5]``. Si en la ventana no hay cruce se devuelve el borde del
    píxel (``x_borde -/+ 0.5``).
    """
    F, W = perfil.shape
    desp = np.arange(-radio, radio + 1)
    cols = np.clip(x_borde[:, None] + desp[None, :], 0, W - 1)
    v = np.take_along_axis(perfil, cols, axis=1).astype(float)
    fondo = v > nivel
    if lado < 0:   # fondo en i, cordón en i+1
        cruce = fondo[:, :-1] & ~fondo[:, 1:]
        centro = radio - 1
    else:          # cordón en i, fondo en i+1
        cruce = ~fondo[:, :-1] & fondo[:, 1:]
        centro = radio
    costo = np.abs(np.arange(2 * radio)[None, :] - centro).astype(float)
    costo = np.where(cruce, costo, np.inf)
    i = np.argmin(costo, axis=1)
    hay = np.isfinite(costo[np.arange(F), i])
    v0 = v[np.arange(F), i]
    v1 = v[np.arange(F), i + 1]
    den = np.where(np.abs(v1 - v0) < 1e-9, 1e-9, v1 - v0)
    frac = np.clip((nivel - v0) / den, 0.0, 1.0)
    x = cols[np.arange(F), i] + frac
    respaldo = x_borde + (-0.5 if lado < 0 else 0.5)
    return np.where(hay, x, respaldo)


def _bordes_gradiente(img: np.ndarray, filas: np.ndarray, x_ini: np.ndarray, x_fin: np.ndarray,
                      oscuro: bool, r_dentro: int, r_fuera: int = 4, pico_min: float = 2.0):
    """Bordes del cordón en el punto de máxima variación de gris, con precisión subpíxel.

    El umbral de Otsu coloca el borde donde el gris cruza un nivel fijo. Una sombra
    junto al cordón, o una luz desigual, desplazan ese cruce aunque el cordón no se
    mueva. El borde físico, en cambio, es el lugar donde el gris cambia más deprisa
    al cruzar el cordón: una sombra es una rampa suave, y el canto del cordón, un
    escalón. Por eso, cerca de cada borde de la máscara, se busca el máximo de la
    derivada transversal del gris (con el signo que corresponde a pasar del fondo
    al cordón) y se afina con la interpolación gaussiana de
    :func:`argos_vision._comun.refinar_pico` (una parábola por el logaritmo del
    máximo y sus dos vecinos).

    La imagen se suaviza más a lo largo del cordón que a través: el canto es
    coherente a lo largo y la textura del concreto no, así que se atenúa la textura
    sin emborronar el canto.

    Devuelve ``(xl, xr, ok_l, ok_r, fl, fr)``; donde no hay un máximo claro, ``ok``
    es falso; ``fl`` y ``fr`` son las fuerzas (derivadas) de los máximos.
    """
    import cv2

    # en coma flotante: suavizar en uint8 redondea a enteros y sesga la posición subpíxel
    g = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), sigmaX=1.0, sigmaY=3.0, borderType=cv2.BORDER_REPLICATE)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) / 8.0
    if not oscuro:
        dx = -dx
    dxf = dx[filas]
    F, W = dxf.shape
    fila_idx = np.arange(F)

    def buscar(x_borde, lado):
        # lado -1: borde izquierdo (el gris baja al entrar: e = -dx); +1: derecho (e = +dx)
        desp = np.arange(-r_fuera, r_dentro + 1) if lado < 0 else np.arange(-r_dentro, r_fuera + 1)
        cols = x_borde[:, None] + desp[None, :]
        validas = (cols >= 1) & (cols <= W - 2)
        colsc = np.clip(cols, 1, W - 2)
        e = np.take_along_axis(dxf, colsc, axis=1) * (-1.0 if lado < 0 else 1.0)
        e = np.where(validas, e, -np.inf)
        i = np.argmax(e, axis=1)
        j = colsc[fila_idx, i]
        e0 = e[fila_idx, i]
        ok = np.isfinite(e0) & (e0 >= pico_min)
        return j + refinar_pico(dxf * (-1.0 if lado < 0 else 1.0), fila_idx, j), ok, np.where(np.isfinite(e0), e0, 0.0)

    xl, ok_l, fl = buscar(x_ini, -1)
    xr, ok_r, fr = buscar(x_fin, +1)
    return xl, xr, ok_l, ok_r, fl, fr


# ---------------------------------------------------------------------------
# Un fotograma
# ---------------------------------------------------------------------------

def medir_fotograma(gris: np.ndarray, mm_por_px: float, p: ParametrosKazemian | None = None,
                    geometria: tuple[float, float] | None = None) -> MedidaFotograma:
    """Mide el ancho del cordón en una ROI en escala de grises (pasos 3 a 8).

    Parámetros
    ----------
    gris
        ROI en gris (uint8), con el cordón aproximadamente vertical.
    mm_por_px
        Tamaño del píxel de la ROI en milímetros.
    p
        Parámetros del algoritmo.
    geometria
        Opcional, ``(x_camara_px, altura_camara_px)``: posición transversal del
        pie de la cámara en la ROI y altura de la cámara sobre el plano medido,
        ambas en píxeles de la ROI. Solo se usa para la corrección de pared
        (``p.altura_pared_mm > 0``).
    """
    import cv2

    p = p or ParametrosKazemian()
    robusto = p.modo == "robusto"
    if gris.ndim != 2:
        raise ValueError("medir_fotograma espera una imagen en escala de grises")
    if gris.dtype != np.uint8:
        gris = np.clip(gris, 0, 255).astype(np.uint8)
    if not (np.isfinite(mm_por_px) and mm_por_px > 0):
        raise ValueError("mm_por_px debe ser un número positivo")
    H, W = gris.shape
    out = MedidaFotograma(valido=False, mm_por_px=mm_por_px)
    if H < 16 or W < 16:
        out.motivo = "roi_demasiado_pequena"
        return out

    # paso 3: suavizado gaussiano
    img = cv2.GaussianBlur(gris, (p.nucleo_gauss, p.nucleo_gauss), p.sigma_gauss) if p.nucleo_gauss > 1 else gris

    # polaridad
    polaridad = p.polaridad
    if polaridad == "auto":
        polaridad = polaridad_auto(img)
    oscuro = polaridad == "oscuro"

    # imagen en coma flotante para los bordes por gradiente: sin el redondeo a enteros
    # del suavizado y de la corrección de iluminación, que sesga la posición subpíxel
    if p._op("corregir_iluminacion"):
        img_f = aplanar_iluminacion(gris, oscuro, flotante=True)
        img = aplanar_iluminacion(img, oscuro)
    else:
        img_f = gris.astype(np.float32)

    # paso 4: Otsu (invertido si el cordón es oscuro)
    tipo = cv2.THRESH_BINARY_INV if oscuro else cv2.THRESH_BINARY
    t, binaria = cv2.threshold(img, 0, 255, tipo + cv2.THRESH_OTSU)
    out.umbral = float(t)
    est = estadisticas_otsu(img, t)
    if est is None:
        out.motivo = "sin_contraste"
        return out
    (n0, mu0, s0, med0), (n1, mu1, s1, med1) = est
    out.contraste = float(mu1 - mu0)
    out.separabilidad = float((mu1 - mu0) / max(np.sqrt(0.5 * (s0 * s0 + s1 * s1)), 1e-6))
    if robusto and (out.contraste < p.contraste_min or out.separabilidad < p.separabilidad_min):
        out.motivo = "sin_contraste"
        return out

    # limpieza morfológica
    ka, kc = p._op("apertura_px"), p._op("cierre_px")
    if ka and ka > 1:
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ka, ka)))
    if kc and kc > 1:
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    out.mascara = binaria

    # paso 5: contornos
    contornos = cv2.findContours(binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
    if len(contornos) == 0:
        out.motivo = "sin_contorno"
        return out

    # paso 6: discriminación por tamaño y forma
    area_roi = float(H * W)
    candidatos = []          # (prioridad, contorno, datos)
    mejor_rechazo = (0.0, "sin_contorno")
    for c in contornos:
        area = float(cv2.contourArea(c))
        if area < 0.2 * p.area_min_frac * area_roi:
            continue  # motas: ni siquiera cuentan como candidato rechazado
        x, y, w, h = cv2.boundingRect(c)
        extent = area / float(w * h)
        motivo = ""
        if area < p.area_min_frac * area_roi or area > p.area_max_frac * area_roi:
            motivo = "area_fuera_de_rango"
        elif robusto:
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            extent = area / max(rw * rh, 1.0)     # rectángulo girado: tolera la inclinación
            if h < p.frac_alto_min * H:
                motivo = "no_cruza_la_roi"
            elif x <= p.margen_lateral_px - 1 or x + w >= W - p.margen_lateral_px + 1:
                motivo = "toca_borde_lateral"
            elif extent < p.extent_min:
                motivo = "forma_no_rectangular"
        elif extent < p.extent_min:
            motivo = "forma_no_rectangular"
        if motivo:
            if area > mejor_rechazo[0]:
                mejor_rechazo = (area, motivo)
            continue
        if robusto and p.x_esperado_frac is not None:
            prioridad = -abs((x + w / 2.0) / W - p.x_esperado_frac)
        else:
            prioridad = area
        candidatos.append((prioridad, c, (area, extent, x, y, w, h)))
    if not candidatos:
        out.motivo = mejor_rechazo[1]
        return out
    _, c, (area, extent, bx, by, bw, bh) = max(candidatos, key=lambda z: z[0])
    out.area_frac = area / area_roi
    out.extent = float(extent)
    out.contorno = c.reshape(-1, 2)

    # paso 7: ancho por filas
    comp = np.zeros((H, W), np.uint8)
    cv2.drawContours(comp, [c], -1, 255, thickness=cv2.FILLED)
    m = int(round(p.margen_filas_frac * bh))
    y0, y1 = by + m, by + bh - m
    if y1 - y0 < 3:
        out.motivo = "no_cruza_la_roi"
        return out
    if robusto:
        filas = np.arange(y0, y1)
    else:
        filas = np.unique(np.linspace(y0, y1 - 1, max(p.n_filas, 1)).round().astype(int))
    sub = comp[filas] > 0
    tiene = sub.any(axis=1)
    filas, sub = filas[tiene], sub[tiene]
    if len(filas) < 3:
        out.motivo = "no_cruza_la_roi"
        return out
    x_ini = np.argmax(sub, axis=1)
    x_fin = W - 1 - np.argmax(sub[:, ::-1], axis=1)
    out.ancho_filas_px = float(np.mean(x_fin - x_ini + 1))        # estadístico del artículo

    modo_bordes = p._op("bordes")
    if modo_bordes == "pixel":
        xl, xr = x_ini - 0.5, x_fin + 0.5
    else:
        # cruce del nivel medio entre cordón y fondo: borde de un escalón desenfocado
        nivel = 0.5 * (med0 + med1)
        perfil = img[filas].astype(np.float32)
        if not oscuro:
            perfil, nivel = 255.0 - perfil, 255.0 - nivel
        xl = _cruces_subpixel(perfil, x_ini, nivel, lado=-1)
        xr = _cruces_subpixel(perfil, x_fin, nivel, lado=+1)
        if modo_bordes == "gradiente":
            r_dentro = max(5, int(round(p.radio_busqueda_frac * float(np.median(x_fin - x_ini + 1)))))
            pico_min = max(2.0, 0.04 * abs(out.contraste))
            gl, gr, ok_l, ok_r, fl, fr = _bordes_gradiente(img_f, filas, x_ini, x_fin, oscuro, r_dentro, pico_min=pico_min)
            if p.nitidez_min_rel is not None:
                # el canto del cordón es un escalón de todo el contraste; si en un lado la derivada
                # es mucho menor en casi todas las filas, ese «borde» es una rampa (una sombra más
                # oscura que el cordón, un reflejo) y su posición no es fiable
                nitido = p.nitidez_min_rel * abs(out.contraste)
                out.frac_nitido = float(min(np.mean(fl >= nitido), np.mean(fr >= nitido)))
                if out.frac_nitido < p.frac_nitido_min:
                    out.motivo = "borde_difuso"
                    return out
            # desplazamiento entre el borde por umbral y el borde por gradiente: delata sombras o halos
            hl = float(np.median((gl - xl)[ok_l])) if ok_l.any() else 0.0
            hr = float(np.median((xr - gr)[ok_r])) if ok_r.any() else 0.0
            out.halo_px = max(hl, hr)
            xl = np.where(ok_l, gl, xl)
            xr = np.where(ok_r, gr, xr)

    # corrección de pared lateral en vista oblicua (solo con cámara calibrada)
    if p.altura_pared_mm > 0 and geometria is not None:
        xc, hc = geometria
        k = (p.altura_pared_mm / mm_por_px) / max(hc, 1e-6)
        xl = np.where(xc < xl, xl + (xl - xc) * k, xl)   # la cámara ve la pared izquierda
        xr = np.where(xc > xr, xr - (xc - xr) * k, xr)   # la cámara ve la pared derecha

    d = xr - xl
    if robusto:
        ancho_px, _ = huber_localizacion(d, k=3.0)   # casi la media, pero sin las filas atípicas
        dentro = np.abs(d - ancho_px) <= 3.0 * max(1.4826 * np.median(np.abs(d - np.median(d))), 0.5)
        desv_px = float(np.std(d[dentro])) if dentro.sum() > 2 else float(np.std(d))
    else:
        ancho_px, desv_px = float(np.mean(d)), float(np.std(d))

    if p._op("corregir_inclinacion"):
        _, b = recta_robusta(filas.astype(float), 0.5 * (xl + xr))
        out.inclinacion_grados = float(np.degrees(np.arctan(b)))
        if robusto and abs(out.inclinacion_grados) > p.inclinacion_max_grados:
            out.motivo = "inclinacion_excesiva"
            return out
        cos = 1.0 / np.sqrt(1.0 + b * b)
        ancho_px *= cos
        desv_px *= cos

    out.ancho_px = float(ancho_px)
    out.ancho_mm = float(ancho_px * mm_por_px)
    out.desviacion_mm = float(desv_px * mm_por_px)
    out.n_filas = int(len(filas))
    out.bordes = (filas, xl, xr)

    if p.ancho_min_mm is not None and out.ancho_mm < p.ancho_min_mm:
        out.motivo = "ancho_fuera_de_rango"
        return out
    if p.ancho_max_mm is not None and out.ancho_mm > p.ancho_max_mm:
        out.motivo = "ancho_fuera_de_rango"
        return out
    if p.rugosidad_max_rel is not None and out.desviacion_mm > p.rugosidad_max_rel * out.ancho_mm:
        out.motivo = "bordes_irregulares"
        return out
    out.valido = True
    return out


# ---------------------------------------------------------------------------
# Del fotograma de la cámara a la ROI en gris (pasos 2 y 8)
# ---------------------------------------------------------------------------

class PreparadorRazonFija:
    """Preprocesado del artículo: reducir la imagen, gris, recortar la ROI; razón fija.

    ``tam_trabajo`` es el tamaño al que se reduce la imagen antes de recortar: un
    entero fija el ancho y conserva la proporción (por defecto 640); una pareja
    ``(ancho, alto)`` fija ambos, como el 640 x 480 del artículo; ``None`` no
    reduce. Se conserva la proporción por defecto para que los píxeles sigan
    siendo cuadrados, que es lo que supone la corrección de la inclinación.

    ``roi = (x, y, ancho, alto)`` en píxeles de la imagen ya reducida. ``mm_por_px``
    es la razón fija del artículo (allí, 42 px por pulgada: 0.605 mm/px), medida
    con una pieza de ancho conocido (:func:`calibrar_razon_fija`). Solo es válida
    si la cámara mira el cordón de frente, a la misma distancia que durante la
    calibración y con poca distorsión. ``horizontal=True`` indica que el cordón
    cruza la imagen de izquierda a derecha en vez de arriba abajo.
    """

    def __init__(self, mm_por_px: float, roi: tuple[int, int, int, int] | None = None,
                 tam_trabajo: int | tuple[int, int] | None = 640, horizontal: bool = False):
        if not (np.isfinite(mm_por_px) and mm_por_px > 0):
            raise ValueError("mm_por_px debe ser un número positivo")
        self.mm_por_px = float(mm_por_px)
        self.roi = roi
        self.tam_trabajo = tam_trabajo
        self.horizontal = horizontal
        self.geometria = None

    def _tam(self, forma) -> tuple[int, int]:
        h, w = forma[:2]
        if self.tam_trabajo is None:
            return w, h
        if isinstance(self.tam_trabajo, (int, np.integer)):
            return int(self.tam_trabajo), int(round(h * self.tam_trabajo / w))
        return int(self.tam_trabajo[0]), int(self.tam_trabajo[1])

    def preparar(self, imagen: np.ndarray) -> np.ndarray:
        import cv2

        tam = self._tam(imagen.shape)
        if (imagen.shape[1], imagen.shape[0]) != tam:
            imagen = cv2.resize(imagen, tam, interpolation=cv2.INTER_AREA)
        gris = a_gris(imagen)
        if self.roi is not None:
            x, y, w, h = (int(v) for v in self.roi)
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > gris.shape[1] or y + h > gris.shape[0]:
                raise ValueError(f"la ROI {tuple(self.roi)} se sale de la imagen de trabajo "
                                 f"({gris.shape[1]} x {gris.shape[0]} px)")
            gris = gris[y:y + h, x:x + w]
        if self.horizontal:
            gris = np.ascontiguousarray(gris.T)
        return gris

    def roi_a_imagen(self, pts: np.ndarray, forma_imagen) -> np.ndarray:
        """Puntos de la ROI -> píxeles de la imagen original (para dibujar)."""
        pts = np.asarray(pts, dtype=float).copy()
        if self.horizontal:
            pts = pts[..., ::-1].copy()
        if self.roi is not None:
            pts[..., 0] += self.roi[0]
            pts[..., 1] += self.roi[1]
        tw, th = self._tam(forma_imagen)
        pts[..., 0] *= forma_imagen[1] / tw
        pts[..., 1] *= forma_imagen[0] / th
        return pts


class PreparadorCalibrado:
    """Preprocesado con cámara calibrada: la ROI es la vista métrica del plano del cordón.

    Sustituye la razón fija por la rectificación de
    :class:`argos_vision.rectificacion.Rectificador`: quita la distorsión del lente
    y la perspectiva, de modo que sirve también para una cámara oblicua.
    """

    def __init__(self, rectificador):
        self.rect = rectificador
        self.mm_por_px = rectificador.mm_por_px
        self.geometria = (rectificador.x_camara_px, rectificador.altura_camara_px)

    def preparar(self, imagen: np.ndarray) -> np.ndarray:
        return self.rect.rectificar(a_gris(imagen))

    def roi_a_imagen(self, pts: np.ndarray, forma_imagen=None) -> np.ndarray:
        return self.rect.px_a_imagen(np.asarray(pts, dtype=float))


# ---------------------------------------------------------------------------
# Secuencia de fotogramas (pasos 1, 9 y 10)
# ---------------------------------------------------------------------------

@dataclass
class Reporte:
    """Salida del monitor para un fotograma procesado.

    * ``ancho_mm``: medida informada (promedio de los últimos fotogramas válidos);
      ``None`` si todavía no hay ninguno.
    * ``desviacion_mm``: desviación típica de esos fotogramas.
    * ``estado``: uno de :data:`ESTADOS`.
    * ``estable``: las tres últimas medidas difieren menos que la tolerancia.
    * ``medida``: la :class:`MedidaFotograma` del fotograma actual.
    * ``invalidos_seguidos``: fotogramas procesados seguidos sin medida válida; si no
      es cero, ``ancho_mm`` es una medida antigua.
    * ``tiempo_proceso_ms``: lo que tardó el cálculo de este fotograma.
    """

    indice: int
    tiempo: float | None
    medida: MedidaFotograma
    ancho_mm: float | None
    desviacion_mm: float | None
    n_validos: int
    invalidos_seguidos: int
    estado: str
    estable: bool
    tiempo_proceso_ms: float = 0.0


class MonitorExtrusion:
    """Aplica el algoritmo a una secuencia de fotogramas y lleva el estado.

    Sirve para los dos algoritmos: el que se usa lo deciden los parámetros, con
    :class:`ParametrosKazemian` o con
    :class:`argos_vision.barjuei.ParametrosBarjuei`.

    Uso::

        monitor = MonitorExtrusion(preparador, ParametrosKazemian(ancho_objetivo_mm=38.1))
        for fotograma in camara:
            rep = monitor.procesar(fotograma)
            if rep is not None and rep.ancho_mm is not None:
                ...  # rep.ancho_mm es la medida W_k para el controlador
    """

    def __init__(self, preparador, parametros: ParametrosKazemian | None = None):
        self.prep = preparador
        self.p = parametros or ParametrosKazemian()
        self.reiniciar()

    def reiniciar(self) -> None:
        """Olvida la historia (úselo al empezar una capa o un cordón nuevo)."""
        self._i = -1
        self._validos: deque = deque(maxlen=self.p.n_promedio)
        self._ultimas: deque = deque(maxlen=3)     # últimas medidas aceptadas, para la regla de estabilidad
        self._invalidos = 0
        self._rasgado = False
        self._pendiente: float | None = None     # medida que espera confirmación por ser un salto brusco

    def procesar(self, imagen: np.ndarray | None, tiempo: float | None = None) -> Reporte | None:
        """Procesa un fotograma. Devuelve ``None`` si el muestreo lo salta (paso 1).

        Nunca lanza una excepción por culpa de la imagen: un fotograma ausente
        (``None``), vacío o que provoque un error de OpenCV cuenta como fotograma
        sin medida válida, con el motivo anotado, para que el bucle de control
        siga funcionando.
        """
        import time
        import cv2

        self._i += 1
        i = self._i
        if i < self.p.descartar_iniciales or (i - self.p.descartar_iniciales) % self.p.paso_fotogramas:
            return None
        t0 = time.perf_counter()
        if imagen is None or getattr(imagen, "size", 0) == 0:
            med = MedidaFotograma(valido=False, motivo="sin_imagen", mm_por_px=self.prep.mm_por_px)
        else:
            try:
                gris = self.prep.preparar(imagen)
                med = self.p.medir(gris, self.prep.mm_por_px, getattr(self.prep, "geometria", None))
            except (cv2.error, ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError) as e:
                med = MedidaFotograma(valido=False, motivo=f"error: {type(e).__name__}: {str(e)[:120]}",
                                      mm_por_px=self.prep.mm_por_px)
        rep = self._agregar(med, tiempo)
        rep.tiempo_proceso_ms = 1000.0 * (time.perf_counter() - t0)
        return rep

    def _aceptar(self, ancho: float) -> bool:
        """Filtro de saltos: una medida muy distinta de las recientes debe repetirse para creerla.

        Un fotograma mal segmentado que pase todas las comprobaciones suele dar un
        ancho muy diferente del de sus vecinos. Si la medida nueva se aparta más
        de ``salto_max_rel`` de la mediana reciente, se guarda sin usarla; si la
        siguiente medida válida la confirma, el cambio es real y entran las dos;
        si no, la primera se desecha. Un cambio real se retrasa así un solo fotograma.
        """
        p = self.p
        if p.modo != "robusto" or p.salto_max_rel is None or len(self._validos) < 3:
            self._pendiente = None
            return True
        med = float(np.median(self._validos))
        if abs(ancho - med) <= p.salto_max_rel * med:
            self._pendiente = None
            return True
        if self._pendiente is not None and abs(ancho - self._pendiente) <= 0.5 * p.salto_max_rel * med:
            self._validos.clear()            # cambio confirmado: la historia anterior ya no vale
            self._validos.append(self._pendiente)
            self._ultimas.clear()
            self._ultimas.append(self._pendiente)
            self._pendiente = None
            return True
        self._pendiente = ancho
        return False

    def _agregar(self, med: MedidaFotograma, tiempo) -> Reporte:
        p = self.p
        if med.valido and not (np.isfinite(med.ancho_mm) and med.ancho_mm > 0):
            med.valido, med.motivo = False, "medida_no_finita"     # nunca debe entrar en el promedio
        if med.valido:
            if self._rasgado and p.modo == "robusto":
                self._validos.clear()   # tras una interrupción, las medidas viejas ya no describen el cordón
                self._ultimas.clear()
                self._pendiente = None
            if self._aceptar(med.ancho_mm):
                self._validos.append(med.ancho_mm)
                self._ultimas.append(med.ancho_mm)
            else:
                med.motivo = "salto_sin_confirmar"   # válido como fotograma, pero aún no entra en el promedio
            self._invalidos = 0
            self._rasgado = False
        else:
            self._invalidos += 1
            if self._invalidos >= p.n_fallos_rasgado:
                self._rasgado = True
        v = np.array(self._validos, dtype=float)
        if len(v):
            if p.modo == "robusto" and len(v) >= 5:
                ancho = float(np.sort(v)[1:-1].mean())   # media recortada: sin el mayor ni el menor
            elif p.modo == "robusto" and len(v) >= 3:
                ancho = float(np.median(v))
            else:
                ancho = float(v.mean())
            desv = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        else:
            ancho = desv = None
        u = np.array(self._ultimas, dtype=float)
        estable = bool(len(u) == 3 and (u.max() - u.min()) <= p.tolerancia_estabilidad_mm
                       and self._invalidos == 0 and self._pendiente is None)
        if self._rasgado:
            estado = "RASGADO_O_SIN_DEPOSITO"
        elif ancho is None:
            estado = "INICIANDO"
        elif p.ancho_objetivo_mm is None:
            estado = "OK"
        elif ancho > p.ancho_objetivo_mm * (1 + p.tolerancia_rel):
            estado = "SOBREEXTRUSION"
        elif ancho < p.ancho_objetivo_mm * (1 - p.tolerancia_rel):
            estado = "SUBEXTRUSION"
        else:
            estado = "OK"
        return Reporte(self._i, tiempo, med, ancho, desv, len(v), self._invalidos, estado, estable)


# ---------------------------------------------------------------------------
# Calibración de la razón fija y dibujo
# ---------------------------------------------------------------------------

def calibrar_razon_fija(imagenes, ancho_real_mm: float, roi=None, tam_trabajo=640,
                        parametros: ParametrosKazemian | None = None, horizontal: bool = False) -> float:
    """Razón fija en mm/px a partir de imágenes de una pieza de ancho conocido.

    Es la calibración del artículo: allí, una capa moldeada de 38.1 mm midió 63 px
    y de ahí salieron 42 px por pulgada. Devuelve ``mm_por_px``.
    """
    prep = PreparadorRazonFija(1.0, roi, tam_trabajo, horizontal)
    p = replace(parametros or ParametrosKazemian(), ancho_min_mm=None, ancho_max_mm=None)
    anchos = []
    for img in imagenes:
        med = p.medir(prep.preparar(img), 1.0)
        if med.valido:
            anchos.append(med.ancho_px)
    if not anchos:
        raise ValueError("no se detectó la pieza de referencia en ninguna imagen")
    return float(ancho_real_mm / np.median(anchos))


_COLORES = {"OK": (0, 200, 0), "SOBREEXTRUSION": (0, 0, 255), "SUBEXTRUSION": (0, 140, 255),
            "RASGADO_O_SIN_DEPOSITO": (0, 0, 255), "INICIANDO": (200, 200, 0)}


def dibujar_reporte(imagen: np.ndarray, reporte: Reporte, preparador) -> np.ndarray:
    """Copia de la imagen con los bordes detectados, el ancho y el estado (como la figura 5)."""
    import cv2

    vis = imagen.copy() if imagen.ndim == 3 else cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    med = reporte.medida
    color = _COLORES.get(reporte.estado, (0, 200, 0))
    esc = max(vis.shape[1] / 640.0, 0.5)
    if hasattr(med, "dibujar"):
        med.dibujar(vis, preparador, esc)
    elif med.bordes is not None:
        filas, xl, xr = med.bordes
        for xs in (xl, xr):
            pts = preparador.roi_a_imagen(np.c_[xs, filas + 0.5], vis.shape)
            cv2.polylines(vis, [np.round(pts).astype(np.int32)], False, (0, 255, 0), max(1, int(round(2 * esc))))
    elif med.contorno is not None:
        pts = preparador.roi_a_imagen(med.contorno.astype(float), vis.shape)
        cv2.polylines(vis, [np.round(pts).astype(np.int32)], True, (0, 255, 255), max(1, int(round(esc))))
    txt = f"{reporte.ancho_mm:.1f} mm" if reporte.ancho_mm is not None else "-- mm"
    if not med.valido:
        txt += f"  [{med.motivo}]"
    cv2.putText(vis, txt, (int(10 * esc), int(28 * esc)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * esc, color,
                max(1, int(round(2 * esc))), cv2.LINE_AA)
    if reporte.estado not in ("OK", "INICIANDO"):
        cv2.putText(vis, reporte.estado.replace("_", " "), (int(10 * esc), int(58 * esc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * esc, (0, 0, 255), max(1, int(round(2 * esc))), cv2.LINE_AA)
    return vis
