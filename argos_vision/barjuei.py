"""Medición del ancho del cordón por bordes: algoritmo de Barjuei et al. (2022).

Referencia: E. Shojaei Barjuei, E. Courteille, D. Rangeard, F. Marie y A. Perrot,
«Real-time vision-based control of industrial manipulators for layer-width setting
in concrete 3D printing applications», Advances in Industrial and Manufacturing
Engineering 5 (2022) 100094, §2.1, §3.3 y §4.3, figuras 3 y 4.

Lo que dice el artículo:

1. una cámara monocroma mira el cordón desde arriba; en la figura 3 el cordón es
   claro sobre un fondo oscuro;
2. un algoritmo de detección de bordes, «developed in LabVIEW», localiza los dos
   bordes del cordón dentro de una región de interés (ROI) rectangular;
3. ``A_i = (x_Ai, y_Ai)`` y ``B_i = (x_Bi, y_Bi)`` son el principio y el final del
   borde ``i`` dentro de la ROI (figura 4);
4. los puntos medios son ``m_i = (A_i + B_i) / 2`` (ecuaciones 1 y 2);
5. el ancho es la distancia entre ellos, ``s_lw = ||m_2 - m_1||`` (ecuación 3);
6. de píxeles a milímetros con una razón fija, 0.126582 mm/px, obtenida con la
   calibración de Zhang; solo vale a distancia cámara-capa constante;
7. el cálculo corre a 10 Hz; el artículo no menciona ningún filtrado temporal.

El artículo no nombra el operador de bordes. Las herramientas de bordes de la
biblioteca de visión de LabVIEW (NI Vision, p. ej. *IMAQ Rake 3* o *IMAQ Find
Edge*) buscan bordes a lo largo de líneas de búsqueda paralelas dentro de un
rectángulo; en cada línea promedian unos píxeles en perpendicular («width», 3 por
defecto), calculan la fuerza del borde con un núcleo («kernel size», 3 por
defecto), descartan los bordes con fuerza menor que un mínimo («minimum edge
strength», 10 por defecto) y devuelven el primer borde de la polaridad pedida. El
modo ``"fiel"`` reproduce ese esquema, que es la lectura más probable del
artículo. La fuerza del borde se calcula como la pendiente de mínimos cuadrados
del perfil en una ventana de ``nucleo`` píxeles (la documentación de NI no da la
fórmula de su núcleo).

Hay dos modos (``ParametrosBarjuei.modo``):

``"fiel"``
    Los pasos anteriores tal cual: primer borde desde cada lado en cada línea de
    búsqueda, extremos ``A_i, B_i``, puntos medios y ecuación (3).

``"robusto"`` (por defecto)
    El artículo reconoce que su detector es «very sensitive to homogeneous (uniform)
    light distribution» (§4.2), y la ecuación (3) sobreestima el ancho si el cordón
    está inclinado o si los dos bordes no se detectan a la misma altura (capítulo 2,
    §3.2, del documento de visión). El modo robusto:

    * corrige la iluminación desigual y comprueba que haya contraste;
    * localiza los bordes de forma aproximada con perfiles promediados en bandas
      horizontales, lo que ignora salpicaduras y bordes espurios de una sola fila;
    * busca el borde exacto de cada fila solo cerca de esa predicción, en el máximo
      de la derivada transversal, con precisión subpíxel;
    * sustituye los extremos y la ecuación (3) por el **ajuste robusto de dos rectas
      paralelas** del capítulo 4 del documento de visión: se minimiza
      ``sum rho(<n, X_j> - c -/+ w/2)`` con ``||n|| = 1``, de modo que ``w`` es la
      distancia perpendicular entre los bordes. Se resuelve con mínimos cuadrados
      reponderados; cada iteración es un problema de valores propios (teorema de
      Rayleigh-Ritz) y el costo no aumenta nunca (mayorización-minimización);
    * descarta el fotograma si el resultado no es físicamente plausible.

Dependencias: NumPy y OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._comun import aplanar_iluminacion, estadisticas_otsu, polaridad_auto, recta_robusta, refinar_pico

__all__ = [
    "ParametrosBarjuei",
    "MedidaBarjuei",
    "medir_fotograma_barjuei",
    "ajustar_rectas_paralelas",
    "RAZON_BARJUEI_MM_POR_PX",
]

RAZON_BARJUEI_MM_POR_PX = 0.126582   # razón fija del artículo (§4.3.1)


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------

@dataclass
class ParametrosBarjuei:
    """Parámetros del algoritmo de Barjuei. Las longitudes en píxeles se refieren a la ROI.

    La ROI debe contener un tramo del cordón que la cruce de arriba abajo, con
    fondo a ambos lados (figura 3 del artículo). Los campos de agregación temporal
    tienen los mismos nombres que en :class:`argos_vision.kazemian.ParametrosKazemian`
    para que :class:`argos_vision.kazemian.MonitorExtrusion` sirva con los dos.
    """

    modo: str = "robusto"                 # "fiel" o "robusto"
    polaridad: str | None = None          # "claro" (cordón claro, figura 3), "oscuro" o "auto"; None: según el modo

    # --- líneas de búsqueda (modo fiel; equivalentes a los parámetros de NI Vision) ---
    paso_lineas: int = 2                  # distancia entre líneas de búsqueda (px)
    ancho_perfil: int = 3                 # filas promediadas en perpendicular a cada línea («width»)
    nucleo: int = 3                       # tamaño impar de la ventana de la derivada («kernel size»)
    fuerza_min: float = 10.0              # fuerza mínima del borde, en niveles de gris por píxel

    # --- modo robusto ---
    corregir_iluminacion: bool = True
    contraste_min: float = 20.0           # diferencia mínima de gris entre cordón y fondo
    separabilidad_min: float = 3.0        # índice d' mínimo entre las dos clases de Otsu
    sigma_transversal: float = 1.0        # suavizado gaussiano a través del cordón (px)
    sigma_longitudinal: float = 3.0       # suavizado gaussiano a lo largo del cordón (px)
    fuerza_rel: float = 0.08              # la fuerza mínima es max(fuerza_min_robusto, fuerza_rel * contraste)
    fuerza_min_robusto: float = 3.0
    n_bandas: int | None = None           # bandas para la localización aproximada; None: según el alto de la ROI
    frac_bandas_min: float = 0.6          # fracción mínima de bandas con los dos bordes
    radio_busqueda_frac: float = 0.15     # semiancho de la ventana de búsqueda por fila, como fracción del ancho
    delta_huber: float = 1.5              # parámetro de la pérdida pseudo-Huber (en unidades de la escala robusta)
    frac_puntos_min: float = 0.85         # fracción mínima de filas con borde aceptado, en cada lado (como Kazemian)
    margen_lateral_px: int = 2            # los bordes no pueden quedar a menos de esto de los lados de la ROI
    inclinacion_max_grados: float = 25.0
    cociente_orientacion_max: float = 0.05  # lambda_1 / lambda_2 máximo de la matriz de dispersión

    # --- comprobaciones físicas (opcionales, ambos modos) ---
    ancho_min_mm: float | None = None
    ancho_max_mm: float | None = None
    rugosidad_max_rel: float | None = None

    # --- vista oblicua (solo con cámara calibrada) ---
    altura_pared_mm: float = 0.0

    # --- agregación temporal (MonitorExtrusion) ---
    descartar_iniciales: int = 0          # el artículo no descarta fotogramas
    paso_fotogramas: int = 1              # el artículo procesa a 10 Hz; ajústese a los fps de la cámara
    n_promedio: int | None = None         # None: 1 en modo fiel (sin filtrado, como el artículo), 3 en robusto
    n_fallos_rasgado: int = 5
    ancho_objetivo_mm: float | None = None
    tolerancia_rel: float = 0.10
    tolerancia_estabilidad_mm: float = 2.54
    salto_max_rel: float | None = 0.25

    def __post_init__(self):
        if self.modo not in ("fiel", "robusto"):
            raise ValueError("modo debe ser 'fiel' o 'robusto'")
        if self.polaridad is None:
            self.polaridad = "claro" if self.modo == "fiel" else "auto"
        if self.polaridad not in ("oscuro", "claro", "auto"):
            raise ValueError("polaridad debe ser 'oscuro', 'claro' o 'auto'")
        if self.n_promedio is None:
            self.n_promedio = 1 if self.modo == "fiel" else 3
        if self.nucleo < 3 or self.nucleo % 2 == 0:
            raise ValueError("nucleo debe ser impar y al menos 3")
        for nombre in ("paso_lineas", "ancho_perfil", "n_promedio", "n_fallos_rasgado", "paso_fotogramas"):
            if int(getattr(self, nombre)) < 1:
                raise ValueError(f"{nombre} debe ser al menos 1")
        if self.descartar_iniciales < 0:
            raise ValueError("descartar_iniciales no puede ser negativo")
        if self.fuerza_min <= 0 or self.fuerza_min_robusto <= 0 or self.fuerza_rel < 0:
            raise ValueError("las fuerzas mínimas deben ser positivas")
        if self.sigma_transversal <= 0 or self.sigma_longitudinal <= 0:
            raise ValueError("los suavizados deben ser positivos")
        if not (0.0 < self.frac_puntos_min <= 1.0) or not (0.0 < self.frac_bandas_min <= 1.0):
            raise ValueError("frac_puntos_min y frac_bandas_min deben estar en (0, 1]")
        if self.delta_huber <= 0 or self.radio_busqueda_frac <= 0:
            raise ValueError("delta_huber y radio_busqueda_frac deben ser positivos")
        if self.n_bandas is not None and self.n_bandas < 2:
            raise ValueError("n_bandas debe ser al menos 2")
        if self.ancho_objetivo_mm is not None and self.ancho_objetivo_mm <= 0:
            raise ValueError("ancho_objetivo_mm debe ser positivo")
        if (self.ancho_min_mm is not None and self.ancho_max_mm is not None
                and self.ancho_min_mm >= self.ancho_max_mm):
            raise ValueError("ancho_min_mm debe ser menor que ancho_max_mm")
        if not (0.0 < self.tolerancia_rel < 1.0):
            raise ValueError("tolerancia_rel debe estar en (0, 1)")

    def medir(self, gris: np.ndarray, mm_por_px: float, geometria=None) -> "MedidaBarjuei":
        """Mide un fotograma con estos parámetros (lo usa :class:`MonitorExtrusion`)."""
        return medir_fotograma_barjuei(gris, mm_por_px, self, geometria)


# ---------------------------------------------------------------------------
# Resultado de un fotograma
# ---------------------------------------------------------------------------

@dataclass
class MedidaBarjuei:
    """Medida de un fotograma con el algoritmo de Barjuei.

    * ``ancho_mm`` / ``ancho_px``: el ancho medido (ecuación 3 en modo fiel; distancia
      perpendicular entre las rectas ajustadas en modo robusto).
    * ``ancho_ec3_px``: la ecuación (3) del artículo sobre los mismos puntos de borde,
      para comparar.
    * ``puntos_izq``, ``puntos_der``: puntos de borde ``(x, y)`` en la ROI.
    * ``extremos``: ``(A1, B1, A2, B2, m1, m2)`` de la figura 4.
    * ``recta``: ``(n, c, w)`` del ajuste de rectas paralelas (modo robusto).
    * ``sigma_px``: escala robusta de los residuos de los bordes respecto a las rectas.
    * ``desviacion_mm``: desviación típica del ancho entre filas (rugosidad).
    * ``frac_puntos``: fracción de filas con borde aceptado, en el peor de los dos lados.
    """

    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    ancho_px: float = float("nan")
    ancho_ec3_px: float = float("nan")
    desviacion_mm: float = float("nan")
    sigma_px: float = float("nan")
    inclinacion_grados: float = 0.0
    n_puntos_izq: int = 0
    n_puntos_der: int = 0
    frac_puntos: float = float("nan")
    umbral: float = float("nan")              # fuerza mínima de borde usada
    contraste: float = float("nan")
    separabilidad: float = float("nan")
    iteraciones: int = 0
    mm_por_px: float = float("nan")
    halo_px: float = 0.0                      # sin uso; existe por compatibilidad con MedidaFotograma
    puntos_izq: np.ndarray | None = None
    puntos_der: np.ndarray | None = None
    extremos: tuple | None = None
    recta: tuple | None = None
    historial_costo: list = field(default_factory=list)

    def dibujar(self, vis: np.ndarray, preparador, esc: float = 1.0) -> None:
        """Dibuja los bordes, las rectas y el segmento entre puntos medios (como la figura 3)."""
        import cv2

        grosor = max(1, int(round(esc)))
        a_img = lambda P: np.round(preparador.roi_a_imagen(np.asarray(P, dtype=float), vis.shape)).astype(np.int32)
        for P in (self.puntos_izq, self.puntos_der):
            if P is not None and len(P):
                for q in a_img(P)[:: max(1, len(P) // 60)]:
                    cv2.circle(vis, (int(q[0]), int(q[1])), grosor, (0, 0, 255), -1, cv2.LINE_AA)
        if self.recta is not None and self.puntos_izq is not None and len(self.puntos_izq):
            n, c, w = self.recta
            ys = np.concatenate([self.puntos_izq[:, 1], self.puntos_der[:, 1]])
            y0, y1 = float(ys.min()), float(ys.max())
            t = np.array([-n[1], n[0]])
            for off in (-w / 2.0, w / 2.0):
                base = n * (c + off)
                # puntos de la recta con y = y0 e y = y1 (la recta no es horizontal)
                pts = [base + t * ((y - base[1]) / t[1]) for y in (y0, y1)] if abs(t[1]) > 1e-9 else [base, base]
                q = a_img(np.array(pts))
                cv2.line(vis, tuple(map(int, q[0])), tuple(map(int, q[1])), (255, 255, 0), grosor, cv2.LINE_AA)
        if self.extremos is not None:
            A1, B1, A2, B2, m1, m2 = self.extremos
            q = a_img(np.array([m1, m2]))
            cv2.line(vis, tuple(map(int, q[0])), tuple(map(int, q[1])), (0, 0, 255), grosor, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Ajuste robusto de dos rectas paralelas (capítulo 4 del documento de visión)
# ---------------------------------------------------------------------------

def _ajuste_ponderado(XL, XR, wL, wR):
    """Mínimos cuadrados ponderados de dos rectas paralelas (proposición 4, con pesos).

    Para ``n`` fijo, el óptimo de las posiciones son las proyecciones de los
    centroides ponderados; el problema se reduce a ``min n^T S n`` con ``||n|| = 1``,
    cuyo mínimo es el vector propio del menor valor propio de ``S`` (Rayleigh-Ritz).
    Devuelve ``(n, c, w, lambda1/lambda2)``.
    """
    sL, sR = wL.sum(), wR.sum()
    gL = (wL[:, None] * XL).sum(axis=0) / sL
    gR = (wR[:, None] * XR).sum(axis=0) / sR
    DL, DR = XL - gL, XR - gR
    S = (wL[:, None] * DL).T @ DL + (wR[:, None] * DR).T @ DR
    val, vec = np.linalg.eigh(S)                 # valores propios en orden creciente
    n = vec[:, 0]
    d = gR - gL
    if n @ d < 0:                                # orientación: de la recta izquierda a la derecha
        n = -n
    w = float(n @ d)
    c = float(n @ (gL + gR) / 2.0)
    cociente = float(val[0] / val[1]) if val[1] > 0 else np.inf
    return n, c, w, cociente


def _pseudo_huber(u, delta):
    return delta * delta * (np.sqrt(1.0 + (u / delta) ** 2) - 1.0)


def ajustar_rectas_paralelas(XL: np.ndarray, XR: np.ndarray, delta: float = 1.5, escala_min: float = 0.05,
                             max_iter: int = 60, tol: float = 1e-10, etapas: int = 2) -> dict:
    """Ajuste robusto de dos rectas paralelas a los puntos de cada borde.

    Resuelve, con ``u_j`` el residuo de cada punto dividido por la escala ``s``,

        min_{n, c, w}  sum_{j en L} rho(<n, X_j> - c + w/2) + sum_{j en R} rho(<n, X_j> - c - w/2)
        s.a.           ||n|| = 1,

    con la pérdida pseudo-Huber ``rho(u) = delta^2 (sqrt(1 + (u/delta)^2) - 1)``.
    El borde izquierdo es ``<n, X> = c - w/2`` y el derecho ``<n, X> = c + w/2``;
    con ``||n|| = 1``, ``w`` es su distancia perpendicular.

    Método: mínimos cuadrados reponderados. Como ``rho(u) = phi(u^2)`` con ``phi``
    cóncava, la parábola ``rho(u0) + phi'(u0^2)(u^2 - u0^2)`` está por encima de
    ``rho`` y la toca en ``u0``; minimizarla es un problema de mínimos cuadrados
    ponderados con pesos ``phi'(u0^2) = 1/(2 sqrt(1 + (u0/delta)^2))``, que se
    resuelve de forma exacta y global con :func:`_ajuste_ponderado`. Por eso, con la
    escala fija, el costo no aumenta en ninguna iteración (mayorización-minimización).

    La escala se estima con la desviación absoluta mediana (MAD) de los residuos al
    comenzar cada etapa y queda fija durante la etapa.

    Devuelve un diccionario con ``n``, ``c``, ``w``, ``escala``, ``pesos_izq``,
    ``pesos_der``, ``residuos_izq``, ``residuos_der``, ``cociente`` (``lambda1/lambda2``,
    condicionamiento de la orientación), ``iteraciones`` e ``historial`` (costo por
    iteración, en cada etapa).
    """
    XL = np.asarray(XL, dtype=float).reshape(-1, 2)
    XR = np.asarray(XR, dtype=float).reshape(-1, 2)
    if len(XL) < 2 or len(XR) < 2:
        raise ValueError("hacen falta al menos dos puntos en cada borde")
    wL, wR = np.ones(len(XL)), np.ones(len(XR))
    n, c, w, cociente = _ajuste_ponderado(XL, XR, wL, wR)
    historial, it_total = [], 0

    def residuos(n, c, w):
        return XL @ n - (c - w / 2.0), XR @ n - (c + w / 2.0)

    escala = escala_min
    for _ in range(max(1, etapas)):
        rL, rR = residuos(n, c, w)
        r = np.concatenate([rL, rR])
        escala = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), escala_min)
        costo = lambda rL, rR: float(_pseudo_huber(rL / escala, delta).sum() + _pseudo_huber(rR / escala, delta).sum())
        hist = [costo(rL, rR)]
        for _ in range(max_iter):
            it_total += 1
            wL = 1.0 / np.sqrt(1.0 + (rL / (escala * delta)) ** 2)
            wR = 1.0 / np.sqrt(1.0 + (rR / (escala * delta)) ** 2)
            n_new, c_new, w_new, cociente = _ajuste_ponderado(XL, XR, wL, wR)
            cambio = np.linalg.norm(n_new - n) + (abs(c_new - c) + abs(w_new - w)) / max(abs(w), 1.0)
            n, c, w = n_new, c_new, w_new
            rL, rR = residuos(n, c, w)
            hist.append(costo(rL, rR))
            if cambio < tol:
                break
        historial.append(hist)

    rL, rR = residuos(n, c, w)
    return dict(n=n, c=c, w=w, escala=escala, pesos_izq=wL, pesos_der=wR, residuos_izq=rL, residuos_der=rR,
                cociente=cociente, iteraciones=it_total, historial=historial)


# ---------------------------------------------------------------------------
# Utilidades de bordes
# ---------------------------------------------------------------------------

def _derivada_mc(perfiles: np.ndarray, nucleo: int) -> np.ndarray:
    """Pendiente de mínimos cuadrados de cada perfil en una ventana de ``nucleo`` muestras.

    Es el filtro de Savitzky-Golay de orden 1: ``e(x) = sum_j j p(x + j) / sum_j j^2``,
    con ``j = -h..h``. Para ``nucleo = 3`` es la diferencia central. Vale 0 en los
    ``h`` píxeles de cada extremo.
    """
    h = nucleo // 2
    F, W = perfiles.shape
    e = np.zeros((F, W), dtype=float)
    if W <= 2 * h:
        return e
    j = np.arange(-h, h + 1, dtype=float)
    k = j / np.sum(j * j)
    for jj, kk in zip(range(-h, h + 1), k):
        e[:, h:W - h] += kk * perfiles[:, h + jj:W - h + jj]
    return e


def _primer_borde(E: np.ndarray, umbral: float, desde_derecha: bool):
    """Primer borde de cada fila de ``E`` (fuerza con el signo buscado), como «Get First Edge».

    Recorre la fila en el sentido indicado, toma el primer tramo con fuerza
    ``>= umbral`` y devuelve el máximo de ese tramo con precisión subpíxel.
    Devuelve ``(x, hay)``.
    """
    F, W = E.shape
    Ed = E[:, ::-1] if desde_derecha else E
    m = Ed >= umbral
    hay = m.any(axis=1)
    ini = np.argmax(m, axis=1)
    cols = np.arange(W)[None, :]
    fin_m = (~m) & (cols > ini[:, None])
    fin = np.where(fin_m.any(axis=1), np.argmax(fin_m, axis=1), W)
    tramo = (cols >= ini[:, None]) & (cols < fin[:, None])
    j = np.argmax(np.where(tramo, Ed, -np.inf), axis=1)
    fila_idx = np.arange(F)
    x = j + refinar_pico(Ed, fila_idx, j)
    if desde_derecha:
        x = (W - 1) - x
    return x, hay


def _extremos(PL: np.ndarray, PR: np.ndarray):
    """Extremos y puntos medios de la figura 4: ``A`` el primer punto (menor y), ``B`` el último."""
    A1, B1 = PL[np.argmin(PL[:, 1])], PL[np.argmax(PL[:, 1])]
    A2, B2 = PR[np.argmin(PR[:, 1])], PR[np.argmax(PR[:, 1])]
    m1, m2 = (A1 + B1) / 2.0, (A2 + B2) / 2.0
    return (A1, B1, A2, B2, m1, m2), float(np.linalg.norm(m2 - m1))


def _corregir_pared(P: np.ndarray, lado: int, geometria, mm_por_px: float, altura_pared_mm: float) -> np.ndarray:
    """Corrección de la pared lateral visible (ver :mod:`argos_vision.kazemian`), punto a punto."""
    if altura_pared_mm <= 0 or geometria is None or not len(P):
        return P
    xc, hc = geometria
    k = (altura_pared_mm / mm_por_px) / max(hc, 1e-6)
    P = P.copy()
    x = P[:, 0]
    if lado < 0:
        P[:, 0] = np.where(xc < x, x + (x - xc) * k, x)
    else:
        P[:, 0] = np.where(xc > x, x - (xc - x) * k, x)
    return P


# ---------------------------------------------------------------------------
# Un fotograma
# ---------------------------------------------------------------------------

def medir_fotograma_barjuei(gris: np.ndarray, mm_por_px: float, p: ParametrosBarjuei | None = None,
                            geometria: tuple[float, float] | None = None) -> MedidaBarjuei:
    """Mide el ancho del cordón en una ROI en escala de grises con el algoritmo de Barjuei.

    ``gris`` es la ROI (uint8) con el cordón aproximadamente vertical; ``mm_por_px``,
    el tamaño de su píxel. ``geometria = (x_camara_px, altura_camara_px)`` solo se
    usa para la corrección de pared (``p.altura_pared_mm > 0``).
    """
    import cv2

    p = p or ParametrosBarjuei()
    if gris.ndim != 2:
        raise ValueError("medir_fotograma_barjuei espera una imagen en escala de grises")
    if gris.dtype != np.uint8:
        gris = np.clip(gris, 0, 255).astype(np.uint8)
    if not (np.isfinite(mm_por_px) and mm_por_px > 0):
        raise ValueError("mm_por_px debe ser un número positivo")
    H, W = gris.shape
    out = MedidaBarjuei(valido=False, mm_por_px=mm_por_px)
    if H < 16 or W < 16:
        out.motivo = "roi_demasiado_pequena"
        return out
    polaridad = polaridad_auto(gris) if p.polaridad == "auto" else p.polaridad
    signo = 1.0 if polaridad == "claro" else -1.0      # al entrar en el cordón por la izquierda el gris sube si es claro

    if p.modo == "fiel":
        return _medir_fiel(gris, mm_por_px, p, signo, geometria, out)
    return _medir_robusto(gris, mm_por_px, p, signo, polaridad, geometria, out)


def _cerrar(out: MedidaBarjuei, p: ParametrosBarjuei, ancho_px: float, mm_por_px: float) -> MedidaBarjuei:
    out.ancho_px = float(ancho_px)
    out.ancho_mm = float(ancho_px * mm_por_px)
    if p.ancho_min_mm is not None and out.ancho_mm < p.ancho_min_mm:
        out.motivo = "ancho_fuera_de_rango"
        return out
    if p.ancho_max_mm is not None and out.ancho_mm > p.ancho_max_mm:
        out.motivo = "ancho_fuera_de_rango"
        return out
    if (p.rugosidad_max_rel is not None and np.isfinite(out.desviacion_mm)
            and out.desviacion_mm > p.rugosidad_max_rel * out.ancho_mm):
        out.motivo = "bordes_irregulares"
        return out
    out.valido = True
    return out


def _medir_fiel(gris, mm_por_px, p, signo, geometria, out):
    """Líneas de búsqueda, primer borde desde cada lado, extremos y ecuación (3)."""
    H, W = gris.shape
    h = p.ancho_perfil // 2
    filas = np.arange(h, H - h, p.paso_lineas)
    if len(filas) < 2:
        out.motivo = "roi_demasiado_pequena"
        return out
    # perfil de cada línea: promedio de ancho_perfil filas (sumas acumuladas)
    acum = np.vstack([np.zeros((1, W)), np.cumsum(gris.astype(float), axis=0)])
    perfiles = (acum[filas + h + 1] - acum[filas - h]) / (2 * h + 1)
    E = signo * _derivada_mc(perfiles, p.nucleo)
    out.umbral = float(p.fuerza_min)
    xl, hay_l = _primer_borde(E, p.fuerza_min, desde_derecha=False)
    # E es la derivada de izquierda a derecha: en el borde derecho el cordón termina y E < 0
    xr, hay_r = _primer_borde(-E, p.fuerza_min, desde_derecha=True)
    PL = np.c_[xl[hay_l], filas[hay_l].astype(float)]
    PR = np.c_[xr[hay_r], filas[hay_r].astype(float)]
    PL = _corregir_pared(PL, -1, geometria, mm_por_px, p.altura_pared_mm)
    PR = _corregir_pared(PR, +1, geometria, mm_por_px, p.altura_pared_mm)
    out.puntos_izq, out.puntos_der = PL, PR
    out.n_puntos_izq, out.n_puntos_der = len(PL), len(PR)
    out.frac_puntos = min(len(PL), len(PR)) / float(len(filas))
    if len(PL) < 2 or len(PR) < 2:
        out.motivo = "sin_bordes"
        return out
    out.extremos, s_lw = _extremos(PL, PR)
    out.ancho_ec3_px = s_lw
    m1, m2 = out.extremos[4], out.extremos[5]
    if m2[0] <= m1[0]:
        out.motivo = "bordes_cruzados"     # p. ej., polaridad equivocada
        return out
    comunes = np.intersect1d(PL[:, 1], PR[:, 1])
    if len(comunes) > 2:
        dl = dict(zip(PL[:, 1], PL[:, 0]))
        dr = dict(zip(PR[:, 1], PR[:, 0]))
        out.desviacion_mm = float(np.std([dr[y] - dl[y] for y in comunes]) * mm_por_px)
    return _cerrar(out, p, s_lw, mm_por_px)


def _pares_por_banda(Eb: np.ndarray, umbral: float, margen: int, w_min_px: float, w_max_px: float):
    """En el perfil de fuerza promediado de una banda, el par (izquierdo, derecho) más fuerte.

    Candidatos izquierdos: máximos locales de ``Eb`` con valor ``>= umbral``;
    derechos: máximos locales de ``-Eb``. Se elige el par con ``x_izq < x_der``,
    separación dentro de ``[w_min_px, w_max_px]`` y lejos de los lados, que
    maximiza la menor de las dos fuerzas. Devuelve ``(xl, xr)`` o ``None``.
    """
    W = len(Eb)

    def maximos(v):
        i = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] >= umbral)) + 1
        return i[(i >= margen) & (i <= W - 1 - margen)]

    iL, iR = maximos(Eb), maximos(-Eb)
    if len(iL) == 0 or len(iR) == 0:
        return None
    sep = iR[None, :] - iL[:, None]
    ok = (sep >= w_min_px) & (sep <= w_max_px)
    if not ok.any():
        return None
    puntaje = np.where(ok, np.minimum(Eb[iL][:, None], -Eb[iR][None, :]), -np.inf)
    a, b = np.unravel_index(np.argmax(puntaje), puntaje.shape)
    return float(iL[a]), float(iR[b])


def _buscar_cerca(E: np.ndarray, filas: np.ndarray, centro: np.ndarray, r: int, umbral: float):
    """Máximo de ``E`` en ``[centro - r, centro + r]`` de cada fila, con precisión subpíxel.

    Solo se acepta si es un máximo local (no el flanco de un borde más fuerte que
    queda fuera de la ventana) y supera ``umbral``. Devuelve ``(x, ok)``.
    """
    W = E.shape[1]
    F = len(filas)
    c = np.round(centro).astype(int)
    desp = np.arange(-r, r + 1)
    cols = c[:, None] + desp[None, :]
    validas = (cols >= 1) & (cols <= W - 2)
    colsc = np.clip(cols, 1, W - 2)
    Ef = E[filas]
    v = np.where(validas, np.take_along_axis(Ef, colsc, axis=1), -np.inf)
    i = np.argmax(v, axis=1)
    fila_idx = np.arange(F)
    j = colsc[fila_idx, i]
    e0, em, ep = Ef[fila_idx, j], Ef[fila_idx, j - 1], Ef[fila_idx, j + 1]
    ok = np.isfinite(v[fila_idx, i]) & (e0 >= umbral) & (em <= e0) & (ep <= e0)
    return j + refinar_pico(Ef, fila_idx, j), ok


def _medir_robusto(gris, mm_por_px, p, signo, polaridad, geometria, out):
    import cv2

    H, W = gris.shape
    if p.corregir_iluminacion:
        img_f = aplanar_iluminacion(gris, oscuro=(polaridad == "oscuro"), flotante=True)
        img = np.round(img_f).astype(np.uint8)
    else:
        img_f, img = gris.astype(np.float32), gris

    # contraste: Otsu solo como diagnóstico de bimodalidad
    t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    est = estadisticas_otsu(img, t)
    if est is None:
        out.motivo = "sin_contraste"
        return out
    (_, mu0, s0, _), (_, mu1, s1, _) = est
    out.contraste = float(mu1 - mu0)
    out.separabilidad = float((mu1 - mu0) / max(np.sqrt(0.5 * (s0 * s0 + s1 * s1)), 1e-6))
    if out.contraste < p.contraste_min or out.separabilidad < p.separabilidad_min:
        out.motivo = "sin_contraste"
        return out
    umbral = max(p.fuerza_min_robusto, p.fuerza_rel * out.contraste)
    out.umbral = float(umbral)

    # fuerza del borde: derivada transversal de la imagen suavizada (más a lo largo que a través)
    g = cv2.GaussianBlur(img_f, (0, 0), sigmaX=p.sigma_transversal, sigmaY=p.sigma_longitudinal,
                         borderType=cv2.BORDER_REPLICATE)
    E = signo * cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE).astype(float) / 8.0

    # 1) localización aproximada por bandas
    nb = p.n_bandas or int(np.clip(H // 24, 3, 8))
    lim = np.linspace(0, H, nb + 1).round().astype(int)
    margen = max(p.margen_lateral_px, 1)
    w_min_px = max(3.0, (p.ancho_min_mm / mm_por_px) * 0.8) if p.ancho_min_mm else 3.0
    w_max_px = (p.ancho_max_mm / mm_por_px) * 1.25 if p.ancho_max_mm else float(W)
    yb, xlb, xrb = [], [], []
    for a, b in zip(lim[:-1], lim[1:]):
        if b - a < 3:
            continue
        par = _pares_por_banda(E[a:b].mean(axis=0), umbral, margen, w_min_px, w_max_px)
        if par is not None:
            yb.append(0.5 * (a + b - 1))
            xlb.append(par[0])
            xrb.append(par[1])
    if len(yb) < max(2, int(np.ceil(p.frac_bandas_min * nb))):
        out.motivo = "sin_bordes" if len(yb) == 0 else "no_cruza_la_roi"
        return out
    yb, xlb, xrb = map(np.asarray, (yb, xlb, xrb))
    # descarta bandas cuyo ancho se aparta mucho de la mediana (un par equivocado)
    wb = xrb - xlb
    buenas = np.abs(wb - np.median(wb)) <= 0.25 * np.median(wb) + 2.0
    if buenas.sum() < 2:
        out.motivo = "bordes_inconsistentes"
        return out
    yb, xlb, xrb = yb[buenas], xlb[buenas], xrb[buenas]
    if len(yb) >= 3:
        aL, bL = recta_robusta(yb, xlb)
        aR, bR = recta_robusta(yb, xrb)
    else:
        bL = (xlb[1] - xlb[0]) / (yb[1] - yb[0])
        bR = (xrb[1] - xrb[0]) / (yb[1] - yb[0])
        aL, aR = xlb[0] - bL * yb[0], xrb[0] - bR * yb[0]

    # 2) borde exacto de cada fila, cerca de la predicción
    filas = np.arange(H)
    w_aprox = float(np.median(xrb - xlb))
    r = int(max(3, np.ceil(p.radio_busqueda_frac * w_aprox)))
    xl, okl = _buscar_cerca(E, filas, aL + bL * filas, r, umbral)
    xr, okr = _buscar_cerca(-E, filas, aR + bR * filas, r, umbral)
    PL = np.c_[xl[okl], filas[okl].astype(float)]
    PR = np.c_[xr[okr], filas[okr].astype(float)]
    out.n_puntos_izq, out.n_puntos_der = len(PL), len(PR)
    out.frac_puntos = min(len(PL), len(PR)) / float(H)
    if out.frac_puntos < p.frac_puntos_min or len(PL) < 3 or len(PR) < 3:
        out.puntos_izq, out.puntos_der = PL, PR
        out.motivo = "no_cruza_la_roi"
        return out
    if (PL[:, 0].min() < margen or PR[:, 0].max() > W - 1 - margen):
        out.puntos_izq, out.puntos_der = PL, PR
        out.motivo = "toca_borde_lateral"
        return out
    PL = _corregir_pared(PL, -1, geometria, mm_por_px, p.altura_pared_mm)
    PR = _corregir_pared(PR, +1, geometria, mm_por_px, p.altura_pared_mm)
    out.puntos_izq, out.puntos_der = PL, PR
    out.extremos, out.ancho_ec3_px = _extremos(PL, PR)

    # 3) ajuste robusto de dos rectas paralelas
    aj = ajustar_rectas_paralelas(PL, PR, delta=p.delta_huber)
    n, c, w = aj["n"], aj["c"], aj["w"]
    out.recta = (n, c, w)
    out.sigma_px = float(aj["escala"])
    out.iteraciones = int(aj["iteraciones"])
    out.historial_costo = aj["historial"]
    out.inclinacion_grados = float(np.degrees(np.arctan2(-n[1], n[0])))
    if aj["cociente"] > p.cociente_orientacion_max:
        out.motivo = "orientacion_indeterminada"
        return out
    if abs(out.inclinacion_grados) > p.inclinacion_max_grados:
        out.motivo = "inclinacion_excesiva"
        return out
    if not (w > 0):
        out.motivo = "bordes_cruzados"
        return out
    # rugosidad: ancho por fila, medido en perpendicular, donde hay los dos bordes
    dl = dict(zip(PL[:, 1], PL @ n))
    dr = dict(zip(PR[:, 1], PR @ n))
    comunes = [y for y in dl if y in dr]
    if len(comunes) > 2:
        d = np.array([dr[y] - dl[y] for y in comunes])
        med = np.median(d)
        dentro = np.abs(d - med) <= 3.0 * max(1.4826 * np.median(np.abs(d - med)), 0.5)
        out.desviacion_mm = float(np.std(d[dentro]) * mm_por_px)
    return _cerrar(out, p, w, mm_por_px)
