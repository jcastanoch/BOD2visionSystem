"""Ancho del cordón por líneas segmentadas y distancias, adaptado de Rill-García et al. (2022).

Rill-García, R., Dokladalova, E., Dokládal, P., Caron, J.-F., Mesnil, R., Margerit, P.
y Charrier, M. (2022). Inline monitoring of 3D concrete printing using computer
vision. Additive Manufacturing, 60, 103175. https://doi.org/10.1016/j.addma.2022.103175
Código del artículo: https://github.com/Sutadasuto/3dcp_cv_monitoring_inline

Qué hace el artículo (cámara lateral en la boquilla):
1. Segmenta las líneas oscuras entre capas con una red (U-VGG19).
2. Adelgaza la segmentación a un esqueleto de 1 px.
3. Mide el ancho local de cada capa con la transformada de distancia al esqueleto:
   en el eje medio entre dos líneas, el ancho es 2 veces la distancia. No necesita
   conocer la dirección de las capas y funciona igual en tramos curvos.

Adaptación a la BOD2 (cámara oblicua, ranuras en la cara superior):
- Las "líneas" son las 4 ranuras y los 2 bordes de la cara superior.
- La red U-VGG19 del artículo (39 millones de parámetros) se probó sin reentrenar
  sobre estos videos y NO detecta las ranuras (las encuentra a otra escala y con
  otra apariencia); además no cabe en una Raspberry Pi. Por eso las líneas se
  segmentan aquí con valles de la hessiana y umbral con histéresis. Los pesos de esa
  red tienen licencia CC BY-NC-SA y no se incluyen en este repositorio.
- El esqueleto se limpia (escalones de las diagonales) y se corta en las uniones, para
  que una ranura que toca un borde cuente como dos líneas.
- La distancia entre líneas vecinas se mide con transformadas de distancia: desde un
  punto de una línea se salta a la línea más cercana no visitada (el punto más
  cercano de esa línea), y así hasta cruzar el cordón. Cada salto es la distancia
  perpendicular local entre dos líneas vecinas, también en curvas.
- Las estaciones se toman lejos de las puntas de las líneas: junto a la boquilla las
  líneas se curvan y se juntan, y desde una punta el salto más corto no es perpendicular.
- Escala: la media de los saltos entre ranuras interiores es 10 mm, de modo que
  W = 10 mm * (suma de los saltos de borde a borde) / (salto medio interior).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .estrias import _franjas_utiles, _valles
from .perspectiva import ancho_proyectivo


@dataclass
class ParametrosRG:
    paso_mm: float = 10.0
    n_surcos: int = 4
    ancho_trabajo: int = 960
    recorte: tuple = (0, 200, 480, 272)  # x, y, ancho, alto en la imagen de 960 px
    boquilla: tuple = (0.182, 0.639)  # punto de depósito, fracción del ancho y del alto
    radio_min: float = 35.0
    radio_max: float = 140.0
    sigma_valle: float = 1.6
    umbral_alto: float = 0.35  # fracción del percentil 99 de los valles
    umbral_bajo: float = 0.15
    largo_min_px: int = 15
    margen_punta_px: float = 12.0
    esp_px: tuple = (5.0, 16.0)
    max_giro_grados: float = 35.0
    max_cv_interior: float = 0.2
    malla: int = 8
    max_estaciones: int = 40
    perspectiva: bool = False  # ancho con homografía de la recta sobre la cadena de saltos
    min_estaciones: int = 4
    tolerancia_rel: float = 0.10
    fraccion_consenso: float = 0.6
    zona_texto: tuple = (0.0, 0.76, 0.30, 1.0)


@dataclass
class ResultadoRG:
    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    desviacion_mm: float = float("nan")
    estaciones: list = field(default_factory=list)
    n_estaciones: int = 0
    esqueleto: np.ndarray = None


# ------------------------------------------------------------------ esqueleto
def adelgazar(b):
    """Adelgazamiento de Zhang y Suen (1984): esqueleto de 8-conexión de una imagen binaria."""
    img = (b > 0).astype(np.uint8)
    img = np.pad(img, 1)
    while True:
        cambio = False
        for paso in (0, 1):
            P2 = img[:-2, 1:-1]; P3 = img[:-2, 2:]; P4 = img[1:-1, 2:]; P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]; P7 = img[2:, :-2]; P8 = img[1:-1, :-2]; P9 = img[:-2, :-2]
            vec = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            B = sum(v.astype(np.int32) for v in vec[:8])
            A = sum(((vec[i] == 0) & (vec[i + 1] == 1)).astype(np.int32) for i in range(8))
            c = img[1:-1, 1:-1] == 1
            if paso == 0:
                m = c & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                m = c & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            if m.any():
                img[1:-1, 1:-1][m] = 0
                cambio = True
        if not cambio:
            return img[1:-1, 1:-1]


def _sin_escalones(S):
    """Quita los píxeles sobrantes de los escalones del esqueleto.

    El adelgazamiento de Zhang y Suen deja, en las líneas diagonales, esquinas en L donde un
    píxel tiene 3 vecinos sin ser una unión. Un píxel sobra si tiene al menos 2 vecinos y
    estos siguen conectados entre sí (8-conexión) sin él; se quitan uno a uno.
    """
    S = (S > 0).astype(np.uint8).copy()
    h, w = S.shape
    off = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for y, x in zip(*np.nonzero(S)):
        vec = [(y + dy, x + dx) for dy, dx in off
               if 0 <= y + dy < h and 0 <= x + dx < w and S[y + dy, x + dx]]
        if len(vec) < 2:
            continue
        visto, pila = {vec[0]}, [vec[0]]
        while pila:
            a = pila.pop()
            for b in vec:
                if b not in visto and max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1:
                    visto.add(b)
                    pila.append(b)
        if len(visto) == len(vec):
            S[y, x] = 0
    return S


def lineas(g, util, par: ParametrosRG):
    """Esqueletos etiquetados de las líneas oscuras (ranuras y bordes)."""
    R = _valles(g, par.sigma_valle)
    ref = np.percentile(R[util], 99) if util.any() else R.max()
    R = R / (ref + 1e-6)
    R[~util] = 0
    alto = (R > par.umbral_alto).astype(np.uint8)
    bajo = (R > par.umbral_bajo).astype(np.uint8)
    n, lab = cv2.connectedComponents(bajo, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[alto > 0])] = True
    keep[0] = False
    L = keep[lab]  # histéresis
    S = adelgazar(L)
    S = _sin_escalones(S)
    # cortar en las uniones (píxeles con más de 2 vecinos) para separar líneas que se tocan
    vec = cv2.filter2D(S, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - S
    union = (S > 0) & (vec > 2)
    S[cv2.dilate(union.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(S, connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < par.largo_min_px:
            lab[lab == k] = 0
    return lab


# ----------------------------------------------------------- saltos de línea
def _distancia_a(mask_lineas):
    """Distancia y punto más cercano de un conjunto de píxeles de línea."""
    src = np.where(mask_lineas, 0, 255).astype(np.uint8)
    d, idx = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    return d, idx


def _pix_de_etiqueta(mask, etiqueta):
    """Con DIST_LABEL_PIXEL, OpenCV numera los píxeles fuente (los de línea) desde 1 en orden de barrido por filas."""
    ys, xs = np.nonzero(mask)
    return ys[etiqueta - 1], xs[etiqueta - 1]


def _saltar(lab, inicio, excluir, par, u_ref=None, sentido=1):
    """Saltos sucesivos a la línea no visitada más cercana, sin girar más de max_giro.

    Si u_ref está dado, el primer salto debe tener sentido `sentido` respecto a u_ref
    (+1 igual, -1 opuesto). Devuelve (saltos, líneas, dirección del primer salto).
    """
    visit = set(excluir)
    pos = np.array(inicio, float)
    cmax = np.cos(np.radians(par.max_giro_grados))
    saltos, seq, pts, u_prev, u0 = [], [], [], u_ref if u_ref is not None else None, None
    while True:
        mask = (lab > 0) & ~np.isin(lab, list(visit))
        if not mask.any():
            break
        _, idx = _distancia_a(mask)
        x, y = int(round(pos[0])), int(round(pos[1]))
        yy, xx = _pix_de_etiqueta(mask, idx[y, x])
        v = np.array([xx, yy], float) - pos
        dist = float(np.hypot(*v))
        if dist < 1e-6 or dist > 2.6 * par.esp_px[1]:
            break
        u = v / dist
        if u_prev is not None:
            ref = u_prev * (sentido if not saltos else 1)
            if np.dot(u, ref) < cmax:
                break
        if saltos and dist > 1.8 * np.median(saltos):
            break
        visit.add(int(lab[yy, xx]))
        saltos.append(dist)
        seq.append(int(lab[yy, xx]))
        pts.append((int(xx), int(yy)))
        if u0 is None:
            u0 = u
        u_prev = u
        pos = np.array([xx, yy], float)
    return saltos, seq, pts, u0


def _cruzar(lab, inicio, k0, par):
    """Cruza el cordón desde un punto de la línea k0: primero hacia un lado, luego hacia el otro.

    Devuelve los saltos en orden de un borde al otro y los puntos de llegada (incluido el inicio).
    """
    a, seq_a, pa, u0 = _saltar(lab, inicio, {k0}, par)
    if u0 is None:
        return [], []
    b, _, pb, _ = _saltar(lab, inicio, {k0, *seq_a}, par, u_ref=u0, sentido=-1)
    return list(reversed(b)) + a, list(reversed(pb)) + [(int(inicio[0]), int(inicio[1]))] + pa


def medir_fotograma(imagen, par: ParametrosRG | None = None) -> ResultadoRG:
    par = par or ParametrosRG()
    h0, w0 = imagen.shape[:2]
    e = par.ancho_trabajo / w0
    im = cv2.resize(imagen, (par.ancho_trabajo, round(h0 * e)), interpolation=cv2.INTER_AREA) if e != 1 else imagen
    g = (im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    H, W = g.shape
    util = _franjas_utiles(g)
    x0, y0, x1, y1 = par.zona_texto
    util[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = False
    rx, ry, rw, rh = par.recorte
    g = g[ry:ry + rh, rx:rx + rw]
    util = util[ry:ry + rh, rx:rx + rw]
    lab = lineas(g, util, par)
    if lab.max() == 0:
        return ResultadoRG(False, "sin_lineas", esqueleto=lab)
    cx, cy = par.boquilla[0] * W - rx, par.boquilla[1] * H - ry
    ys, xs = np.nonzero(lab)
    r = np.hypot(xs - cx, ys - cy)
    # lejos de las puntas de las líneas: al salir de la boquilla las líneas se curvan y
    # se juntan, y desde una punta el salto más corto no es perpendicular
    S = (lab > 0).astype(np.uint8)
    vec = cv2.filter2D(S, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - S
    d_punta = cv2.distanceTransform(np.where((S > 0) & (vec <= 1), 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    sel = np.nonzero((r > par.radio_min) & (r < par.radio_max) & (d_punta[ys, xs] >= par.margen_punta_px))[0]
    if len(sel) == 0:
        return ResultadoRG(False, "sin_lineas_cerca", esqueleto=lab)
    # estaciones: un punto cada `malla` px de esqueleto, de cerca a lejos de la boquilla
    orden = sel[np.argsort(r[sel])]
    elegidos = []
    for i in orden:
        p = (xs[i], ys[i])
        if all(abs(p[0] - q[0]) + abs(p[1] - q[1]) >= par.malla for q in elegidos):
            elegidos.append(p)
        if len(elegidos) >= par.max_estaciones:
            break
    est = []
    for p in elegidos:
        k0 = int(lab[p[1], p[0]])
        # ventana alrededor de la estación: los saltos no pueden salir de ella, y las
        # transformadas de distancia sobre la ventana son mucho más baratas
        R = int(np.ceil(1.2 * (par.n_surcos + 1) * par.esp_px[1]))
        vx, vy = max(p[0] - R, 0), max(p[1] - R, 0)
        sub = lab[vy:p[1] + R + 1, vx:p[0] + R + 1]
        saltos, puntos = _cruzar(sub, (p[0] - vx, p[1] - vy), k0, par)
        puntos = [(q[0] + vx, q[1] + vy) for q in puntos]
        if len(saltos) != par.n_surcos + 1:
            continue
        interior = np.array(saltos[1:-1])
        if interior.std() / interior.mean() > par.max_cv_interior:
            continue
        paso = float(interior.mean())
        if not (par.esp_px[0] <= paso <= par.esp_px[1]):
            continue
        if par.perspectiva:
            # posiciones de las 6 líneas a lo largo de la cadena de saltos
            w = ancho_proyectivo(np.concatenate([[0.0], np.cumsum(saltos)]), par.paso_mm)
            if w is None:
                continue
        else:
            w = par.paso_mm * float(np.sum(saltos)) / paso
        est.append(dict(p=(p[0] + rx, p[1] + ry), saltos=saltos, esp=paso, W=w,
                        puntos=[(q[0] + rx, q[1] + ry) for q in puntos]))
    if len(est) < par.min_estaciones:
        return ResultadoRG(False, "pocas_estaciones", n_estaciones=len(est), esqueleto=lab)
    med = np.median([q["W"] for q in est])
    cons = [q for q in est if abs(q["W"] - med) < par.tolerancia_rel * med]
    if len(cons) < par.min_estaciones or len(cons) < par.fraccion_consenso * len(est):
        return ResultadoRG(False, "sin_consenso", n_estaciones=len(est), esqueleto=lab)
    Ws = np.array([q["W"] for q in cons])
    return ResultadoRG(True, "", float(np.median(Ws)), float(Ws.std()), cons, len(est), lab)


def dibujar(imagen, res: ResultadoRG, par: ParametrosRG | None = None, max_estaciones=6):
    """Copia anotada a la resolución de trabajo: esqueletos de las líneas y saltos de las estaciones."""
    par = par or ParametrosRG()
    h0, w0 = imagen.shape[:2]
    v = cv2.resize(imagen, (par.ancho_trabajo, round(h0 * par.ancho_trabajo / w0)), interpolation=cv2.INTER_AREA)
    H, W = v.shape[:2]
    rx, ry = par.recorte[:2]
    if res.esqueleto is not None:
        ys, xs = np.nonzero(res.esqueleto)
        v[ys + ry, xs + rx] = (255, 255, 0)
    cv2.circle(v, (int(par.boquilla[0] * W), int(par.boquilla[1] * H)), 6, (255, 0, 255), 2)
    for e in res.estaciones[:max_estaciones]:
        P = e["puntos"]
        for a, b in zip(P[:-1], P[1:]):
            cv2.line(v, a, b, (0, 255, 0), 1)
        for j, q in enumerate(P):
            cv2.circle(v, q, 2, (255, 0, 255) if j in (0, len(P) - 1) else (0, 0, 255), -1)
    txt = (f"W = {res.ancho_mm:.1f} mm  (+-{res.desviacion_mm:.1f}, {len(res.estaciones)} est.)"
           if res.valido else f"rechazado: {res.motivo}")
    cv2.rectangle(v, (0, 0), (W, 36), (0, 0, 0), -1)
    cv2.putText(v, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if res.valido else (0, 0, 255), 2)
    return v
