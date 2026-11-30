"""Ancho del cordón por las estrías de su cara superior (vista oblicua, sin calibrar).

La boquilla de la BOD2 deja en la cara de arriba del cordón ``n_surcos`` ranuras
longitudinales separadas ``paso_mm`` (4 ranuras a 10 mm en un cordón de 50 mm).
En una zona pequeña de la imagen la perspectiva escala igual las ranuras y el
cordón, así que la separación entre ranuras es una regla local:

    W = paso_mm * d_bordes / p

con ``d_bordes`` la distancia en píxeles entre los dos bordes de la cara superior y
``p`` la separación media en píxeles de las ranuras interiores, ambas medidas en
el mismo perfil perpendicular al cordón.

Cadena por fotograma:

1. Reducción a ``ancho_trabajo`` px; se descartan las franjas negras (grabación de
   pantalla) y el texto de la cámara.
2. Mapa de "estriado": valles (líneas oscuras) con el mayor valor propio de la
   hessiana, y coherencia del tensor de estructura de ese mapa. La dirección
   propia del tensor da la normal a las ranuras, es decir, la dirección
   transversal del cordón.
3. Estaciones: puntos de una malla dentro de un anillo alrededor del punto de
   depósito (punta de la boquilla) con estriado alto. En cada una se toma una
   franja orientada con la normal y se promedia a lo largo del cordón.
4. Validación por estación: las dos mitades de la franja deben dar el mismo
   perfil (correlación >= 0.6); el perfil debe tener exactamente
   ``n_surcos`` ranuras regulares más un borde a cada lado; la separación debe
   caer en ``esp_px``.
5. Consenso: al menos ``min_estaciones`` estaciones que coincidan entre sí dentro
   de ``tolerancia_rel``; se informa la mediana. Si no, el fotograma se rechaza:
   un fotograma rechazado es preferible a una medida falsa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .perspectiva import ancho_proyectivo


@dataclass
class ParametrosEstrias:
    paso_mm: float = 10.0
    n_surcos: int = 4
    ancho_trabajo: int = 960
    # punto de depósito (punta de la boquilla) como fracción del ancho y del alto del fotograma
    boquilla: tuple = (0.182, 0.639)
    # anillo de búsqueda, en px de la imagen de trabajo
    radio_min: float = 35.0
    radio_max: float = 140.0
    malla_px: int = 12
    umbral_estriado: float = 0.35
    esp_px: tuple = (5.0, 16.0)
    semiancho_perfil: int = 80
    semilargo_perfil: int = 12
    min_correlacion: float = 0.6
    min_estaciones: int = 4
    tolerancia_rel: float = 0.10
    fraccion_consenso: float = 0.6
    # zona del texto de la cámara (fracciones: x0, y0, x1, y1) que se ignora
    zona_texto: tuple = (0.0, 0.76, 0.30, 1.0)
    sigma_valle: float = 1.6
    # --- mejoras (pónganse en False / None para el comportamiento original)
    # calcular el mapa de estriado solo en un recorte alrededor de la boquilla
    recorte: bool = True
    # descartar estaciones cuya dirección difiere de la de sus vecinas más que esto (grados)
    max_dif_direccion: float | None = 12.0
    radio_vecinas: float = 30.0
    # descartar estaciones donde la dirección gira más que esto a lo largo de la franja (grados)
    max_giro: float | None = 15.0
    # promediar la franja siguiendo la curva del cordón en vez de una recta
    # (mejora a PerfilNet; al método clásico le quita cobertura, así que por defecto no)
    franja_curva: bool = False
    # ancho con homografía de la recta (perspectiva.py) en vez de la regla afín; apagado
    perspectiva: bool = False


@dataclass
class Estacion:
    punto: tuple
    normal: np.ndarray
    lineas: list  # posiciones (px a lo largo de la normal): borde, ranuras, borde
    esp_px: float
    ancho_mm: float


@dataclass
class ResultadoEstrias:
    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    desviacion_mm: float = float("nan")
    esp_px: float = float("nan")
    estaciones: list = field(default_factory=list)  # las del consenso
    n_estaciones: int = 0  # todas las válidas
    escala: float = 1.0  # px de trabajo por px original


# ---------------------------------------------------------------- utilidades
def _franjas_utiles(g):
    filas = np.where(g.mean(1) > 15)[0]
    m = np.zeros(g.shape, bool)
    if len(filas) < 20:
        return m
    m[filas[0] + 4: filas[-1] - 4, :] = True
    return m


def _valles(g, s):
    gs = cv2.GaussianBlur(g, (0, 0), s)
    dxx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3)
    l1 = (dxx + dyy + np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)) / 2
    return np.maximum(l1, 0)


def _tensor(f, s_grad=1.0, s_int=7.0):
    fs = cv2.GaussianBlur(f, (0, 0), s_grad)
    gx = cv2.Sobel(fs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fs, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = [cv2.GaussianBlur(a, (0, 0), s_int) for a in (gx * gx, gx * gy, gy * gy)]
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = d / (jxx + jyy + 1e-6)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # dirección del gradiente: normal a las ranuras
    return coh, ang


def mapa_estriado(g, util, par: ParametrosEstrias):
    """Devuelve (estriado en [0, 1], ángulo de la normal a las ranuras)."""
    R = _valles(g, par.sigma_valle)
    if util.any():
        R = R / (np.percentile(R[util], 99) + 1e-6)
    R = np.clip(R, 0, 1)
    coh, ang = _tensor(R)
    dens = cv2.GaussianBlur(R, (0, 0), 7)
    m = coh * np.clip(dens / 0.25, 0, 1)
    m[~util] = 0
    return m, ang


def _franja(g, p, nrm, semiancho, semilargo):
    t = np.array([-nrm[1], nrm[0]])
    us = np.arange(-semiancho, semiancho + 1)
    vs = np.arange(-semilargo, semilargo + 1)
    U, V = np.meshgrid(us, vs)
    X = (p[0] + U * nrm[0] + V * t[0]).astype(np.float32)
    Y = (p[1] + U * nrm[1] + V * t[1]).astype(np.float32)
    return us, cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def _suave(z, s):
    return cv2.GaussianBlur(np.asarray(z, np.float32).reshape(1, -1), (0, 0), s).ravel()


def _minimos(d, umbral):
    return [i for i in range(2, len(d) - 2)
            if d[i] >= d[i - 1] and d[i] > d[i + 1] and d[i] >= d[i - 2] and d[i] > d[i + 2] and d[i] > umbral]


def _ranuras(perfil):
    p = _suave(perfil, 1.0)
    d = _suave(p, 8.0) - p  # positivo en las líneas oscuras
    idx = _minimos(d, 0.0)
    if not idx:
        return [], [], d
    umbral = max(2.0, 0.35 * max(d[i] for i in idx))
    fuertes = []
    for i in (i for i in idx if d[i] > umbral):
        if fuertes and i - fuertes[-1] < 5:
            if d[i] > d[fuertes[-1]]:
                fuertes[-1] = i
        else:
            fuertes.append(i)
    return fuertes, _minimos(d, 1.0), d


def _subpixel(d, i):
    """Vértice de la parábola por (i-1, i, i+1): posición subpíxel de la línea."""
    a, b, c = d[i - 1], d[i], d[i + 1]
    den = a - 2 * b + c
    return float(i) if den >= 0 else i + 0.5 * (a - c) / den


def _grupo_regular(idx, cv_max=0.25):
    mejor = []
    for a in range(len(idx)):
        for b in range(a + 2, len(idx)):
            sp = np.diff(idx[a:b + 1])
            if sp.std() / sp.mean() < cv_max and b - a + 1 > len(mejor):
                mejor = idx[a:b + 1]
    return list(mejor)


def ancho_de_perfil(perfil, par: ParametrosEstrias):
    """(ancho_mm, índices de las líneas, separación px) o None."""
    fuertes, debiles, d = _ranuras(perfil)
    lin = _grupo_regular(fuertes)
    if len(lin) < par.n_surcos:
        return None
    p = float(np.median(np.diff(lin)))
    for lado in (-1, 1):  # extender con bordes, aunque sean valles débiles
        while len(lin) <= par.n_surcos + 2:
            fin = lin[-1] if lado > 0 else lin[0]
            cand = [i for i in debiles if 0.4 * p <= lado * (i - fin) <= 2.5 * p]
            if not cand:
                break
            c = min(cand, key=lambda i: abs(i - fin))
            lin.append(c) if lado > 0 else lin.insert(0, c)
    if len(lin) != par.n_surcos + 2:
        return None
    lin = [_subpixel(d, i) for i in lin]
    sp = np.diff(lin[1:-1])
    if sp.std() / sp.mean() > 0.2:
        return None
    p = float(sp.mean())
    if not (par.esp_px[0] <= p <= par.esp_px[1]):
        return None
    if par.perspectiva:
        w = ancho_proyectivo(lin, par.paso_mm)
        return None if w is None else (w, lin, p)
    return par.paso_mm * (lin[-1] - lin[0]) / p, lin, p


def _franja_curva(g, p, ang, origen, semiancho, semilargo):
    """Como ``_franja``, pero la línea central sigue la tangente local del cordón paso a paso
    y en cada punto se corta con su propia normal: en una curva el promedio no mezcla
    secciones oblicuas. ``ang`` es el mapa de ángulos de la normal; ``origen`` su esquina."""
    H, W = ang.shape
    ox, oy = origen

    def normal_en(x, y):
        i = min(max(int(round(y - oy)), 0), H - 1)
        j = min(max(int(round(x - ox)), 0), W - 1)
        a = float(ang[i, j])
        return math.cos(a), math.sin(a)

    n0 = normal_en(*p)
    centros, normales = [(float(p[0]), float(p[1]))], [n0]
    for lado in (1, -1):
        x, y = float(p[0]), float(p[1])
        nx, ny = n0
        for _ in range(semilargo):
            x, y = x - ny * lado, y + nx * lado  # un px a lo largo de la tangente
            mx, my = normal_en(x, y)
            if mx * nx + my * ny < 0:  # mantener el sentido
                mx, my = -mx, -my
            nx, ny = mx, my
            if lado > 0:
                centros.append((x, y)); normales.append((nx, ny))
            else:
                centros.insert(0, (x, y)); normales.insert(0, (nx, ny))
    C = np.array(centros)[:, None, :]
    N = np.array(normales)[:, None, :]
    us = np.arange(-semiancho, semiancho + 1)
    P = C + us[None, :, None] * N
    s = cv2.remap(g, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    giro = float(np.degrees(np.arccos(np.clip(abs(N[0, 0] @ N[-1, 0]), 0, 1))))
    return us, s, giro


def _dif_angular(a, b):
    """Diferencia entre direcciones sin sentido (módulo 180°), en grados."""
    d = np.abs((np.asarray(a) - np.asarray(b) + np.pi / 2) % np.pi - np.pi / 2)
    return np.degrees(d)


def estaciones_candidatas(imagen, par: ParametrosEstrias, max_estaciones=None):
    """Parte común a estrías y a PerfilNet: reduce la imagen, calcula el mapa de estriado
    (solo en un recorte alrededor de la boquilla si ``par.recorte``), elige las estaciones
    del anillo y descarta las de curvas y esquinas.

    Devuelve (motivo, escala, gris, lista de (punto, normal, us, franja 2D)), ordenadas
    de la más cercana a la boquilla a la más lejana; ``motivo`` es "" si hay estaciones.
    """
    h0, w0 = imagen.shape[:2]
    esc = par.ancho_trabajo / w0 if par.ancho_trabajo else 1.0
    if esc != 1.0:
        imagen = cv2.resize(imagen, (round(w0 * esc), round(h0 * esc)), interpolation=cv2.INTER_AREA)
    g = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    H, W = g.shape
    util = _franjas_utiles(g)
    x0, y0, x1, y1 = par.zona_texto
    util[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = False
    if not util.any():
        return "sin_imagen", esc, g, []
    cx, cy = par.boquilla[0] * W, par.boquilla[1] * H
    if par.recorte:
        marg = par.radio_max + par.semiancho_perfil + 24
        rx0, ry0 = int(max(cx - marg, 0)), int(max(cy - marg, 0))
        rx1, ry1 = int(min(cx + marg, W)), int(min(cy + marg, H))
    else:
        rx0, ry0, rx1, ry1 = 0, 0, W, H
    if not util[ry0:ry1, rx0:rx1].any():
        return "sin_imagen", esc, g, []
    m, ang = mapa_estriado(g[ry0:ry1, rx0:rx1], util[ry0:ry1, rx0:rx1], par)
    ys, xs = np.mgrid[0:H:par.malla_px, 0:W:par.malla_px]
    dentro = (xs >= rx0) & (xs < rx1) & (ys >= ry0) & (ys < ry1)
    r = np.hypot(xs - cx, ys - cy)
    sel = dentro & (r > par.radio_min) & (r < par.radio_max)
    sel[sel] = m[ys[sel] - ry0, xs[sel] - rx0] > par.umbral_estriado
    if not sel.any():
        return "sin_estrias", esc, g, []
    px, py = xs[sel], ys[sel]
    angs = ang[py - ry0, px - rx0]
    rr = r[sel]
    keep = np.ones(len(px), bool)
    if par.max_dif_direccion is not None and len(px) > 1:
        # la dirección media de las vecinas (ángulos dobles para que 0° y 180° sean iguales)
        d2 = (px[:, None] - px[None, :]) ** 2 + (py[:, None] - py[None, :]) ** 2
        vec = (d2 > 0) & (d2 <= par.radio_vecinas ** 2)
        c2, s2 = np.cos(2 * angs), np.sin(2 * angs)
        for i in range(len(px)):
            if vec[i].any():
                media = 0.5 * np.arctan2(s2[vec[i]].sum(), c2[vec[i]].sum())
                keep[i] = _dif_angular(angs[i], media) <= par.max_dif_direccion
    out = []
    for i in np.argsort(rr):
        if not keep[i]:
            continue
        x, y, a = int(px[i]), int(py[i]), angs[i]
        nrm = np.array([np.cos(a), np.sin(a)])
        if par.franja_curva:
            us, s, giro = _franja_curva(g, (x, y), ang, (rx0, ry0), par.semiancho_perfil, par.semilargo_perfil)
            if par.max_giro is not None and giro > par.max_giro:
                continue
        else:
            us, s = _franja(g, (x, y), nrm, par.semiancho_perfil, par.semilargo_perfil)
        if np.isnan(s).any():
            continue
        out.append(((x, y), nrm, us, s))
        if max_estaciones and len(out) >= max_estaciones:
            break
    return ("" if out else "sin_estrias"), esc, g, out


# ------------------------------------------------------------------ medición
def medir_fotograma(imagen, par: ParametrosEstrias | None = None) -> ResultadoEstrias:
    par = par or ParametrosEstrias()
    motivo, esc, g, cands = estaciones_candidatas(imagen, par)
    if motivo:
        return ResultadoEstrias(False, motivo, escala=esc)
    est = []
    for (x, y), nrm, us, s in cands:
        h = s.shape[0] // 2
        a1 = s[:h].mean(0); a1 = a1 - _suave(a1, 8)
        a2 = s[h + 1:].mean(0); a2 = a2 - _suave(a2, 8)
        if (a1 * a2).sum() / np.sqrt((a1 * a1).sum() * (a2 * a2).sum() + 1e-9) < par.min_correlacion:
            continue
        res = ancho_de_perfil(s.mean(0), par)
        if res is None:
            continue
        w_mm, lin, p = res
        est.append(Estacion((int(x), int(y)), nrm, [float(us[0] + i) for i in lin], p, float(w_mm)))
    if len(est) < par.min_estaciones:
        return ResultadoEstrias(False, "pocas_estaciones", n_estaciones=len(est), escala=esc)
    med = np.median([e.ancho_mm for e in est])
    cons = [e for e in est if abs(e.ancho_mm - med) < par.tolerancia_rel * med]
    if len(cons) < par.min_estaciones or len(cons) < par.fraccion_consenso * len(est):
        return ResultadoEstrias(False, "sin_consenso", n_estaciones=len(est), escala=esc)
    anchos = np.array([e.ancho_mm for e in cons])
    return ResultadoEstrias(True, "", float(np.median(anchos)), float(anchos.std()),
                            float(np.median([e.esp_px for e in cons])), cons, len(est), esc)


def dibujar(imagen, res: ResultadoEstrias, par: ParametrosEstrias | None = None, max_estaciones=6):
    """Copia anotada a la resolución de trabajo."""
    par = par or ParametrosEstrias()
    h0, w0 = imagen.shape[:2]
    v = cv2.resize(imagen, (round(w0 * res.escala), round(h0 * res.escala)), interpolation=cv2.INTER_AREA)
    H, W = v.shape[:2]
    cv2.circle(v, (int(par.boquilla[0] * W), int(par.boquilla[1] * H)), 6, (255, 0, 255), 2)
    for e in res.estaciones[:max_estaciones]:
        x, y = e.punto
        P = lambda u: (int(round(x + u * e.normal[0])), int(round(y + u * e.normal[1])))
        cv2.line(v, P(e.lineas[0]), P(e.lineas[-1]), (0, 255, 0), 2)
        for j, u in enumerate(e.lineas):
            cv2.circle(v, P(u), 3, (255, 0, 255) if j in (0, len(e.lineas) - 1) else (0, 0, 255), -1)
    txt = (f"W = {res.ancho_mm:.1f} mm  (+-{res.desviacion_mm:.1f}, {len(res.estaciones)} est.)"
           if res.valido else f"rechazado: {res.motivo}")
    cv2.rectangle(v, (0, 0), (W, 36), (0, 0, 0), -1)
    cv2.putText(v, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if res.valido else (0, 0, 255), 2)
    return v
