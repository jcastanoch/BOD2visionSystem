"""Método de rasgado: ancho del cordón leído en las ranuras de su cara superior.

La boquilla de la BOD2 deja en la cara de arriba del cordón ``n_surcos`` ranuras
longitudinales separadas ``paso_mm`` (4 ranuras a 10 mm en un cordón de 50 mm). A ese
dibujo de líneas paralelas lo llamamos **rasgado**. En una zona pequeña de la imagen la
perspectiva escala igual las ranuras y el cordón, así que la separación entre ranuras
es una regla local:

    W = paso_mm * d_bordes / p

con ``d_bordes`` la distancia en píxeles entre los dos bordes de la cara superior y
``p`` la separación media en píxeles de las ranuras interiores, ambas medidas en el
mismo perfil perpendicular al cordón. No hace falta calibrar la cámara.

Etapas por fotograma (cada una deja una imagen si se pide el diagnóstico; ver
:mod:`argos_vision.visual`):

1. **Entrada.** Reducción a ``ancho_trabajo`` px; se marcan como inútiles las franjas
   negras (grabación de pantalla) y el texto de la cámara.
2. **Valles.** Recorte alrededor de la boquilla. Las líneas oscuras se realzan con el
   mayor valor propio de la matriz hessiana.
3. **Dirección.** El tensor de estructura del mapa de valles da, en cada píxel, la
   dirección normal a las ranuras (la dirección transversal del cordón) y la
   coherencia (qué tan paralelas son las líneas de alrededor).
4. **Mapa de rasgado.** Coherencia por densidad de valles: alto donde hay líneas
   paralelas.
5. **Estaciones.** Puntos de una malla dentro de un anillo alrededor del punto de
   depósito con rasgado alto y una dirección que concuerda con la de sus vecinas. En
   cada una se toma una franja orientada con la normal y se promedia a lo largo del
   cordón: es el perfil transversal.
6. **Lectura del perfil.** Las dos mitades de la franja deben dar el mismo perfil
   (correlación >= 0.6); el perfil debe tener exactamente ``n_surcos`` ranuras
   regulares más un borde a cada lado, y la separación debe caer en ``esp_px``.
   (En PerfilNet esta etapa la hace la red; ver :mod:`argos_vision.perfilnet`.)
7. **Consenso.** Al menos ``min_estaciones`` estaciones que coincidan entre sí dentro de
   ``tolerancia_rel``; se informa la mediana. Si no, el fotograma se rechaza: un
   fotograma rechazado es preferible a una medida falsa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# Motivos de rechazo, con su explicación para los letreros y los resúmenes.
MOTIVOS = {
    "sin_imagen": "imagen negra o sin zona útil",
    "sin_rasgado": "no hay rasgado (ranuras paralelas) cerca de la boquilla",
    "pocas_estaciones": "pocas estaciones con una lectura válida",
    "sin_consenso": "las estaciones no coinciden entre sí",
}

# Estado de cada punto de la malla en la etapa 5 (para el diagnóstico).
MALLA_BAJO_UMBRAL, MALLA_DIRECCION, MALLA_GIRO, MALLA_BORDE, MALLA_ESTACION = range(5)


@dataclass
class ParametrosRasgado:
    paso_mm: float = 10.0
    n_surcos: int = 4
    ancho_trabajo: int = 960
    # punto de depósito (punta de la boquilla) como fracción del ancho y del alto del fotograma
    boquilla: tuple = (0.182, 0.639)
    # anillo de búsqueda, en px de la imagen de trabajo
    radio_min: float = 35.0
    radio_max: float = 140.0
    malla_px: int = 12
    umbral_rasgado: float = 0.35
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
    # calcular el mapa solo en un recorte alrededor de la boquilla (2.4 veces más rápido)
    recorte: bool = True
    # descartar estaciones cuya dirección difiere de la de sus vecinas más que esto (grados)
    max_dif_direccion: float | None = 12.0
    radio_vecinas: float = 30.0
    # descartar estaciones donde la dirección gira más que esto a lo largo de la franja (grados)
    max_giro: float | None = 15.0
    # promediar la franja siguiendo la curva del cordón en vez de una recta
    # (mejora a PerfilNet; al método de rasgado le quita cobertura, así que por defecto no)
    franja_curva: bool = False


@dataclass
class Estacion:
    punto: tuple
    normal: np.ndarray
    lineas: list  # posiciones (px a lo largo de la normal): borde, ranuras, borde
    esp_px: float
    ancho_mm: float
    confianza: float = float("nan")  # solo PerfilNet


@dataclass
class Resultado:
    """Medida de un fotograma (la misma clase para rasgado y PerfilNet)."""
    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    desviacion_mm: float = float("nan")
    esp_px: float = float("nan")
    estaciones: list = field(default_factory=list)  # las del consenso
    n_estaciones: int = 0  # todas las que dieron una lectura válida
    escala: float = 1.0  # px de trabajo por px original
    metodo: str = "rasgado"


# ---------------------------------------------------------------- utilidades
def _franjas_utiles(g):
    """Filas con imagen (sin las franjas negras de una grabación de pantalla)."""
    filas = np.where(g.mean(1) > 15)[0]
    m = np.zeros(g.shape, bool)
    if len(filas) < 20:
        return m
    m[filas[0] + 4: filas[-1] - 4, :] = True
    return m


def _valles(g, s):
    """Mayor valor propio de la hessiana: positivo y grande en las líneas oscuras."""
    gs = cv2.GaussianBlur(g, (0, 0), s)
    dxx = cv2.Sobel(gs, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(gs, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(gs, cv2.CV_32F, 1, 1, ksize=3)
    l1 = (dxx + dyy + np.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2)) / 2
    return np.maximum(l1, 0)


def _tensor(f, s_grad=1.0, s_int=7.0):
    """Coherencia y ángulo de la normal a las líneas, del tensor de estructura de ``f``."""
    fs = cv2.GaussianBlur(f, (0, 0), s_grad)
    gx = cv2.Sobel(fs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fs, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = [cv2.GaussianBlur(a, (0, 0), s_int) for a in (gx * gx, gx * gy, gy * gy)]
    d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = d / (jxx + jyy + 1e-6)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # dirección del gradiente: normal a las ranuras
    return coh, ang


def mapa_rasgado(g, util, par: ParametrosRasgado, diag: dict | None = None):
    """Devuelve (rasgado en [0, 1], ángulo de la normal a las ranuras).

    Con ``diag`` guarda también los mapas intermedios (``valles``, ``coherencia``).
    """
    R = _valles(g, par.sigma_valle)
    if util.any():
        R = R / (np.percentile(R[util], 99) + 1e-6)
    R = np.clip(R, 0, 1)
    coh, ang = _tensor(R)
    dens = cv2.GaussianBlur(R, (0, 0), 7)
    m = coh * np.clip(dens / 0.25, 0, 1)
    m[~util] = 0
    if diag is not None:
        diag.update(valles=R, coherencia=coh)
    return m, ang


def _franja(g, p, nrm, semiancho, semilargo):
    t = np.array([-nrm[1], nrm[0]])
    us = np.arange(-semiancho, semiancho + 1)
    vs = np.arange(-semilargo, semilargo + 1)
    U, V = np.meshgrid(us, vs)
    X = (p[0] + U * nrm[0] + V * t[0]).astype(np.float32)
    Y = (p[1] + U * nrm[1] + V * t[1]).astype(np.float32)
    return us, cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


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
                centros.append((x, y))
                normales.append((nx, ny))
            else:
                centros.insert(0, (x, y))
                normales.insert(0, (nx, ny))
    C = np.array(centros)[:, None, :]
    N = np.array(normales)[:, None, :]
    us = np.arange(-semiancho, semiancho + 1)
    P = C + us[None, :, None] * N
    s = cv2.remap(g, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    giro = float(np.degrees(np.arccos(np.clip(abs(N[0, 0] @ N[-1, 0]), 0, 1))))
    return us, s, giro


def _suave(z, s):
    return cv2.GaussianBlur(np.asarray(z, np.float32).reshape(1, -1), (0, 0), s).ravel()


def _dif_angular(a, b):
    """Diferencia entre direcciones sin sentido (módulo 180°), en grados."""
    d = np.abs((np.asarray(a) - np.asarray(b) + np.pi / 2) % np.pi - np.pi / 2)
    return np.degrees(d)


def _subpixel(d, i):
    """Vértice de la parábola por (i-1, i, i+1): posición subpíxel de la línea."""
    a, b, c = d[i - 1], d[i], d[i + 1]
    den = a - 2 * b + c
    return float(i) if den >= 0 else i + 0.5 * (a - c) / den


# ---------------------------------------------------------- etapas 1 a 5: estaciones
def preparar(imagen, par: ParametrosRasgado):
    """Etapa 1: imagen de trabajo en gris, escala y máscara de la zona útil."""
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
    return g, esc, util


def estaciones_candidatas(imagen, par: ParametrosRasgado, max_estaciones=None, diag: dict | None = None):
    """Etapas 1 a 5, comunes a rasgado y PerfilNet.

    Reduce la imagen, calcula el mapa de rasgado (solo en un recorte alrededor de la
    boquilla si ``par.recorte``), elige las estaciones del anillo y descarta las de
    curvas y esquinas.

    Devuelve ``(motivo, escala, gris, estaciones)``; cada estación es
    ``(punto, normal, us, franja 2D)``, ordenadas de la más cercana a la boquilla a la
    más lejana, y ``motivo`` es "" si hay estaciones. Con ``diag`` (un diccionario)
    guarda todo lo necesario para dibujar las etapas.
    """
    g, esc, util = preparar(imagen, par)
    H, W = g.shape
    cx, cy = par.boquilla[0] * W, par.boquilla[1] * H
    if par.recorte:
        marg = par.radio_max + par.semiancho_perfil + 24
        rx0, ry0 = int(max(cx - marg, 0)), int(max(cy - marg, 0))
        rx1, ry1 = int(min(cx + marg, W)), int(min(cy + marg, H))
    else:
        rx0, ry0, rx1, ry1 = 0, 0, W, H
    if diag is not None:
        diag.update(gris=g, util=util, escala=esc, boquilla=(cx, cy), recorte=(rx0, ry0, rx1, ry1),
                    radios=(par.radio_min, par.radio_max), umbral=par.umbral_rasgado)
    if not util.any() or not util[ry0:ry1, rx0:rx1].any():
        return "sin_imagen", esc, g, []
    m, ang = mapa_rasgado(g[ry0:ry1, rx0:rx1], util[ry0:ry1, rx0:rx1], par, diag)
    ys, xs = np.mgrid[0:H:par.malla_px, 0:W:par.malla_px]
    dentro = (xs >= rx0) & (xs < rx1) & (ys >= ry0) & (ys < ry1)
    r = np.hypot(xs - cx, ys - cy)
    anillo = dentro & (r > par.radio_min) & (r < par.radio_max)
    sel = anillo.copy()
    sel[sel] = m[ys[sel] - ry0, xs[sel] - rx0] > par.umbral_rasgado
    if diag is not None:
        diag.update(mapa=m, angulo=ang)
        estado = {(int(x), int(y)): MALLA_BAJO_UMBRAL for x, y in zip(xs[anillo & ~sel], ys[anillo & ~sel])}
        diag["malla"] = estado
    if not sel.any():
        return "sin_rasgado", esc, g, []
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
        x, y, a = int(px[i]), int(py[i]), angs[i]
        if not keep[i]:
            if diag is not None:
                diag["malla"][(x, y)] = MALLA_DIRECCION
            continue
        if max_estaciones and len(out) >= max_estaciones:
            continue
        nrm = np.array([np.cos(a), np.sin(a)])
        if par.franja_curva:
            us, s, giro = _franja_curva(g, (x, y), ang, (rx0, ry0), par.semiancho_perfil, par.semilargo_perfil)
            if par.max_giro is not None and giro > par.max_giro:
                if diag is not None:
                    diag["malla"][(x, y)] = MALLA_GIRO
                continue
        else:
            us, s = _franja(g, (x, y), nrm, par.semiancho_perfil, par.semilargo_perfil)
        if np.isnan(s).any():
            if diag is not None:
                diag["malla"][(x, y)] = MALLA_BORDE
            continue
        if diag is not None:
            diag["malla"][(x, y)] = MALLA_ESTACION
        out.append(((x, y), nrm, us, s))
    return ("" if out else "sin_rasgado"), esc, g, out


# ---------------------------------------------------------- etapa 6: lectura del perfil
def _minimos(d, umbral):
    return [i for i in range(2, len(d) - 2)
            if d[i] >= d[i - 1] and d[i] > d[i + 1] and d[i] >= d[i - 2] and d[i] > d[i + 2] and d[i] > umbral]


def _ranuras(perfil):
    """Valles fuertes y débiles del perfil, y la señal de valles ``d`` (positiva en lo oscuro)."""
    p = _suave(perfil, 1.0)
    d = _suave(p, 8.0) - p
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


def _grupo_regular(idx, cv_max=0.25):
    mejor = []
    for a in range(len(idx)):
        for b in range(a + 2, len(idx)):
            sp = np.diff(idx[a:b + 1])
            if sp.std() / sp.mean() < cv_max and b - a + 1 > len(mejor):
                mejor = idx[a:b + 1]
    return list(mejor)


@dataclass
class Lectura:
    """Lectura de un perfil: ``ancho_mm``, ``lineas`` (índices subpíxel) y ``esp_px``, o el motivo
    del rechazo. ``senal`` es la señal de valles (para dibujar)."""
    ancho_mm: float | None
    lineas: list
    esp_px: float
    motivo: str
    senal: np.ndarray


def leer_perfil(perfil, par: ParametrosRasgado) -> Lectura:
    """Etapa 6 del método de rasgado: exactamente ``n_surcos`` ranuras regulares y un borde a cada lado."""
    fuertes, debiles, d = _ranuras(perfil)
    lin = _grupo_regular(fuertes)
    if len(lin) < par.n_surcos:
        return Lectura(None, lin, float("nan"), "pocas ranuras regulares", d)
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
        return Lectura(None, lin, p, f"{len(lin)} líneas (se esperan {par.n_surcos + 2})", d)
    lin = [_subpixel(d, i) for i in lin]
    sp = np.diff(lin[1:-1])
    if sp.std() / sp.mean() > 0.2:
        return Lectura(None, lin, float(sp.mean()), "ranuras irregulares", d)
    p = float(sp.mean())
    if not (par.esp_px[0] <= p <= par.esp_px[1]):
        return Lectura(None, lin, p, f"paso {p:.1f} px fuera de rango", d)
    return Lectura(par.paso_mm * (lin[-1] - lin[0]) / p, lin, p, "", d)


def ancho_de_perfil(perfil, par: ParametrosRasgado):
    """(ancho_mm, índices de las líneas, separación px) o None."""
    lec = leer_perfil(perfil, par)
    return None if lec.ancho_mm is None else (lec.ancho_mm, lec.lineas, lec.esp_px)


def correlacion_mitades(franja):
    """Correlación entre los perfiles de las dos mitades de la franja (sin la tendencia lenta)."""
    h = franja.shape[0] // 2
    a1 = franja[:h].mean(0)
    a1 = a1 - _suave(a1, 8)
    a2 = franja[h + 1:].mean(0)
    a2 = a2 - _suave(a2, 8)
    return float((a1 * a2).sum() / np.sqrt((a1 * a1).sum() * (a2 * a2).sum() + 1e-9))


# ---------------------------------------------------------- etapa 7: consenso
def consenso(est, par: ParametrosRasgado, esc: float, metodo: str, diag: dict | None = None) -> Resultado:
    """Mediana de las estaciones que coinciden entre sí; rechazo si no hay suficientes."""
    anchos = [e.ancho_mm for e in est]
    med = float(np.median(anchos)) if est else float("nan")
    if diag is not None:
        diag.update(anchos=anchos, mediana=med, tolerancia_rel=par.tolerancia_rel,
                    min_estaciones=par.min_estaciones)
    if len(est) < par.min_estaciones:
        return Resultado(False, "pocas_estaciones", n_estaciones=len(est), escala=esc, metodo=metodo)
    cons = [e for e in est if abs(e.ancho_mm - med) < par.tolerancia_rel * med]
    if len(cons) < par.min_estaciones or len(cons) < par.fraccion_consenso * len(est):
        return Resultado(False, "sin_consenso", n_estaciones=len(est), escala=esc, metodo=metodo)
    w = np.array([e.ancho_mm for e in cons])
    return Resultado(True, "", float(np.median(w)), float(w.std()), float(np.median([e.esp_px for e in cons])),
                     cons, len(est), esc, metodo)


def medir_fotograma(imagen, par: ParametrosRasgado | None = None, diag: dict | None = None) -> Resultado:
    """Mide un fotograma con el método de rasgado (etapas 1 a 7)."""
    par = par or ParametrosRasgado()
    motivo, esc, g, cands = estaciones_candidatas(imagen, par, diag=diag)
    if motivo:
        return Resultado(False, motivo, escala=esc, metodo="rasgado")
    est, lecturas = [], []
    for (x, y), nrm, us, s in cands:
        corr = correlacion_mitades(s)
        perfil = s.mean(0)
        if corr < par.min_correlacion:
            lec = Lectura(None, [], float("nan"), f"mitades distintas (r = {corr:.2f})", _ranuras(perfil)[2])
        else:
            lec = leer_perfil(perfil, par)
        lecturas.append(dict(punto=(x, y), normal=nrm, us=us, perfil=perfil, lectura=lec))
        if lec.ancho_mm is None:
            continue
        est.append(Estacion((int(x), int(y)), nrm, [float(us[0] + i) for i in lec.lineas], lec.esp_px,
                            float(lec.ancho_mm)))
    if diag is not None:
        diag["lecturas"] = lecturas
    return consenso(est, par, esc, "rasgado", diag)
