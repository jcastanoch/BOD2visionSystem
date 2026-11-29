"""PerfilNet: red convolucional 1D muy pequeña que lee perfiles transversales del cordón.

Pensada para una Raspberry Pi con poca memoria: solo necesita NumPy y OpenCV (no hay
PyTorch ni TensorFlow ni en el entrenamiento ni en la inferencia). El modelo entero
tiene 5363 parámetros (≈ 21 kB en float32).

Qué hace y qué no
-----------------
La parte geométrica sigue siendo clásica y barata: el mapa de estriado y la dirección
normal a las ranuras (tensor de estructura) de ``argos_vision/estrias.py`` dan las
estaciones y la dirección del perfil. Lo frágil del método clásico es leer cada perfil
(encontrar exactamente 4 ranuras regulares y un borde a cada lado con umbrales fijos);
eso es lo que hace la red. Para cada muestra del perfil devuelve tres mapas:

* ``borde``: probabilidad de que ahí esté uno de los dos bordes de la cara superior;
* ``ranura``: probabilidad de que ahí haya una ranura;
* ``dentro``: probabilidad de estar sobre la cara superior del cordón.

El ancho sale igual que en el método clásico, con la separación entre ranuras como
regla local: ``W = paso_mm * d_bordes / p``.

Arquitectura (entrada: 1 × L, L = 161 muestras):

    conv k7  1→16  ReLU
    conv k5 16→16  ReLU  dilatación 2
    conv k5 16→16  ReLU  dilatación 4
    conv k5 16→16  ReLU  dilatación 8
    conv k5 16→16  ReLU  dilatación 16
    conv k1 16→3   (logits de borde, ranura, dentro)

Campo receptivo: 127 muestras, suficiente para ver un cordón entero (≈ 60-90 muestras)
y decidir qué valle es un borde y cuál una ranura.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .estrias import ParametrosEstrias, _franja, _franjas_utiles, _suave, es_recta, mapa_estriado
from .perspectiva import ancho_proyectivo

CAPAS = [  # (entrada, salida, núcleo, dilatación, relu)
    (1, 16, 7, 1, True),
    (16, 16, 5, 2, True),
    (16, 16, 5, 4, True),
    (16, 16, 5, 8, True),
    (16, 16, 5, 16, True),
    (16, 3, 1, 1, False),
]
CANALES = ("borde", "ranura", "dentro")


# ------------------------------------------------------------------ preparación
def normalizar(perfiles):
    """Quita la tendencia lenta y escala a varianza unitaria (invariante al brillo y al contraste)."""
    x = np.atleast_2d(np.asarray(perfiles, np.float32))
    x = x - cv2.GaussianBlur(x, (0, 0), sigmaX=12, sigmaY=0.01)
    return x / (x.std(1, keepdims=True) + 1e-3)


# ------------------------------------------------------------------ la red
def _im2col(x, k, d):
    B, C, L = x.shape
    pad = d * (k - 1) // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    cols = np.empty((B, L, C, k), np.float32)
    for j in range(k):
        cols[:, :, :, j] = xp[:, :, j * d:j * d + L].transpose(0, 2, 1)
    return cols.reshape(B, L, C * k)


def _col2im(dcols, C, L, k, d):
    B = dcols.shape[0]
    pad = d * (k - 1) // 2
    dc = dcols.reshape(B, L, C, k)
    dxp = np.zeros((B, C, L + 2 * pad), np.float32)
    for j in range(k):
        dxp[:, :, j * d:j * d + L] += dc[:, :, :, j].transpose(0, 2, 1)
    return dxp[:, :, pad:pad + L]


class PerfilNet:
    def __init__(self, pesos=None, semilla=0):
        if pesos is None:
            rng = np.random.default_rng(semilla)
            pesos = {}
            for i, (ci, co, k, _, _) in enumerate(CAPAS):
                pesos[f"W{i}"] = (rng.standard_normal((co, ci * k)) * np.sqrt(2.0 / (ci * k))).astype(np.float32)
                pesos[f"b{i}"] = np.zeros(co, np.float32)
        self.p = {k: np.asarray(v, np.float32) for k, v in pesos.items()}

    @property
    def n_parametros(self):
        return int(sum(v.size for v in self.p.values()))

    def adelante(self, x, guardar=False):
        """x: (B, L) perfiles normalizados → logits (B, 3, L)."""
        h = x[:, None, :].astype(np.float32)
        cache = []
        for i, (ci, co, k, d, relu) in enumerate(CAPAS):
            cols = _im2col(h, k, d)
            z = cols @ self.p[f"W{i}"].T + self.p[f"b{i}"]  # (B, L, co)
            if guardar:
                cache.append((cols, z, h.shape))
            if relu:
                z = np.maximum(z, 0)
            h = z.transpose(0, 2, 1)
        return (h, cache) if guardar else h

    def atras(self, dsal, cache):
        """Gradientes de los pesos dado dL/dlogits (B, 3, L)."""
        g = {}
        dh = dsal
        for i in reversed(range(len(CAPAS))):
            ci, co, k, d, relu = CAPAS[i]
            cols, z, forma = cache[i]
            dz = dh.transpose(0, 2, 1)
            if relu:
                dz = dz * (z > 0)
            B, L, _ = dz.shape
            dz2 = dz.reshape(B * L, co)
            g[f"W{i}"] = dz2.T @ cols.reshape(B * L, -1)
            g[f"b{i}"] = dz2.sum(0)
            if i:
                dh = _col2im((dz2 @ self.p[f"W{i}"]).reshape(B, L, -1), ci, forma[2], k, d)
        return g

    def predecir(self, perfiles):
        """Probabilidades (B, 3, L) para perfiles crudos (se normalizan aquí)."""
        return 1 / (1 + np.exp(-self.adelante(normalizar(perfiles))))

    def guardar(self, ruta, **meta):
        np.savez(ruta, **self.p, **{f"meta_{k}": v for k, v in meta.items()})

    @classmethod
    def cargar(cls, ruta):
        d = np.load(ruta)
        return cls({k: d[k] for k in d.files if not k.startswith("meta_")})


# ------------------------------------------------------------------ etiquetas y aumento de datos
def objetivos(lineas, L, sigma=1.5):
    """Mapas objetivo (B, 3, L) a partir de las posiciones [borde, ranuras..., borde] (NaN = negativo)."""
    B = len(lineas)
    t = np.arange(L, dtype=np.float32)
    Y = np.zeros((B, 3, L), np.float32)
    for i, lin in enumerate(lineas):
        if np.isnan(lin).any():
            continue
        for j, u in enumerate(lin):
            c = 0 if j in (0, len(lin) - 1) else 1
            Y[i, c] = np.maximum(Y[i, c], np.exp(-0.5 * ((t - u) / sigma) ** 2))
        Y[i, 2] = ((t >= lin[0]) & (t <= lin[-1])).astype(np.float32)
    return Y


def aumentar(perfiles, lineas, rng):
    """Escala, desplazamiento, inversión, ruido, desenfoque, contraste y oclusiones."""
    B, L = perfiles.shape
    c = (L - 1) / 2
    t = np.arange(L, dtype=np.float32)
    X = np.empty_like(perfiles)
    lin2 = lineas.copy()
    for i in range(B):
        s = rng.uniform(0.7, 1.4)  # >1 amplía: ranuras más separadas
        dx = rng.uniform(-15, 15)
        src = (t - c - dx) / s + c
        x = np.interp(src, t, perfiles[i])
        if not np.isnan(lineas[i]).any():
            lin2[i] = (lineas[i] - c) * s + c + dx
            if lin2[i].min() < 2 or lin2[i].max() > L - 3:  # se sale del perfil: deshacer
                x, lin2[i] = perfiles[i].copy(), lineas[i]
        if rng.random() < 0.5:
            x = x[::-1].copy()
            lin2[i] = (L - 1 - lin2[i])[::-1]
        if rng.random() < 0.5:
            x = _suave(x, rng.uniform(0.5, 1.8))
        x = x * rng.uniform(0.3, 1.5) + rng.normal(0, rng.uniform(0, 4), L)
        if rng.random() < 0.15:  # oclusión fuera del cordón (p. ej. boquilla o sombra)
            a = int(rng.integers(0, L - 20))
            b = a + int(rng.integers(10, 40))
            if np.isnan(lin2[i]).any() or b < lin2[i][0] - 3 or a > lin2[i][-1] + 3:
                x[a:b] = x[a:b].mean() + rng.normal(0, 2, len(x[a:b]))
        X[i] = x
    return X, lin2


def perdida(logits, Y, peso_pos=(8.0, 4.0, 1.0)):
    """BCE con pesos por canal para las muestras positivas. Devuelve (pérdida, dL/dlogits)."""
    p = 1 / (1 + np.exp(-logits))
    w = 1 + (np.array(peso_pos, np.float32)[None, :, None] - 1) * Y
    l = w * (np.logaddexp(0, logits) - Y * logits)
    n = logits.size
    return float(l.sum() / n), (w * (p - Y) / n).astype(np.float32)


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.t = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def paso(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)


# ------------------------------------------------------------------ decodificación
def _picos(m, umbral, sep=3):
    idx = [i for i in range(1, len(m) - 1) if m[i] >= m[i - 1] and m[i] > m[i + 1] and m[i] > umbral]
    sel = []
    for i in sorted(idx, key=lambda i: -m[i]):
        if all(abs(i - j) >= sep for j in sel):
            sel.append(i)
    out = []
    for i in sorted(sel):
        a, b, c = m[i - 1], m[i], m[i + 1]
        den = a - 2 * b + c
        out.append(float(i) if den >= 0 else i + 0.5 * (a - c) / den)
    return out


def decodificar(prob, par: ParametrosEstrias, umbral=0.5, min_ranuras=3):
    """De los mapas (3, L) a (ancho_mm, líneas, paso_px, confianza) o None.

    Toma la ranura más fuerte cerca del centro, el grupo de ranuras regulares que la
    contiene y el borde más cercano a cada lado. Exige al menos ``min_ranuras`` ranuras
    (el método clásico exige exactamente ``n_surcos``).
    """
    ranuras = _picos(prob[1], umbral)
    bordes = _picos(prob[0], umbral)
    if len(ranuras) < min_ranuras or len(bordes) < 2:
        return None
    if par.ranuras_exactas and len(ranuras) != par.n_surcos:
        # más ranuras de las que deja la boquilla: el corte cruza otros cordones
        # (pared de capas, vuelta con cordones vecinos) y el ancho saldría inflado
        return None
    sp = np.diff(ranuras)
    if sp.std() / sp.mean() > 0.2:
        return None
    p = float(sp.mean())
    if not (par.esp_px[0] <= p <= par.esp_px[1]):
        return None
    izq = [b for b in bordes if 0.4 * p <= ranuras[0] - b <= 2.5 * p]
    der = [b for b in bordes if 0.4 * p <= b - ranuras[-1] <= 2.5 * p]
    if not izq or not der:
        return None
    e1, e2 = max(izq), min(der)
    conf = float(np.mean([prob[1][int(round(r))] for r in ranuras] + [prob[0][int(round(e1))], prob[0][int(round(e2))]]))
    if par.perspectiva:
        w = ancho_proyectivo([e1, *ranuras, e2], par.paso_mm)
        return None if w is None else (w, [e1, *ranuras, e2], p, conf)
    return par.paso_mm * (e2 - e1) / p, [e1, *ranuras, e2], p, conf


# ------------------------------------------------------------------ medición de un fotograma
@dataclass
class EstacionIA:
    punto: tuple
    normal: np.ndarray
    lineas: list
    esp_px: float
    ancho_mm: float
    confianza: float


@dataclass
class ResultadoIA:
    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    desviacion_mm: float = float("nan")
    esp_px: float = float("nan")
    estaciones: list = field(default_factory=list)
    n_estaciones: int = 0
    escala: float = 1.0


def medir_fotograma(imagen, red: PerfilNet, par: ParametrosEstrias | None = None,
                    max_estaciones=40, umbral=0.6, min_ranuras=4) -> ResultadoIA:
    """Mismas estaciones que el método clásico; la red lee los perfiles, todos de una vez."""
    par = par or ParametrosEstrias()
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
        return ResultadoIA(False, "sin_imagen", escala=esc)
    m, ang = mapa_estriado(g, util, par)
    cx, cy = par.boquilla[0] * W, par.boquilla[1] * H
    ys, xs = np.mgrid[0:H:par.malla_px, 0:W:par.malla_px]
    r = np.hypot(xs - cx, ys - cy)
    sel = (r > par.radio_min) & (r < par.radio_max) & (m[ys, xs] > par.umbral_estriado)
    if not sel.any():
        return ResultadoIA(False, "sin_estrias", escala=esc)
    puntos, perfiles, normales, origen = [], [], [], []
    for _, x, y in sorted(zip(r[sel], xs[sel], ys[sel]))[:max_estaciones]:
        if not es_recta(m, ang, x, y, par):
            continue
        a = ang[y, x]
        nrm = np.array([np.cos(a), np.sin(a)])
        us, s = _franja(g, (x, y), nrm, par.semiancho_perfil, par.semilargo_perfil)
        if np.isnan(s).any():
            continue
        puntos.append((int(x), int(y)))
        perfiles.append(s.mean(0))
        normales.append(nrm)
        origen.append(us[0])
    if not perfiles:
        return ResultadoIA(False, "sin_estrias", escala=esc)
    prob = red.predecir(np.array(perfiles))
    est = []
    for k in range(len(perfiles)):
        res = decodificar(prob[k], par, umbral, min_ranuras)
        if res is None:
            continue
        w_mm, lin, p, conf = res
        est.append(EstacionIA(puntos[k], normales[k], [float(origen[k] + u) for u in lin], p, float(w_mm), conf))
    if len(est) < par.min_estaciones:
        return ResultadoIA(False, "pocas_estaciones", n_estaciones=len(est), escala=esc)
    med = np.median([e.ancho_mm for e in est])
    cons = [e for e in est if abs(e.ancho_mm - med) < par.tolerancia_rel * med]
    if len(cons) < par.min_estaciones or len(cons) < par.fraccion_consenso * len(est):
        return ResultadoIA(False, "sin_consenso", n_estaciones=len(est), escala=esc)
    anchos = np.array([e.ancho_mm for e in cons])
    return ResultadoIA(True, "", float(np.median(anchos)), float(anchos.std()),
                       float(np.median([e.esp_px for e in cons])), cons, len(est), esc)
