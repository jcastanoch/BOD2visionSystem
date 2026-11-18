"""Imágenes sintéticas con verdad conocida, para probar la calibración y la medición.

No sustituyen a las imágenes reales, pero permiten comprobar que el código
recupera valores conocidos: se fija una cámara (intrínsecos, distorsión y pose),
se dibuja la escena en milímetros y se proyecta a píxeles con el mismo modelo de
:mod:`argos_vision.modelo_camara`, con desenfoque, ruido e iluminación desigual.

* :func:`imagen_tablero` dibuja un tablero de ajedrez visto desde una pose dada.
* :class:`EscenaCordon` dibuja un cordón de concreto sobre la cama de impresión:
  un prisma de sección rectangular con bordes irregulares, textura, poros y
  brillos, sombra lateral, salpicaduras e interrupciones (rasgado).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .modelo_camara import Camara, exp_so3

__all__ = ["rayos_camara", "imagen_tablero", "poses_aleatorias", "camara_sobre_plano",
           "PerfilCordon", "EscenaCordon", "degradar"]


def rayos_camara(camara: Camara, supermuestreo: int = 2) -> np.ndarray:
    """Coordenadas normalizadas ideales ``(x, y)`` del rayo de cada (sub)píxel: (H s, W s, 2)."""
    s = supermuestreo
    clave = (tuple(camara.vector), camara.ancho, camara.alto, s)
    if clave not in _RAYOS:
        u = (np.arange(camara.ancho * s) + 0.5) / s - 0.5
        v = (np.arange(camara.alto * s) + 0.5) / s - 0.5
        uu, vv = np.meshgrid(u, v)
        _RAYOS.clear()   # solo se guarda la última cámara
        _RAYOS[clave] = camara.pixeles_a_normalizadas(np.stack([uu, vv], axis=-1))
    return _RAYOS[clave]


_RAYOS: dict = {}
_CORTES: dict = {}


def _corte_plano(rayos: np.ndarray, R: np.ndarray, t: np.ndarray, z: float):
    """Corte de cada rayo con el plano ``Z = z`` del sistema de referencia. Devuelve (X, Y, valido)."""
    G = np.column_stack([R[:, 0], R[:, 1], z * R[:, 2] + t])
    q = np.c_[rayos.reshape(-1, 2), np.ones(rayos.size // 2)] @ np.linalg.inv(G).T
    w = q[:, 2]
    ok = w > 1e-12  # profundidad positiva: 1/w es la profundidad del punto
    w = np.where(ok, w, 1.0)
    forma = rayos.shape[:2]
    return (q[:, 0] / w).reshape(forma), (q[:, 1] / w).reshape(forma), ok.reshape(forma)


def degradar(img: np.ndarray, rng, desenfoque_px: float = 0.7, ruido: float = 2.0) -> np.ndarray:
    """Desenfoque del lente y ruido del sensor; devuelve uint8."""
    import cv2

    img = img.astype(np.float32)
    if desenfoque_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), desenfoque_px)
    if ruido > 0:
        img = img + rng.normal(0, ruido, img.shape).astype(np.float32)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tablero de calibración
# ---------------------------------------------------------------------------

def imagen_tablero(camara: Camara, R, t, columnas: int, filas: int, lado_mm: float, rng=None,
                   supermuestreo: int = 2, desenfoque_px: float = 0.8, ruido: float = 2.0,
                   gradiente: float = 0.15) -> np.ndarray:
    """Imagen (BGR, uint8) de un tablero con ``columnas x filas`` esquinas interiores.

    El origen del tablero es la primera esquina interior; las casillas se extienden
    una más hacia cada lado, con un margen blanco de una casilla.
    """
    import cv2

    rng = rng or np.random.default_rng(0)
    rayos = rayos_camara(camara, supermuestreo)
    X, Y, ok = _corte_plano(rayos, np.asarray(R, float), np.asarray(t, float), 0.0)
    i = np.floor(X / lado_mm).astype(int)
    j = np.floor(Y / lado_mm).astype(int)
    dentro = ok & (i >= -1) & (i <= columnas - 1) & (j >= -1) & (j <= filas - 1)
    margen = ok & (X >= -2 * lado_mm) & (X <= columnas * lado_mm + lado_mm) & \
        (Y >= -2 * lado_mm) & (Y <= filas * lado_mm + lado_mm)
    negro = ((i + j) % 2 == 0)
    img = np.full(X.shape, 120.0, np.float32)            # fondo gris
    img[margen] = 235.0                                    # papel
    img[dentro & negro] = 25.0
    h, w = img.shape
    if gradiente > 0:
        gx = np.linspace(-1, 1, w)[None, :] * rng.uniform(-1, 1)
        gy = np.linspace(-1, 1, h)[:, None] * rng.uniform(-1, 1)
        img *= (1.0 + gradiente * (gx + gy)).astype(np.float32)
    img = cv2.resize(img, (camara.ancho, camara.alto), interpolation=cv2.INTER_AREA)
    gris = degradar(img, rng, desenfoque_px, ruido)
    return cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)


def poses_aleatorias(camara: Camara, M: np.ndarray, n: int, rng, distancia=(350.0, 650.0),
                     inclinacion_max_grados: float = 40.0, margen_px: float = 25.0):
    """``n`` poses del tablero con orientaciones variadas y todas las esquinas dentro de la imagen."""
    centro = np.r_[M.mean(axis=0), 0.0]
    inc = np.radians(inclinacion_max_grados)
    poses = []
    intentos = 0
    while len(poses) < n:
        intentos += 1
        if intentos > 20000:
            raise RuntimeError("no se encontraron poses con el tablero completo en la imagen")
        w = np.r_[rng.uniform(-inc, inc, 2), rng.uniform(-0.4, 0.4)]
        R = exp_so3(w)
        d = rng.uniform(*distancia)
        c = np.array([rng.uniform(-0.25, 0.25) * d * camara.ancho / camara.alpha,
                      rng.uniform(-0.25, 0.25) * d * camara.alto / camara.beta, d])
        t = c - R @ centro
        uv = camara.proyectar(R, t, M)
        if (uv[:, 0].min() > margen_px and uv[:, 0].max() < camara.ancho - margen_px
                and uv[:, 1].min() > margen_px and uv[:, 1].max() < camara.alto - margen_px):
            poses.append((R, t))
    return poses


def camara_sobre_plano(altura_mm: float, inclinacion_grados: float = 0.0, acimut_grados: float = 0.0,
                       giro_grados: float = 0.0, mira=(0.0, 0.0)):
    """Pose ``(R, t)`` del plano ``Z = 0`` para una cámara que lo mira desde arriba.

    El sistema del plano tiene X e Y sobre el plano y Z alejándose de la cámara
    (hacia dentro de la cama). La cámara está a ``altura_mm`` sobre el plano y su
    eje óptico corta el plano en ``mira``. ``inclinacion_grados`` es el ángulo del
    eje óptico con la vertical (0: vista cenital); ``acimut_grados``, la dirección
    del plano hacia la que se inclina (0: hacia +X; 90: hacia +Y);
    ``giro_grados``, el giro de la imagen alrededor del eje óptico.
    """
    inc, ac, giro = np.radians([inclinacion_grados, acimut_grados, giro_grados])
    # eje óptico (dirección de la mirada) en el sistema del plano
    e3 = np.array([np.sin(inc) * np.cos(ac), np.sin(inc) * np.sin(ac), np.cos(inc)])
    # eje x de la cámara: horizontal y perpendicular al eje óptico
    arriba = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(arriba, e3)
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.array([1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    Rg = np.array([[np.cos(giro), -np.sin(giro), 0], [np.sin(giro), np.cos(giro), 0], [0, 0, 1.0]])
    R = Rg @ np.vstack([e1, e2, e3])          # filas: ejes de la cámara en el sistema del plano
    dist = altura_mm / np.cos(inc)
    C = np.r_[np.asarray(mira, float), 0.0] - dist * e3     # centro óptico (Z negativa: sobre el plano)
    t = -R @ C
    return R, t


# ---------------------------------------------------------------------------
# Cordón de concreto
# ---------------------------------------------------------------------------

def _ruido_suave(n: int, longitud_corr: float, rng) -> np.ndarray:
    """Ruido gaussiano de media 0 y desviación 1, correlacionado a lo largo de ``longitud_corr`` muestras."""
    x = rng.normal(size=n + 8 * int(longitud_corr) + 8)
    k = np.arange(-4 * int(longitud_corr) - 4, 4 * int(longitud_corr) + 5)
    g = np.exp(-0.5 * (k / max(longitud_corr, 1e-6)) ** 2)
    y = np.convolve(x, g / np.sqrt(np.sum(g**2)), mode="same")
    return y[len(k) // 2: len(k) // 2 + n]


@dataclass
class PerfilCordon:
    """Geometría del cordón a lo largo de su longitud ``y`` (mm), muestreada cada ``paso`` mm.

    El eje del cordón es ``x = centro + tan(inclinacion) y``; el ancho nominal
    ``ancho(y)`` puede variar; ``rugosidad_mm`` es la desviación típica de la
    irregularidad de cada borde. ``huecos`` es una lista de intervalos ``(y0, y1)``
    sin material (rasgado).
    """

    y: np.ndarray
    x_izq: np.ndarray
    x_der: np.ndarray
    presente: np.ndarray
    inclinacion_grados: float

    @classmethod
    def crear(cls, largo_mm: float, ancho_mm, rng, centro_mm: float = 0.0, inclinacion_grados: float = 0.0,
              rugosidad_mm: float = 0.4, longitud_corr_mm: float = 6.0, huecos=(), paso: float = 0.25,
              y0: float = 0.0) -> "PerfilCordon":
        y = y0 + np.arange(int(round(largo_mm / paso)) + 1) * paso
        w = ancho_mm(y) if callable(ancho_mm) else np.full_like(y, float(ancho_mm))
        c = centro_mm + np.tan(np.radians(inclinacion_grados)) * (y - y.mean())
        # medido en horizontal, un cordón inclinado es más ancho: w / cos
        w_h = w / np.cos(np.radians(inclinacion_grados))
        el = rugosidad_mm * _ruido_suave(len(y), longitud_corr_mm / paso, rng)
        er = rugosidad_mm * _ruido_suave(len(y), longitud_corr_mm / paso, rng)
        presente = np.ones(len(y), bool)
        for a, b in huecos:
            presente &= ~((y >= a) & (y <= b))
        return cls(y, c - w_h / 2 + el, c + w_h / 2 + er, presente, inclinacion_grados)

    def bordes(self, Y: np.ndarray):
        xl = np.interp(Y, self.y, self.x_izq).astype(np.float32)
        xr = np.interp(Y, self.y, self.x_der).astype(np.float32)
        if self.presente.all():
            pr = np.ones(Y.shape, bool)
        else:
            pr = np.interp(Y, self.y, self.presente.astype(float)) > 0.5
        return xl, xr, pr

    def fraccion_presente(self, y0: float, y1: float) -> float:
        """Fracción del tramo ``[y0, y1]`` en la que hay material."""
        sel = (self.y >= y0) & (self.y <= y1)
        return float(self.presente[sel].mean()) if sel.any() else 0.0

    def ancho_verdadero(self, y0: float, y1: float) -> float:
        """Ancho medio real (perpendicular al eje) entre ``y0`` e ``y1``; NaN si hay huecos."""
        sel = (self.y >= y0) & (self.y <= y1)
        if not sel.any() or not self.presente[sel].all():
            return float("nan")
        return float(np.mean(self.x_der[sel] - self.x_izq[sel]) * np.cos(np.radians(self.inclinacion_grados)))


@dataclass
class EscenaCordon:
    """Cordón sobre la cama de impresión, visto por una cámara dada.

    El sistema de referencia es el de la cama: plano ``Z = 0``, con X transversal
    al cordón e Y a lo largo. La cara superior del cordón está a ``altura_mm``
    sobre la cama (hacia la cámara).

    Apariencia (niveles de gris 0-255): ``gris_cama``, ``gris_cordon``,
    ``gris_pared`` (pared lateral, más oscura), ``textura`` (amplitud del grano del
    concreto), ``brillos`` (fracción de la superficie con reflejos del concreto
    húmedo), ``sombra`` (0-1, oscurecimiento de la cama junto al cordón) de ancho
    ``ancho_sombra_mm`` al lado ``lado_sombra`` (+1 derecha, -1 izquierda),
    ``salpicaduras`` (número de manchas por 100 x 100 mm), ``gradiente_luz``
    (variación relativa de la iluminación a través de la imagen) y ``foco_luz``
    (mancha de luz adicional).
    """

    camara: Camara
    R: np.ndarray
    t: np.ndarray
    perfil: PerfilCordon
    altura_mm: float = 25.0
    gris_cama: float = 215.0
    gris_cordon: float = 70.0
    gris_pared: float = 45.0
    textura: float = 12.0
    brillos: float = 0.01
    sombra: float = 0.0
    ancho_sombra_mm: float = 12.0
    lado_sombra: int = 1
    salpicaduras: float = 0.0
    gradiente_luz: float = 0.0
    foco_luz: float = 0.0
    desenfoque_px: float = 0.8
    ruido: float = 2.5
    supermuestreo: int = 2
    semilla: int = 0
    _cache: dict = field(default_factory=dict, repr=False)

    def _geometria(self):
        if "g" not in self._cache:
            R, t = np.asarray(self.R, float), np.asarray(self.t, float)
            clave = (tuple(self.camara.vector), self.camara.ancho, self.camara.alto, self.supermuestreo,
                     R.tobytes(), t.tobytes(), float(self.altura_mm))
            if clave not in _CORTES:
                rayos = rayos_camara(self.camara, self.supermuestreo)
                C = -R.T @ t
                s = 1.0 if C[2] >= 0 else -1.0
                _CORTES.clear()
                f32 = lambda c: (c[0].astype(np.float32), c[1].astype(np.float32), c[2])
                _CORTES[clave] = (f32(_corte_plano(rayos, R, t, s * self.altura_mm)),   # cara superior
                                  f32(_corte_plano(rayos, R, t, 0.0)))                  # cama
            (Xt, Yt, okt), (Xb, Yb, okb) = _CORTES[clave]
            rng = np.random.default_rng(self.semilla)
            n = 512
            tex = rng.normal(0, 1, (n, n)).astype(np.float32)
            self._cache["g"] = (Xt, Yt, okt, Xb, Yb, okb, tex)
            # manchas: posiciones fijas en la cama, repetidas con período 400 mm (4 px por mm)
            import cv2
            m = int(round(self.salpicaduras * 16))
            lienzo = np.zeros((1600, 1600), np.float32)
            for (px, py), r in zip(rng.uniform(20, 380, (m, 2)), rng.uniform(1.0, 5.0, m)):
                cv2.circle(lienzo, (int(px * 4), int(py * 4)), int(round(r * 4)), 1.0, -1, cv2.LINE_AA)
            self._cache["manchas"] = lienzo
        return self._cache["g"]

    def _textura(self, tex, X, Y, escala_mm):
        import cv2

        n = tex.shape[0]
        mx = (X * np.float32(1.0 / escala_mm)) % np.float32(n)
        my = (Y * np.float32(1.0 / escala_mm)) % np.float32(n)
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    def fotograma(self, avance_mm: float = 0.0, rng=None) -> np.ndarray:
        """Imagen BGR de la escena cuando el cabezal ha avanzado ``avance_mm`` a lo largo del cordón."""
        import cv2

        rng = rng or np.random.default_rng(self.semilla + int(avance_mm * 10) + 1)
        Xt, Yt, okt, Xb, Yb, okb, tex = self._geometria()
        Yt, Yb = Yt + np.float32(avance_mm), Yb + np.float32(avance_mm)
        xl_t, xr_t, pr_t = self.perfil.bordes(Yt)
        xl_b, xr_b, pr_b = self.perfil.bordes(Yb)
        arriba = okt & pr_t & (Xt >= xl_t) & (Xt <= xr_t)
        # pared: el rayo no toca la cara superior pero entra al prisma antes de llegar a la cama
        pared = okb & pr_b & ~arriba & (
            ((Xt > xr_t) & (Xb <= xr_b)) | ((Xt < xl_t) & (Xb >= xl_b)))
        img = np.full(Xb.shape, self.gris_cama, np.float32)
        img += np.float32(3.0) * self._textura(tex, Xb, Yb, 0.8)
        if self.salpicaduras > 0:
            lienzo = self._cache["manchas"]
            a = cv2.remap(lienzo, ((Xb % 400.0) * 4.0).astype(np.float32), ((Yb % 400.0) * 4.0).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            img = img * (1.0 - a) + (self.gris_cordon + 10.0) * a
        if self.sombra > 0:
            if self.lado_sombra > 0:
                d = Xb - xr_b
            else:
                d = xl_b - Xb
            s = np.clip(1.0 - d / np.float32(self.ancho_sombra_mm), 0.0, 1.0) * (d > 0) * pr_b
            img *= (1.0 - np.float32(self.sombra) * s).astype(np.float32)
        grano = (self.textura * (0.6 * self._textura(tex, Xt, Yt, 0.5)
                                 + 0.8 * self._textura(tex[::-1], Xt, Yt, 2.5))).astype(np.float32)
        img = np.where(pared, self.gris_pared + 0.5 * grano, img)
        cord = self.gris_cordon + grano
        if self.brillos > 0:
            b = self._textura(tex.T, Xt, Yt, 0.6)
            cord = np.where(b > np.sqrt(2) * _erfinv(1 - 2 * self.brillos), 235.0, cord)
        img = np.where(arriba, cord, img)
        h, w = img.shape
        luz = np.ones((h, w), np.float32)
        if self.gradiente_luz:
            luz += self.gradiente_luz * np.linspace(-1, 1, w, dtype=np.float32)[None, :]
            luz += 0.5 * self.gradiente_luz * np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        if self.foco_luz:
            gx = np.exp(-((np.arange(w, dtype=np.float32) - 0.7 * w) / (0.25 * w)) ** 2)
            gy = np.exp(-((np.arange(h, dtype=np.float32) - 0.3 * h) / (0.25 * h)) ** 2)
            luz += np.float32(self.foco_luz) * (gy[:, None] * gx[None, :])
        img = img * luz
        img = cv2.resize(img, (self.camara.ancho, self.camara.alto), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(degradar(img, rng, self.desenfoque_px, self.ruido), cv2.COLOR_GRAY2BGR)


def _erfinv(x: float) -> float:
    """Inversa de la función de error (aproximación de Winitzki, suficiente para un umbral)."""
    a = 0.147
    ln = np.log(1 - x * x)
    return float(np.sign(x) * np.sqrt(np.sqrt((2 / (np.pi * a) + ln / 2) ** 2 - ln / a) - (2 / (np.pi * a) + ln / 2)))
