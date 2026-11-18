"""Del píxel al milímetro: plano del cordón y rectificación métrica.

La calibración (:mod:`argos_vision.calibracion`) da los parámetros de la cámara.
Para medir en milímetros falta saber dónde está, respecto a la cámara, el plano
que se quiere medir: la cara superior del cordón. Ese plano se describe con una
pose ``(R, t)`` y una altura, y este módulo construye con él una **imagen
rectificada**: una vista del plano «desde arriba», sin distorsión del lente ni
perspectiva, en la que cada píxel mide lo mismo en milímetros.

Como la cámara viaja con el cabezal, el plano está siempre en el mismo sitio
respecto a ella y la tabla de correspondencias se calcula una sola vez; rectificar
cada fotograma es después una sola interpolación (``cv2.remap``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .modelo_camara import Camara, log_so3, exp_so3

__all__ = ["PlanoCordon", "Rectificador"]


@dataclass
class PlanoCordon:
    """Plano que se mide, dado por la pose de un plano de referencia y una altura.

    ``(R, t)`` es la pose, respecto a la cámara, de un sistema de referencia cuyo
    plano ``Z = 0`` es paralelo al cordón; lo habitual es el tablero de calibración
    apoyado sobre la cama de impresión (:func:`argos_vision.calibracion.estimar_pose`).
    ``altura_mm`` es la distancia del plano medido al plano de referencia, positiva
    hacia la cámara: para la cara superior de la capa ``c`` con capas de altura ``h``
    es ``c h``.

    Un punto del plano medido con coordenadas ``(X, Y)`` en mm es, en el sistema de
    la cámara, ``P = X r1 + Y r2 + z r3 + t``, con ``z = ±altura`` (el signo que
    acerca a la cámara).
    """

    R: np.ndarray
    t: np.ndarray
    altura_mm: float = 0.0

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=float).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=float).reshape(3)

    @classmethod
    def frontal(cls, distancia_mm: float) -> "PlanoCordon":
        """Plano paralelo al plano imagen a distancia ``d`` (supuesto S7 de la entrega 1).

        Origen en el eje óptico; los ejes X e Y del plano coinciden con los de la imagen.
        """
        return cls(np.eye(3), np.array([0.0, 0.0, float(distancia_mm)]), 0.0)

    # -- geometría ----------------------------------------------------------
    @property
    def centro_camara_ref(self) -> np.ndarray:
        """Centro óptico en el sistema de referencia: ``C = -R^T t``."""
        return -self.R.T @ self.t

    @property
    def z_plano(self) -> float:
        """Coordenada Z (sistema de referencia) del plano medido."""
        s = 1.0 if self.centro_camara_ref[2] >= 0 else -1.0
        return s * self.altura_mm

    @property
    def altura_camara_mm(self) -> float:
        """Distancia del centro óptico al plano medido (mm)."""
        return abs(self.centro_camara_ref[2] - self.z_plano)

    @property
    def pie_camara(self) -> np.ndarray:
        """Coordenadas ``(X, Y)`` del punto del plano que está justo bajo el centro óptico."""
        return self.centro_camara_ref[:2].copy()

    def con_altura(self, altura_mm: float) -> "PlanoCordon":
        return PlanoCordon(self.R.copy(), self.t.copy(), float(altura_mm))

    def matriz_plano(self) -> np.ndarray:
        """``G = [r1 r2 z r3 + t]``: lleva ``(X, Y, 1)`` al punto ``P`` en la cámara."""
        return np.column_stack([self.R[:, 0], self.R[:, 1], self.z_plano * self.R[:, 2] + self.t])

    def homografia(self, camara: Camara) -> np.ndarray:
        """Homografía ``H = A G`` del plano (mm) a la imagen sin distorsión (px)."""
        return camara.A @ self.matriz_plano()

    def plano_a_imagen(self, camara: Camara, XY: np.ndarray) -> np.ndarray:
        """Proyecta puntos del plano (mm) a píxeles de la imagen real (con distorsión)."""
        XY = np.asarray(XY, dtype=float)
        P = np.c_[XY.reshape(-1, 2), np.ones(XY.reshape(-1, 2).shape[0])] @ self.matriz_plano().T
        return camara.proyectar_camara(P).reshape(XY.shape)

    def imagen_a_plano(self, camara: Camara, uv: np.ndarray) -> np.ndarray:
        """Lleva píxeles de la imagen real al plano (mm): quita la distorsión e invierte ``G``."""
        uv = np.asarray(uv, dtype=float)
        xy = camara.pixeles_a_normalizadas(uv.reshape(-1, 2))
        q = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(self.matriz_plano()).T
        return (q[:, :2] / q[:, 2:3]).reshape(uv.shape)

    # -- archivo ------------------------------------------------------------
    def a_dict(self) -> dict:
        return dict(rvec=log_so3(self.R).tolist(), t=self.t.tolist(), altura_mm=float(self.altura_mm))

    @classmethod
    def desde_dict(cls, d: dict) -> "PlanoCordon":
        return cls(exp_so3(np.array(d["rvec"], dtype=float)), np.array(d["t"], dtype=float),
                   float(d.get("altura_mm", 0.0)))

    def guardar(self, ruta: str) -> None:
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(dict(formato="argos_vision.plano/1", **self.a_dict()), f, indent=2)

    @classmethod
    def cargar(cls, ruta: str) -> "PlanoCordon":
        with open(ruta, encoding="utf-8") as f:
            return cls.desde_dict(json.load(f))


class Rectificador:
    """Genera la vista métrica de una ventana rectangular del plano del cordón.

    La ventana tiene su esquina superior izquierda en ``origen_mm`` (coordenadas
    del plano), su eje horizontal (columnas) en la dirección unitaria ``eje_x`` y
    su eje vertical (filas) en la perpendicular ``eje_y``, de modo que el cordón
    quede vertical en la imagen rectificada: ``eje_y`` debe ser la dirección del
    cordón y ``eje_x`` la transversal.

    Parámetros
    ----------
    camara, plano
        Cámara calibrada y plano medido.
    origen_mm
        ``(X, Y)`` de la esquina superior izquierda de la ventana.
    tam_mm
        ``(ancho, largo)`` de la ventana en mm (transversal, a lo largo del cordón).
    mm_por_px
        Tamaño del píxel de la imagen rectificada. ``None`` elige la resolución
        nativa de la cámara en el centro de la ventana.
    eje_x
        Vector unitario del plano que apunta hacia la derecha de la imagen
        rectificada. Por defecto ``(1, 0)``. ``eje_y`` es ``eje_x`` girado 90 grados
        (por defecto ``(0, 1)``).
    fraccion_visible_min
        Fracción mínima de la ventana que debe caer dentro de la imagen de la
        cámara; si no se alcanza, se lanza ``ValueError``.
    """

    def __init__(self, camara: Camara, plano: PlanoCordon, origen_mm, tam_mm,
                 mm_por_px: float | None = None, eje_x=(1.0, 0.0), fraccion_visible_min: float = 0.9):
        if tam_mm[0] <= 0 or tam_mm[1] <= 0:
            raise ValueError("el tamaño de la ventana debe ser positivo")
        if mm_por_px is not None and mm_por_px <= 0:
            raise ValueError("mm_por_px debe ser positivo")
        self.camara, self.plano = camara, plano
        self.origen = np.asarray(origen_mm, dtype=float)
        self.ex = np.asarray(eje_x, dtype=float) / np.linalg.norm(eje_x)
        self.ey = np.array([-self.ex[1], self.ex[0]])
        self.tam_mm = (float(tam_mm[0]), float(tam_mm[1]))
        centro = self.origen + 0.5 * self.tam_mm[0] * self.ex + 0.5 * self.tam_mm[1] * self.ey
        if not self._visibles(centro[None, :])[0]:
            raise ValueError("el centro de la ventana no se ve en la imagen; revise el plano, el origen y los ejes")
        if mm_por_px is None:
            mm_por_px = self.resolucion_nativa(centro)
        self.mm_por_px = float(mm_por_px)
        self.ancho_px = max(int(round(self.tam_mm[0] / self.mm_por_px)), 2)
        self.alto_px = max(int(round(self.tam_mm[1] / self.mm_por_px)), 2)
        if max(self.ancho_px, self.alto_px) > 8192:
            raise ValueError(
                f"la vista rectificada tendría {self.ancho_px} x {self.alto_px} px; "
                "aumente mm_por_px o reduzca la ventana")
        jj, ii = np.meshgrid(np.arange(self.ancho_px) + 0.5, np.arange(self.alto_px) + 0.5)
        XY = (self.origen + (jj * self.mm_por_px)[..., None] * self.ex
              + (ii * self.mm_por_px)[..., None] * self.ey)
        G = plano.matriz_plano()
        P = np.c_[XY.reshape(-1, 2), np.ones(XY.size // 2)] @ G.T
        if not np.all(P[:, 2] > 0):
            raise ValueError("parte de la ventana queda detrás de la cámara; revise el plano y la ventana")
        uv = camara.proyectar_camara(P)
        self.mapa_x = uv[:, 0].reshape(self.alto_px, self.ancho_px).astype(np.float32)
        self.mapa_y = uv[:, 1].reshape(self.alto_px, self.ancho_px).astype(np.float32)
        # fracción de la ventana que cae dentro de la imagen de la cámara
        self.fraccion_visible = float(np.mean(self._visibles(XY.reshape(-1, 2))))
        if self.fraccion_visible < fraccion_visible_min:
            raise ValueError(
                f"solo el {100 * self.fraccion_visible:.0f} % de la ventana cae dentro de la imagen "
                f"(mínimo exigido: {100 * fraccion_visible_min:.0f} %); mueva la ventana o reduzca su tamaño")
        # posición de la cámara respecto a la ventana, para la corrección de pared, en
        # coordenadas de píxel de la vista (el centro del píxel j está en j; ver px_a_plano)
        pie = plano.pie_camara - self.origen
        self.x_camara_px = float(pie @ self.ex) / self.mm_por_px - 0.5
        self.y_camara_px = float(pie @ self.ey) / self.mm_por_px - 0.5
        self.altura_camara_px = plano.altura_camara_mm / self.mm_por_px

    def _visibles(self, XY: np.ndarray) -> np.ndarray:
        """Qué puntos del plano se ven: delante de la cámara, dentro de la imagen y dentro
        de la zona donde el modelo de distorsión es válido (creciente con el radio)."""
        cam = self.camara
        P = np.c_[XY, np.ones(len(XY))] @ self.plano.matriz_plano().T
        ok = P[:, 2] > 0
        z = np.where(ok, P[:, 2], 1.0)
        rho = np.sqrt((P[:, 0] / z) ** 2 + (P[:, 1] / z) ** 2)
        ok &= rho < cam.radio_maximo_invertible()
        uv = cam.proyectar_camara(np.c_[P[:, :2], z])
        if cam.ancho and cam.alto:
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= cam.ancho - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= cam.alto - 1)
        return ok

    def resolucion_nativa(self, XY) -> float:
        """Milímetros del plano que abarca un píxel de la cámara cerca del punto ``XY``."""
        XY = np.asarray(XY, dtype=float)
        h = 1.0
        p0 = self.plano.plano_a_imagen(self.camara, XY)
        px = self.plano.plano_a_imagen(self.camara, XY + h * self.ex)
        py = self.plano.plano_a_imagen(self.camara, XY + h * self.ey)
        # se toma la dirección mejor resuelta para no perder detalle
        return float(h / max(np.linalg.norm(px - p0), np.linalg.norm(py - p0)))

    def rectificar(self, imagen: np.ndarray) -> np.ndarray:
        """Devuelve la vista métrica de la ventana (misma profundidad de color que la entrada)."""
        import cv2

        if self.camara.ancho and (imagen.shape[1] != self.camara.ancho or imagen.shape[0] != self.camara.alto):
            raise ValueError(
                f"la imagen mide {imagen.shape[1]}x{imagen.shape[0]} px y la cámara se calibró para "
                f"{self.camara.ancho}x{self.camara.alto}; use Camara.escalada() o calibre a esta resolución")
        return cv2.remap(imagen, self.mapa_x, self.mapa_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def px_a_plano(self, pts_px: np.ndarray) -> np.ndarray:
        """Píxeles de la imagen rectificada -> coordenadas del plano (mm).

        Convención de toda la medición: el píxel ``j`` ocupa ``[j - 0.5, j + 0.5]``, de
        modo que su centro, ``j``, corresponde al punto ``origen + (j + 0.5) mm_por_px``
        con el que se construyó la tabla de rectificación.
        """
        pts_px = np.asarray(pts_px, dtype=float)
        return (self.origen + ((pts_px[..., 0:1] + 0.5) * self.mm_por_px) * self.ex
                + ((pts_px[..., 1:2] + 0.5) * self.mm_por_px) * self.ey)

    def px_a_imagen(self, pts_px: np.ndarray) -> np.ndarray:
        """Píxeles de la imagen rectificada -> píxeles de la imagen original."""
        return self.plano.plano_a_imagen(self.camara, self.px_a_plano(pts_px))
