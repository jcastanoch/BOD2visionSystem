"""Lectura de fotogramas: de un video, de una carpeta de imágenes o de la cámara en vivo."""
from __future__ import annotations

import glob
import re
from pathlib import Path

import cv2

from .carpetas import EXT_IMAGEN, FOTOGRAMAS, nombre_base, resolver_entrada


class Fuente:
    """Fotogramas de ``fuente``: un archivo de video, una carpeta o un patrón de imágenes
    (``"carpeta/*.jpg"``), o una dirección de cámara (``rtsp://...``).

    Se itera con ``for n, t, imagen in fuente.fotogramas(cada, desde, maximo)``: ``n`` es el
    número del fotograma en el original, ``t`` su tiempo en segundos (``None`` en imágenes
    sueltas). ``fps`` es la frecuencia del video (o ``None``), y ``total`` el número de
    fotogramas si se conoce.
    """

    def __init__(self, fuente: str):
        self.original = fuente
        self.ruta = resolver_entrada(fuente)
        self.nombre = nombre_base(self.ruta)
        p = Path(self.ruta)
        if p.is_dir():
            self.imagenes = sorted(str(q) for q in p.iterdir()
                                   if q.suffix.lower() in EXT_IMAGEN and not q.name.startswith("00_"))
        elif any(c in self.ruta for c in "*?["):
            self.imagenes = sorted(glob.glob(self.ruta))
        else:
            self.imagenes = None
        if self.imagenes is not None:
            if not self.imagenes:
                raise FileNotFoundError(f"no hay imágenes en {self.ruta}")
            self.fps, self.total = None, len(self.imagenes)
            # si los nombres traen el número del fotograma (f000300.jpg), se usa ese número
            nums = [re.findall(r"\d+", Path(r).stem) for r in self.imagenes]
            nums = [int(x[-1]) if x else None for x in nums]
            self.numeros = nums if None not in nums and len(set(nums)) == len(nums) else list(range(len(nums)))
        else:
            cap = cv2.VideoCapture(self.ruta)
            if not cap.isOpened():
                raise FileNotFoundError(
                    f"no se pudo abrir {fuente!r}. Póngalo en archivosEntrada/videos/ o dé la ruta completa.")
            self.fps = cap.get(cv2.CAP_PROP_FPS) or None
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.total = n if n > 0 else None
            cap.release()

    def fotogramas(self, cada: int = 1, desde: int = 0, maximo: int = 0):
        if self.imagenes is not None:
            hechos = 0
            for k in range(desde, len(self.imagenes), cada):
                im = cv2.imread(self.imagenes[k])
                if im is None:
                    continue
                yield self.numeros[k], None, im
                hechos += 1
                if maximo and hechos >= maximo:
                    return
            return
        cap = cv2.VideoCapture(self.ruta)
        fps = self.fps or 30.0
        n = desde
        if desde:
            cap.set(cv2.CAP_PROP_POS_FRAMES, desde)
        hechos = 0
        try:
            while True:
                if not cap.grab():  # grab avanza sin convertir la imagen: los fotogramas saltados cuestan menos
                    break
                if (n - desde) % cada == 0:
                    ok, im = cap.retrieve()
                    if not ok:
                        break
                    yield n, n / fps, im
                    hechos += 1
                    if maximo and hechos >= maximo:
                        break
                n += 1
        finally:
            cap.release()


def guardar_fotograma(imagen, nombre_fuente: str, n: int, carpeta: Path | None = None, calidad: int = 92) -> Path:
    """Guarda un fotograma en ``archivosFotogramas/<fuente>/f000123.jpg`` y devuelve la ruta."""
    d = Path(carpeta or FOTOGRAMAS / nombre_fuente)
    d.mkdir(parents=True, exist_ok=True)
    ruta = d / f"f{n:06d}.jpg"
    cv2.imwrite(str(ruta), imagen, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return ruta
