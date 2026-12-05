#!/usr/bin/env python3
"""Saca fotogramas de un video y los guarda en archivosFotogramas/<video>/f000123.jpg.

    py -3.12 scripts/extraer_fotogramas.py videoAncho1.mp4 --cada 300

Sirve para mirar el video cuadro a cuadro, para mandar unos pocos fotogramas a medir
(``scripts/medir_ancho.py archivosFotogramas/videoAncho1``) o para compartirlos.
Además deja ``00_contacto.jpg``, una hoja de contacto con todos los fotogramas extraídos.
"""
import argparse
import sys
from pathlib import Path

import _ruta  # noqa: F401
import cv2

from argos_vision.carpetas import FOTOGRAMAS
from argos_vision.fuentes import Fuente, guardar_fotograma
from argos_vision.visual import mosaico, titulo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video (si no se encuentra tal cual, se busca en archivosEntrada/videos/)")
    ap.add_argument("--cada", type=int, default=300, help="uno de cada N fotogramas (por defecto 300)")
    ap.add_argument("--desde", type=int, default=0)
    ap.add_argument("--max-fotogramas", type=int, default=0, help="cuántos (0: todos)")
    ap.add_argument("--salida", help="carpeta (por defecto archivosFotogramas/<video>/)")
    a = ap.parse_args()
    try:
        src = Fuente(a.video)
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    carpeta = Path(a.salida) if a.salida else FOTOGRAMAS / src.nombre
    miniaturas = []
    k = 0
    for n, t, im in src.fotogramas(a.cada, a.desde, a.max_fotogramas):
        ruta = guardar_fotograma(im, src.nombre, n, carpeta)
        k += 1
        if len(miniaturas) < 60:
            miniaturas.append(titulo(cv2.resize(im, (320, round(320 * im.shape[0] / im.shape[1]))),
                                     f"f{n:06d}" + ("" if t is None else f"  {t:.1f} s"), 22))
        print(f"  {ruta}", flush=True)
    if miniaturas:
        cv2.imwrite(str(carpeta / "00_contacto.jpg"), mosaico(miniaturas, columnas=6, ancho_celda=320))
    print(f"{k} fotogramas en {carpeta}")


if __name__ == "__main__":
    main()
