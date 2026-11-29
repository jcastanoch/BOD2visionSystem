"""Mide el ancho del cordón en un video por las estrías de su cara superior.

Pensado para la cámara oblicua del cabezal de la BOD2, sin calibrar: la escala sale
de la separación entre ranuras que deja la boquilla (``--paso-mm``, 10 mm).

Ejemplo (procesa uno de cada 5 fotogramas y guarda un video anotado):

    python scripts/medir_ancho_estrias.py videosMedicion1/videoAncho1.mp4 --cada 5 \
        --csv anchos_estrias.csv --video-salida anotado_estrias.mp4

La fuente también puede ser un patrón de imágenes entre comillas, por ejemplo
"fotogramasAncho1/*.jpg".
"""
import argparse
import csv
import glob
import sys

import _ruta  # noqa: F401
import cv2
import numpy as np

from argos_vision.estrias import ParametrosEstrias, dibujar, medir_fotograma


def fotogramas(fuente, cada, desde, maximo):
    if any(c in fuente for c in "*?["):
        rutas = sorted(glob.glob(fuente))
        for k, r in enumerate(rutas[::cada][:maximo or None]):
            yield k * cada, None, cv2.imread(r)
        return
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir {fuente}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = desde
    if desde:
        cap.set(cv2.CAP_PROP_POS_FRAMES, desde)
    hechos = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if (n - desde) % cada == 0:
            yield n, n / fps, im
            hechos += 1
            if maximo and hechos >= maximo:
                break
        n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente")
    ap.add_argument("--cada", type=int, default=5, help="procesa uno de cada N fotogramas")
    ap.add_argument("--desde", type=int, default=0, help="primer fotograma")
    ap.add_argument("--max-fotogramas", type=int, default=0, help="cuántos procesar (0: todos)")
    ap.add_argument("--paso-mm", type=float, default=10.0, help="separación entre ranuras de la boquilla")
    ap.add_argument("--surcos", type=int, default=4, help="ranuras interiores que deja la boquilla")
    ap.add_argument("--boquilla", default="0.182,0.639",
                    help="punto de depósito como fracción del ancho y alto del fotograma")
    ap.add_argument("--objetivo-mm", type=float, default=50.0)
    ap.add_argument("--csv")
    ap.add_argument("--video-salida")
    ap.add_argument("--perspectiva", action="store_true",
                    help="ancho con homografía de la recta en vez de la regla afín (README §3.10)")
    ap.add_argument("--max-curva", type=float, default=0.0,
                    help="descarta estaciones donde las ranuras giran más de estos grados (0: no)")
    ap.add_argument("--sin-recorte", action="store_true", help="calcula el mapa de estriado en toda la imagen")
    ap.add_argument("--ranuras-flexibles", action="store_true",
                    help="acepta perfiles con 4 o más ranuras (comportamiento anterior)")
    a = ap.parse_args()

    bx, by = (float(v) for v in a.boquilla.split(","))
    par = ParametrosEstrias(paso_mm=a.paso_mm, n_surcos=a.surcos, boquilla=(bx, by),
                            perspectiva=a.perspectiva, max_curva_grados=a.max_curva, recorte_mapa=not a.sin_recorte)
    filas, anchos, escritor = [], [], None
    for n, t, im in fotogramas(a.fuente, a.cada, a.desde, a.max_fotogramas):
        if im is None:
            continue
        r = medir_fotograma(im, par)
        filas.append(dict(fotograma=n, tiempo_s="" if t is None else f"{t:.2f}", valido=int(r.valido),
                          motivo=r.motivo, ancho_mm=f"{r.ancho_mm:.2f}" if r.valido else "",
                          desviacion_mm=f"{r.desviacion_mm:.2f}" if r.valido else "",
                          esp_px=f"{r.esp_px:.2f}" if r.valido else "",
                          estaciones_consenso=len(r.estaciones), estaciones=r.n_estaciones))
        if r.valido:
            anchos.append(r.ancho_mm)
        print(f"fotograma {n:6d}  " + (f"ancho {r.ancho_mm:6.1f} mm" if r.valido else f"rechazado ({r.motivo})"),
              flush=True)
        if a.video_salida:
            v = dibujar(im, r, par)
            if escritor is None:
                escritor = cv2.VideoWriter(a.video_salida, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                           (v.shape[1], v.shape[0]))
            escritor.write(v)
    if escritor is not None:
        escritor.release()
    if a.csv and filas:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
    print(f"\n{len(filas)} fotogramas procesados, {len(anchos)} con medida válida.")
    if anchos:
        x = np.array(anchos)
        print(f"ancho: media {x.mean():.1f} mm, desviación {x.std():.1f} mm, "
              f"mediana {np.median(x):.1f} mm, mínimo {x.min():.1f}, máximo {x.max():.1f}")
        print(f"desviación media respecto al objetivo ({a.objetivo_mm:.0f} mm): {x.mean() - a.objetivo_mm:+.1f} mm")


if __name__ == "__main__":
    main()
