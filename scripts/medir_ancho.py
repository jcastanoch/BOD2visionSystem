#!/usr/bin/env python3
"""Mide el ancho del cordón en un video, una cámara o una carpeta de imágenes.

Algoritmos: ``--algoritmo kazemian`` (Kazemian et al., 2019; umbral de Otsu y
contorno, por defecto) o ``--algoritmo barjuei`` (Barjuei et al., 2022; bordes y
distancia entre puntos medios, con el ajuste de dos rectas paralelas en modo robusto).

Con razón fija, como en el artículo (cámara cenital):

    python scripts/medir_ancho.py video.mp4 --mm-por-px 0.605 --roi 200,140,240,200 \\
        --objetivo-mm 38.1 --csv anchos.csv

Para obtener la razón fija con una pieza de ancho conocido:

    python scripts/medir_ancho.py "pieza/*.jpg" --roi 200,140,240,200 --referencia-mm 38.1

Con cámara calibrada (sirve también para vista oblicua):

    python scripts/medir_ancho.py video.mp4 --calibracion calibracion.json --plano plano.json \\
        --ventana=-60,20,120,110 --objetivo-mm 38.1 --csv anchos.csv --video-salida anotado.mp4

``--ventana X0,Y0,ANCHO,LARGO`` es la zona del plano que se mide, en milímetros del
sistema del tablero con el que se midió el plano: ``(X0, Y0)`` es su esquina, y el
cordón debe recorrerla a lo largo del eje Y (use ``--eje-x`` si no es así).

La fuente puede ser un archivo de video, un índice de cámara (0, 1, ...) o un
patrón de imágenes entre comillas. Con imágenes sueltas conviene
``--descartar 0 --paso 1``.
"""
import argparse
import csv
import glob
import sys
import time

import _ruta  # noqa: F401
import numpy as np
import cv2

from argos_vision.calibracion import cargar_camara
from argos_vision.kazemian import (ParametrosKazemian, PreparadorRazonFija, PreparadorCalibrado, MonitorExtrusion,
                                   dibujar_reporte, calibrar_razon_fija)
from argos_vision.rectificacion import PlanoCordon, Rectificador
from argos_vision.barjuei import ParametrosBarjuei


def fotogramas(fuente: str):
    """Genera ``(imagen, tiempo_s)`` de un video, una cámara o un patrón de archivos."""
    if fuente.isdigit():
        cap = cv2.VideoCapture(int(fuente))
        if not cap.isOpened():
            sys.exit(f"no se pudo abrir la cámara {fuente}")
        t0 = time.time()
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img, time.time() - t0
        cap.release()
        return
    rutas = sorted(glob.glob(fuente))
    if len(rutas) > 1 or (rutas and rutas[0].lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))):
        for i, r in enumerate(rutas):
            img = cv2.imread(r)
            if img is not None:
                yield img, float(i)
        return
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        sys.exit(f"no se pudo abrir {fuente!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield img, i / fps
        i += 1
    cap.release()


def _numeros(texto, n, tipo=float):
    v = [tipo(x) for x in texto.split(",")]
    if len(v) != n:
        raise argparse.ArgumentTypeError(f"se esperaban {n} números separados por comas")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente")
    g = ap.add_argument_group("razón fija (artículo)")
    g.add_argument("--mm-por-px", type=float, help="milímetros por píxel de la imagen reducida")
    g.add_argument("--roi", type=lambda s: _numeros(s, 4, int), help="x,y,ancho,alto en la imagen reducida")
    g.add_argument("--ancho-trabajo", type=int, default=640, help="ancho al que se reduce la imagen (0: no reducir)")
    g.add_argument("--horizontal", action="store_true", help="el cordón cruza la imagen de izquierda a derecha")
    g.add_argument("--referencia-mm", type=float, help="calcula la razón fija con una pieza de este ancho y termina")
    g = ap.add_argument_group("cámara calibrada")
    g.add_argument("--calibracion", help="archivo de calibrar_camara.py")
    g.add_argument("--plano", help="archivo del plano de referencia")
    g.add_argument("--altura-mm", type=float, help="altura del plano medido sobre el de referencia (sustituye la del archivo)")
    g.add_argument("--ventana", type=lambda s: _numeros(s, 4), help="X0,Y0,ancho,largo en mm del plano")
    g.add_argument("--eje-x", type=lambda s: _numeros(s, 2), default=[1.0, 0.0], help="dirección transversal al cordón en el plano")
    g.add_argument("--res-mm-por-px", type=float, help="resolución de la vista rectificada (por defecto, la nativa)")
    g.add_argument("--altura-pared-mm", type=float, default=0.0, help="altura de capa, para corregir la pared lateral visible")
    g = ap.add_argument_group("algoritmo")
    g.add_argument("--algoritmo", choices=("kazemian", "barjuei"), default="kazemian")
    g.add_argument("--modo", choices=("fiel", "robusto"), default="robusto")
    g.add_argument("--polaridad", choices=("oscuro", "claro", "auto"),
                   help="cordón oscuro o claro respecto al fondo (por defecto: oscuro con Kazemian; "
                        "claro con Barjuei fiel y auto con Barjuei robusto)")
    g.add_argument("--descartar", type=int,
                   help="fotogramas iniciales que se descartan (por defecto 120 con Kazemian y 0 con Barjuei)")
    g.add_argument("--paso", type=int,
                   help="se procesa uno de cada tantos fotogramas (por defecto 10 con Kazemian y 1 con Barjuei)")
    g.add_argument("--objetivo-mm", type=float, help="ancho objetivo, para avisar de sobre o subextrusión")
    g.add_argument("--tolerancia", type=float, default=0.10, help="tolerancia relativa alrededor del objetivo")
    g.add_argument("--ancho-min-mm", type=float)
    g.add_argument("--ancho-max-mm", type=float)
    g = ap.add_argument_group("salida")
    g.add_argument("--csv", help="archivo CSV con una fila por fotograma procesado")
    g.add_argument("--video-salida", help="video anotado (.mp4 o .avi)")
    g.add_argument("--mostrar", action="store_true", help="muestra los fotogramas anotados en una ventana")
    g.add_argument("--max-fotogramas", type=int, default=0)
    a = ap.parse_args()

    comunes = dict(modo=a.modo, ancho_objetivo_mm=a.objetivo_mm, tolerancia_rel=a.tolerancia,
                   ancho_min_mm=a.ancho_min_mm, ancho_max_mm=a.ancho_max_mm, altura_pared_mm=a.altura_pared_mm)
    if a.algoritmo == "kazemian":
        p = ParametrosKazemian(polaridad=a.polaridad or "oscuro",
                               descartar_iniciales=120 if a.descartar is None else a.descartar,
                               paso_fotogramas=10 if a.paso is None else a.paso, **comunes)
    else:
        p = ParametrosBarjuei(polaridad=a.polaridad, descartar_iniciales=a.descartar or 0,
                              paso_fotogramas=a.paso or 1, **comunes)
    tam = a.ancho_trabajo or None

    if a.referencia_mm:
        imgs = [img for img, _ in fotogramas(a.fuente)]
        mmpx = calibrar_razon_fija(imgs, a.referencia_mm, roi=a.roi, tam_trabajo=tam, parametros=p,
                                   horizontal=a.horizontal)
        print(f"razón fija: {mmpx:.5f} mm/px  ({25.4 / mmpx:.2f} px por pulgada)")
        return

    if a.calibracion:
        if not (a.plano and a.ventana):
            sys.exit("con --calibracion hacen falta --plano y --ventana")
        cam = cargar_camara(a.calibracion)
        plano = PlanoCordon.cargar(a.plano)
        if a.altura_mm is not None:
            plano = plano.con_altura(a.altura_mm)
        rect = Rectificador(cam, plano, a.ventana[:2], a.ventana[2:], a.res_mm_por_px, a.eje_x)
        if rect.fraccion_visible < 0.98:
            print(f"AVISO: solo el {100 * rect.fraccion_visible:.0f} % de la ventana cae dentro de la imagen")
        prep = PreparadorCalibrado(rect)
        print(f"vista rectificada de {rect.ancho_px} x {rect.alto_px} px a {rect.mm_por_px:.3f} mm/px")
    else:
        if not a.mm_por_px:
            sys.exit("indique --mm-por-px (razón fija) o --calibracion, --plano y --ventana")
        prep = PreparadorRazonFija(a.mm_por_px, a.roi, tam, a.horizontal)

    monitor = MonitorExtrusion(prep, p)
    salida_csv = open(a.csv, "w", newline="", encoding="utf-8") if a.csv else None
    escritor = csv.writer(salida_csv) if salida_csv else None
    if escritor:
        escritor.writerow(["fotograma", "tiempo_s", "valido", "motivo", "ancho_fotograma_mm", "ancho_informado_mm",
                           "desviacion_mm", "n_validos", "estado", "estable", "inclinacion_grados", "halo_px"])
    video = None
    n = 0
    estado_previo = None
    for img, t in fotogramas(a.fuente):
        rep = monitor.procesar(img, t)
        if rep is None:
            continue
        n += 1
        m = rep.medida
        if escritor:
            escritor.writerow([rep.indice, f"{t:.3f}", int(m.valido), m.motivo,
                               f"{m.ancho_mm:.3f}" if m.valido else "",
                               f"{rep.ancho_mm:.3f}" if rep.ancho_mm is not None else "",
                               f"{rep.desviacion_mm:.3f}" if rep.desviacion_mm is not None else "",
                               rep.n_validos, rep.estado, int(rep.estable), f"{m.inclinacion_grados:.2f}",
                               f"{getattr(m, 'halo_px', 0.0):.2f}"])
        if rep.estado != estado_previo:
            w = f"{rep.ancho_mm:.1f} mm" if rep.ancho_mm is not None else "--"
            print(f"fotograma {rep.indice:6d}  t = {t:8.2f} s  ancho {w:>9s}  estado: {rep.estado}")
            estado_previo = rep.estado
        if a.video_salida or a.mostrar:
            vis = dibujar_reporte(img, rep, prep)
            if a.video_salida:
                if video is None:
                    cc = cv2.VideoWriter_fourcc(*("mp4v" if a.video_salida.lower().endswith(".mp4") else "MJPG"))
                    video = cv2.VideoWriter(a.video_salida, cc, 10.0, (vis.shape[1], vis.shape[0]))
                video.write(vis)
            if a.mostrar:
                cv2.imshow("ancho del cordon", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        if a.max_fotogramas and n >= a.max_fotogramas:
            break
    if salida_csv:
        salida_csv.close()
    if video is not None:
        video.release()
    print(f"{n} fotogramas procesados." + (f" CSV: {a.csv}" if a.csv else ""))
    if n == 0:
        print(f"Ningún fotograma llegó a procesarse: se descartan los {p.descartar_iniciales} primeros y se procesa "
              f"uno de cada {p.paso_fotogramas}. Con imágenes sueltas use --descartar 0 --paso 1.")


if __name__ == "__main__":
    main()
