#!/usr/bin/env python3
"""Mide el ancho del cordón en un video (o en una carpeta de fotogramas) y deja todos sus resultados.

Uso más simple (con el video en archivosEntrada/videos/):

    py -3.12 scripts/medir_ancho.py videoAncho1.mp4

Mide con PerfilNet (el método principal, que da el «ancho estimado») y con rasgado, y deja:

* en archivosSalida/<corrida>/: video_anotado.mp4, anchos.csv, resumen.txt, las gráficas,
  00_tablero.png y mosaico_fotogramas.jpg;
* en archivosIntermedios/<corrida>/: etapas/ (una imagen por etapa del procesamiento para
  algunos fotogramas), estaciones.csv y parametros.json.

<corrida> es AAAAMMDD_HHMMSS_<video>_<métodos>, así que cada corrida queda aparte.

Opciones útiles:

    --metodo perfilnet|rasgado|ambos   qué métodos correr (por defecto, ambos)
    --cada 5                           procesa uno de cada 5 fotogramas
    --desde 19750 --max-fotogramas 200 un tramo del video
    --etapas-cada 50                   imágenes de las etapas cada 50 fotogramas procesados (0: ninguna)
    --guardar-fotogramas               guarda además los fotogramas sin anotar en archivosFotogramas/<video>/
"""
import argparse
import sys

import _ruta  # noqa: F401

from argos_vision.corrida import correr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente", help="video, carpeta de fotogramas, patrón \"carpeta/*.jpg\" o rtsp://...; "
                                   "si no se encuentra tal cual, se busca en archivosEntrada/videos/")
    ap.add_argument("--metodo", choices=("ambos", "perfilnet", "rasgado"), default="ambos")
    ap.add_argument("--cada", type=int, default=5, help="procesa uno de cada N fotogramas (por defecto 5)")
    ap.add_argument("--desde", type=int, default=0, help="primer fotograma")
    ap.add_argument("--max-fotogramas", type=int, default=0, help="cuántos procesar (0: todos)")
    ap.add_argument("--etapas-cada", type=int, default=50,
                    help="guarda las imágenes de las etapas cada N fotogramas procesados (0: nunca)")
    ap.add_argument("--max-etapas", type=int, default=30, help="como mucho, etapas de tantos fotogramas")
    ap.add_argument("--sin-video", action="store_true", help="no escribe video_anotado.mp4 (más rápido)")
    ap.add_argument("--guardar-fotogramas", action="store_true",
                    help="guarda cada fotograma procesado, sin anotar, en archivosFotogramas/<video>/")
    ap.add_argument("--objetivo-mm", type=float, default=50.0, help="ancho objetivo del cordón")
    ap.add_argument("--ventana", type=int, default=10, help="medidas válidas que promedia el ancho estimado")
    ap.add_argument("--paso-mm", type=float, default=10.0, help="separación real entre ranuras de la boquilla")
    ap.add_argument("--surcos", type=int, default=4, help="ranuras interiores que deja la boquilla")
    ap.add_argument("--boquilla", default="0.182,0.639",
                    help="punto de depósito como fracción del ancho y del alto del fotograma")
    ap.add_argument("--modelo", help="pesos de PerfilNet (por defecto archivosModelo/perfilnet.npz)")
    ap.add_argument("--nombre", help="nombre de la corrida (por defecto, fecha, video y métodos)")
    a = ap.parse_args()

    metodos = ("perfilnet", "rasgado") if a.metodo == "ambos" else (a.metodo,)
    bx, by = (float(v) for v in a.boquilla.split(","))
    try:
        correr(a.fuente, metodos, cada=a.cada, desde=a.desde, maximo=a.max_fotogramas, etapas_cada=a.etapas_cada,
               max_etapas=a.max_etapas, video=not a.sin_video, guardar_fotogramas=a.guardar_fotogramas,
               objetivo_mm=a.objetivo_mm, ventana=a.ventana, modelo=a.modelo, nombre=a.nombre,
               parametros=dict(paso_mm=a.paso_mm, n_surcos=a.surcos, boquilla=(bx, by)))
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
