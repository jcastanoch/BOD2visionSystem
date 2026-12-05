"""Una corrida completa sobre un video sintético pequeño: que deje todas sus salidas."""
import csv

import cv2
import numpy as np

from argos_vision.carpetas import nombre_base, resolver_entrada
from argos_vision.corrida import Estimador, correr
from argos_vision.fuentes import Fuente


def _video(ruta, n=12):
    rng = np.random.default_rng(0)
    w = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), 10, (480, 270))
    for _ in range(n):
        im = rng.normal(140, 12, (270, 480, 3)).clip(0, 255).astype(np.uint8)
        cv2.line(im, (40, 200), (300, 120), (60, 60, 60), 3)
        w.write(im)
    w.release()


def test_corrida_deja_todas_las_salidas(tmp_path):
    video = tmp_path / "prueba.mp4"
    _video(video)
    sal, inter, filas = correr(str(video), ("perfilnet", "rasgado"), cada=2, etapas_cada=2, max_etapas=2,
                               salida=tmp_path / "archivosSalida", intermedios=tmp_path / "archivosIntermedios",
                               nombre="corrida", informar=lambda *_: None)
    assert len(filas) == 6
    for f in ("video_anotado.mp4", "anchos.csv", "resumen.txt", "00_tablero.png", "grafica_ancho_tiempo.png",
              "grafica_rechazos.png", "grafica_comparacion.png", "mosaico_fotogramas.jpg"):
        assert (sal / f).exists(), f
    for f in ("estaciones.csv", "parametros.json"):
        assert (inter / f).exists(), f
    etapas = sorted((inter / "etapas").iterdir())
    assert len(etapas) == 2
    assert (etapas[0] / "01_entrada.jpg").exists() and (etapas[0] / "00_mosaico.jpg").exists()
    with open(sal / "anchos.csv", encoding="utf-8") as fh:
        fila = next(csv.DictReader(fh))
    assert {"perfilnet_valido", "rasgado_motivo", "ancho_estimado_mm"} <= set(fila)


def test_fuente_carpeta_ignora_hojas_de_contacto(tmp_path):
    for nombre in ("f000000.jpg", "f000005.jpg", "00_contacto.jpg"):
        cv2.imwrite(str(tmp_path / nombre), np.zeros((20, 20, 3), np.uint8))
    src = Fuente(str(tmp_path))
    assert [n for n, _, _ in src.fotogramas()] == [0, 5]


def test_nombres():
    assert nombre_base("archivosEntrada/videos/videoAncho1.mp4") == "videoAncho1"
    assert nombre_base("rtsp://usuario@192.168.1.200:554/x") == "camara"
    assert resolver_entrada("no_existe.mp4") == "no_existe.mp4"


def test_estimador_olvida_medidas_viejas():
    e = Estimador(n=3, max_edad=2)
    assert e.agregar(50.0) == 50.0
    e.agregar(None)
    e.agregar(None)
    assert e.agregar(None) is None
