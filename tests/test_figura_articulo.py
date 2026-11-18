"""Prueba con fotogramas reales: la figura 5 de Kazemian et al. (2019).

La figura muestra tres fotogramas de la cámara de los autores con el ancho que
midió su sistema: 2.2, 1.5 y 1.3 pulgadas. Aquí se extrae la figura del PDF del
proyecto y se mide el tramo de cordón que queda por encima del recuadro verde.
Como el tramo no es el mismo que midieron ellos, solo se exige que el orden y las
proporciones coincidan de forma aproximada.
"""
import io
import os

import numpy as np
import pytest

from argos_vision.kazemian import ParametrosKazemian, medir_fotograma

PDF = os.environ.get("ARGOS_PDF_KAZEMIAN",
                     "/mnt/project-files/fuentes/articulos/kazemian-2019-computer-vision-extrusion.pdf")
PANELES = {"2.2": (0, 455), "1.5": (610, 1055), "1.3": (1200, 1660)}      # columnas de cada fotograma en la figura


def figura5():
    pypdf = pytest.importorskip("pypdf")
    cv2 = pytest.importorskip("cv2")
    if not os.path.exists(PDF):
        pytest.skip("no está el PDF del artículo")
    pagina = pypdf.PdfReader(PDF).pages[3]
    for im in pagina.images:
        datos = np.frombuffer(im.data, np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        if img is not None and img.shape[:2] == (615, 1660):
            return img
    pytest.skip("no se encontró la figura 5 en el PDF")


@pytest.mark.parametrize("modo", ["fiel", "robusto"])
def test_figura_5_del_articulo(modo):
    import cv2

    img = figura5()
    anchos = {}
    for etiqueta, (x0, x1) in PANELES.items():
        gris = cv2.cvtColor(img[8:128, x0:x1], cv2.COLOR_BGR2GRAY)
        m = medir_fotograma(gris, 1.0, ParametrosKazemian(modo=modo))
        assert m.valido, f"{etiqueta} in: {m.motivo}"
        anchos[etiqueta] = m.ancho_px
    assert anchos["2.2"] > anchos["1.5"] > anchos["1.3"]
    assert abs(anchos["2.2"] / anchos["1.5"] - 2.2 / 1.5) < 0.15 * 2.2 / 1.5
    assert abs(anchos["1.3"] / anchos["1.5"] - 1.3 / 1.5) < 0.15 * 1.3 / 1.5
    # con los 42 px por pulgada del artículo, los anchos caen cerca de las etiquetas
    for etiqueta, a in anchos.items():
        assert abs(a / 42.0 - float(etiqueta)) < 0.2
