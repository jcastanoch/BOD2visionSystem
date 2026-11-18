"""Visión por computador para medir el ancho del cordón de concreto (proyecto Argos Printer).

Módulos:

* :mod:`argos_vision.modelo_camara`  -- modelo de cámara de la entrega 1 y rotaciones.
* :mod:`argos_vision.optimizacion`   -- Levenberg-Marquardt con restricciones.
* :mod:`argos_vision.calibracion`    -- calibración de Zhang, problema (P1).
* :mod:`argos_vision.rectificacion`  -- plano del cordón y vista métrica.
* :mod:`argos_vision.kazemian`       -- medición del ancho de Kazemian et al. (2019) y monitor de la secuencia.
* :mod:`argos_vision.barjuei`        -- medición del ancho de Barjuei et al. (2022) y ajuste de dos rectas paralelas.
* :mod:`argos_vision.sintetico`      -- imágenes sintéticas con verdad conocida, para probar.
"""

from .modelo_camara import Camara
from .calibracion import calibrar, calibrar_imagenes, estimar_pose, puntos_tablero, detectar_esquinas, cargar_camara, Cotas
from .rectificacion import PlanoCordon, Rectificador
from .kazemian import (ParametrosKazemian, MedidaFotograma, medir_fotograma, PreparadorRazonFija,
                       PreparadorCalibrado, MonitorExtrusion, Reporte, dibujar_reporte, calibrar_razon_fija)
from .barjuei import ParametrosBarjuei, MedidaBarjuei, medir_fotograma_barjuei, ajustar_rectas_paralelas

__version__ = "0.2.0"
