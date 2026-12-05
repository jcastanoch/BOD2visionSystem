"""Medición del ancho del cordón de concreto con la cámara oblicua del cabezal de la BOD2.

Dos métodos, que comparten las etapas de búsqueda:

* :mod:`argos_vision.rasgado`   -- método de rasgado: lee las ranuras que deja la boquilla
  sobre el cordón y las usa como regla (sin calibrar la cámara).
* :mod:`argos_vision.perfilnet` -- PerfilNet: las mismas estaciones, pero una red 1D de
  5363 parámetros lee cada perfil (el método principal).

Y lo que los rodea:

* :mod:`argos_vision.carpetas` -- dónde va cada archivo (archivosEntrada, archivosSalida...).
* :mod:`argos_vision.fuentes`  -- fotogramas de un video, una carpeta o la cámara.
* :mod:`argos_vision.corrida`  -- una corrida completa con todas sus salidas.
* :mod:`argos_vision.visual`   -- fotograma anotado e imágenes de cada etapa.
* :mod:`argos_vision.graficas` -- gráficas de una corrida.
"""

from .rasgado import ParametrosRasgado, Resultado, Estacion, MOTIVOS
from .perfilnet import PerfilNet
from .corrida import correr, Estimador

__all__ = ["ParametrosRasgado", "Resultado", "Estacion", "MOTIVOS", "PerfilNet", "correr", "Estimador"]
__version__ = "1.0.0"
