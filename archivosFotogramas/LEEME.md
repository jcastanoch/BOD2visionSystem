# archivosFotogramas

Fotogramas sacados de los videos, una carpeta por video (`archivosFotogramas/videoAncho1/f000300.jpg`, con el número del fotograma en el nombre). Los crean:

* `scripts/extraer_fotogramas.py`, que además deja `00_contacto.jpg`, una hoja con todos los fotogramas en miniatura;
* `scripts/medir_ancho.py --guardar-fotogramas`, que guarda cada fotograma que mide.

Una carpeta de fotogramas también se puede medir: `py -3.12 scripts/medir_ancho.py archivosFotogramas/videoAncho1 --cada 1`.
