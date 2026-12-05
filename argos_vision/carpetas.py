"""Carpetas de archivos del proyecto y dónde va cada cosa.

Todas cuelgan de la raíz del repositorio y siguen el mismo estándar de nombres
(«archivos» + lo que guardan, en camelCase):

* ``archivosEntrada/``: lo que viene de la máquina. ``videos/`` (los videos de la
  impresión que se miden) y ``calibracion/`` (fotos y videos del tablero; los usa el
  repositorio CalibracionDeCamara).
* ``archivosFotogramas/``: los fotogramas sacados de un video, una carpeta por video.
* ``archivosIntermedios/``: lo que se produce a mitad de camino: las imágenes de cada
  etapa del procesamiento, la tabla de todas las estaciones y los conjuntos de
  entrenamiento de PerfilNet. Una carpeta por corrida.
* ``archivosSalida/``: los resultados de cada corrida: video anotado, tabla de anchos,
  gráficas, mosaico y resumen. Una carpeta por corrida, con el mismo nombre que su
  carpeta de intermedios.
* ``archivosModelo/``: los pesos entrenados de PerfilNet.

Los archivos de datos no se suben a GitHub (son grandes); las carpetas sí, con un
``LEEME.md`` que explica qué va en cada una.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "archivosEntrada"
VIDEOS = ENTRADA / "videos"
CALIBRACION = ENTRADA / "calibracion"
FOTOGRAMAS = RAIZ / "archivosFotogramas"
INTERMEDIOS = RAIZ / "archivosIntermedios"
SALIDA = RAIZ / "archivosSalida"
MODELOS = RAIZ / "archivosModelo"
MODELO_PERFILNET = MODELOS / "perfilnet.npz"

EXT_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".h264", ".m4v"}
EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def resolver_entrada(fuente: str) -> str:
    """Busca ``fuente`` tal cual y, si no existe, en las carpetas de entrada y de fotogramas.

    Así basta con escribir ``videoAncho1.mp4`` en vez de ``archivosEntrada/videos/videoAncho1.mp4``.
    Las direcciones de cámaras (``rtsp://...``) y los patrones con ``*`` se devuelven igual.
    """
    if "://" in fuente or any(c in fuente for c in "*?["):
        return fuente
    p = Path(fuente)
    if p.exists():
        return str(p)
    for base in (VIDEOS, ENTRADA, FOTOGRAMAS, RAIZ):
        q = base / fuente
        if q.exists():
            return str(q)
    return fuente


def nombre_base(fuente: str) -> str:
    """Nombre corto de la fuente para nombrar carpetas: ``videoAncho1`` para ``.../videoAncho1.mp4``."""
    if "://" in fuente:
        return "camara"
    p = Path(fuente.replace("*", "").replace("?", ""))
    nombre = p.stem if p.suffix.lower() in EXT_VIDEO | EXT_IMAGEN else p.name or p.parent.name
    return re.sub(r"[^A-Za-z0-9_-]+", "", nombre) or "fuente"


def nombre_corrida(fuente: str, etiqueta: str) -> str:
    """``AAAAMMDD_HHMMSS_<fuente>_<etiqueta>``: se ordenan solas por fecha en el explorador."""
    return f"{_dt.datetime.now():%Y%m%d_%H%M%S}_{nombre_base(fuente)}_{etiqueta}"


def carpetas_corrida(nombre: str, salida: Path | None = None, intermedios: Path | None = None):
    """Crea y devuelve ``(archivosSalida/<nombre>, archivosIntermedios/<nombre>)``."""
    s = Path(salida or SALIDA) / nombre
    i = Path(intermedios or INTERMEDIOS) / nombre
    s.mkdir(parents=True, exist_ok=True)
    i.mkdir(parents=True, exist_ok=True)
    return s, i
