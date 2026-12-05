"""Una corrida: medir el ancho en todos los fotogramas de una fuente y dejar sus resultados.

Cada corrida tiene un nombre (``AAAAMMDD_HHMMSS_<fuente>_<métodos>``) y dos carpetas con
ese nombre:

``archivosSalida/<corrida>/`` (lo que se mira):

* ``video_anotado.mp4``: cada fotograma procesado con el ancho estimado, la medida de
  cada método y las estaciones dibujadas sobre el cordón.
* ``anchos.csv``: una fila por fotograma (medida, motivo de rechazo y tiempo de cada
  método, y el ancho estimado).
* ``resumen.txt``: cobertura, estadísticas y tiempos, en palabras.
* ``mosaico_fotogramas.jpg``: una muestra de fotogramas anotados repartidos por el video.
* Las gráficas de :mod:`argos_vision.graficas` y ``00_tablero.png``, que las junta.

``archivosIntermedios/<corrida>/`` (lo que se produjo a mitad de camino):

* ``etapas/f000123/``: para algunos fotogramas, una imagen por etapa del procesamiento
  (ver :func:`argos_vision.visual.imagenes_etapas`) y ``00_mosaico.jpg`` con todas.
* ``estaciones.csv``: cada estación de cada fotograma con su posición, dirección y lectura.
* ``parametros.json``: los parámetros con que se corrió, para poder repetirla.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import graficas, perfilnet, rasgado
from .carpetas import MODELO_PERFILNET, carpetas_corrida, nombre_corrida
from .fuentes import Fuente, guardar_fotograma
from .rasgado import MOTIVOS, ParametrosRasgado
from .visual import anotar, imagenes_etapas, mosaico


class Estimador:
    """Ancho estimado = mediana de las últimas ``n`` medidas válidas, siempre que la más
    antigua no tenga más de ``max_edad`` fotogramas procesados (si no, "sin datos")."""

    def __init__(self, n=10, max_edad=60):
        self.n, self.max_edad, self.k, self.hist = n, max_edad, 0, []

    def agregar(self, ancho):
        self.k += 1
        if ancho is not None:
            self.hist.append((self.k, ancho))
        self.hist = [(k, w) for k, w in self.hist[-self.n:] if self.k - k <= self.max_edad]
        return float(np.median([w for _, w in self.hist])) if self.hist else None


def medir(metodo, imagen, par, red=None, diag=None):
    if metodo == "rasgado":
        return rasgado.medir_fotograma(imagen, par, diag=diag)
    return perfilnet.medir_fotograma(imagen, red, par, diag=diag)


def correr(fuente: str, metodos=("perfilnet", "rasgado"), *, cada=5, desde=0, maximo=0, etapas_cada=50,
           max_etapas=30, video=True, guardar_fotogramas=False, objetivo_mm=50.0, ventana=10,
           modelo=None, parametros: dict | None = None, nombre=None, salida=None, intermedios=None,
           informar=print):
    """Procesa ``fuente`` con ``metodos`` (el primero es el principal: da el ancho estimado).

    * ``cada``, ``desde``, ``maximo``: uno de cada ``cada`` fotogramas, a partir de
      ``desde``, hasta ``maximo`` procesados (0: todos).
    * ``etapas_cada``: guarda las imágenes de las etapas cada tantos fotogramas
      procesados (0: nunca), como mucho ``max_etapas`` fotogramas.
    * ``guardar_fotogramas``: guarda también cada fotograma procesado, sin anotar, en
      ``archivosFotogramas/<fuente>/``.
    * ``parametros``: cambios a :class:`ParametrosRasgado` (``paso_mm``, ``n_surcos``, ``boquilla``...).

    Devuelve ``(carpeta_salida, carpeta_intermedios, filas)``.
    """
    metodos = list(metodos)
    for m in metodos:
        if m not in ("perfilnet", "rasgado"):
            raise ValueError(f"método desconocido: {m!r}")
    src = Fuente(fuente)
    etiqueta = "-".join(metodos)
    nombre = nombre or nombre_corrida(src.ruta, etiqueta)
    d_sal, d_int = carpetas_corrida(nombre, salida, intermedios)
    cambios = dict(parametros or {})
    pars = {"rasgado": ParametrosRasgado(**cambios),
            "perfilnet": ParametrosRasgado(**{"franja_curva": True, **cambios})}
    red = None
    if "perfilnet" in metodos:
        modelo = Path(modelo or MODELO_PERFILNET)
        red = perfilnet.PerfilNet.cargar(str(modelo))
    with open(d_int / "parametros.json", "w", encoding="utf-8") as f:
        json.dump(dict(fuente=src.ruta, metodos=metodos, cada=cada, desde=desde, maximo=maximo,
                       objetivo_mm=objetivo_mm, ventana=ventana, modelo=str(modelo) if red else None,
                       parametros={m: asdict(pars[m]) for m in metodos}), f, indent=2, ensure_ascii=False)

    informar(f"Corrida {nombre}")
    informar(f"  fuente: {src.ruta}" + (f" ({src.total} fotogramas" + (f", {src.fps:.0f} fps)" if src.fps else ")")
                                        if src.total else ""))
    informar(f"  salida: {d_sal}")
    informar(f"  intermedios: {d_int}")

    estimador = Estimador(ventana)
    escritor = None
    filas, muestras = [], []
    f_est = open(d_int / "estaciones.csv", "w", newline="", encoding="utf-8")
    w_est = csv.writer(f_est)
    w_est.writerow(["fotograma", "metodo", "x_px", "y_px", "angulo_normal_grados", "lectura_valida", "ancho_mm",
                    "paso_px", "en_consenso", "motivo"])
    n_etapas = 0
    k = -1
    try:
        for k, (n, t, im) in enumerate(src.fotogramas(cada, desde, maximo)):
            con_etapas = etapas_cada and k % etapas_cada == 0 and n_etapas < max_etapas
            fila = dict(fotograma=n, tiempo_s="" if t is None else f"{t:.2f}")
            res, diags = {}, {}
            for m in metodos:
                diag = {}
                t0 = time.perf_counter()
                r = medir(m, im, pars[m], red, diag)
                ms = 1000 * (time.perf_counter() - t0)
                res[m], diags[m] = r, diag
                fila.update({f"{m}_valido": int(r.valido), f"{m}_motivo": r.motivo,
                             f"{m}_ancho_mm": f"{r.ancho_mm:.2f}" if r.valido else "",
                             f"{m}_desviacion_mm": f"{r.desviacion_mm:.2f}" if r.valido else "",
                             f"{m}_paso_px": f"{r.esp_px:.2f}" if r.valido else "",
                             f"{m}_estaciones": r.n_estaciones, f"{m}_ms": f"{ms:.1f}"})
                _escribir_estaciones(w_est, n, m, diag, r)
            p = res[metodos[0]]
            est = estimador.agregar(p.ancho_mm if p.valido else None)
            fila["ancho_estimado_mm"] = f"{est:.2f}" if est is not None else ""
            filas.append(fila)
            otro = res[metodos[1]] if len(metodos) > 1 else None
            anotado = anotar(im, p, otro, n, t, est, objetivo_mm)
            if video:
                if escritor is None:
                    fps = min(30.0, max(5.0, (src.fps or 10.0 * cada) / cada))
                    escritor = cv2.VideoWriter(str(d_sal / "video_anotado.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                               fps, (anotado.shape[1], anotado.shape[0]))
                escritor.write(anotado)
            if guardar_fotogramas:
                guardar_fotograma(im, src.nombre, n)
            if con_etapas:
                _guardar_etapas(d_int / "etapas" / f"f{n:06d}", im, {m: (res[m], diags[m]) for m in metodos}, anotado)
                n_etapas += 1
            muestras.append((n, anotado if k % 10 == 0 else None))
            informar(f"  f{n:06d}  " + "   ".join(
                f"{m}: " + (f"{res[m].ancho_mm:5.1f} mm" if res[m].valido else f"rechazado ({res[m].motivo})")
                for m in metodos) + (f"   estimado {est:.1f} mm" if est is not None else ""))
    finally:
        f_est.close()
        if escritor is not None:
            escritor.release()

    if not filas:
        informar("No se procesó ningún fotograma.")
        return d_sal, d_int, filas
    _escribir_csv(d_sal / "anchos.csv", filas)
    _mosaico_fotogramas(d_sal / "mosaico_fotogramas.jpg", [im for _, im in muestras if im is not None])
    graficas.todas(filas, metodos, objetivo_mm, d_sal)
    resumen = _resumen(nombre, src, filas, metodos, objetivo_mm, n_etapas, d_sal, d_int)
    (d_sal / "resumen.txt").write_text(resumen, encoding="utf-8")
    informar("")
    informar(resumen)
    return d_sal, d_int, filas


def _escribir_estaciones(w, n, metodo, diag, res):
    en_cons = {e.punto for e in res.estaciones}
    for lec in diag.get("lecturas", []):
        x, y = lec["punto"]
        ang = float(np.degrees(np.arctan2(lec["normal"][1], lec["normal"][0])))
        if "lectura" in lec:
            lt = lec["lectura"]
            ok, ancho, paso, motivo = lt.ancho_mm is not None, lt.ancho_mm, lt.esp_px, lt.motivo
        else:
            r = lec["resultado"]
            ok, motivo = r is not None, lec["motivo"]
            ancho, paso = (r[0], r[2]) if r is not None else (None, float("nan"))
        w.writerow([n, metodo, x, y, f"{ang:.1f}", int(ok), f"{ancho:.2f}" if ok else "",
                    f"{paso:.2f}" if np.isfinite(paso) else "", int((x, y) in en_cons), motivo])


def _guardar_etapas(carpeta: Path, imagen, medidas, anotado):
    carpeta.mkdir(parents=True, exist_ok=True)
    ims = imagenes_etapas(imagen, medidas, anotado)
    for nombre, im in ims:
        cv2.imwrite(str(carpeta / nombre), im)
    cv2.imwrite(str(carpeta / "00_mosaico.jpg"), mosaico([im for _, im in ims], columnas=3, ancho_celda=560))


def _escribir_csv(ruta, filas):
    claves = []
    for f in filas:
        claves += [c for c in f if c not in claves]
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=claves)
        w.writeheader()
        w.writerows(filas)


def _mosaico_fotogramas(ruta, imagenes, maximo=12):
    if not imagenes:
        return
    idx = np.linspace(0, len(imagenes) - 1, min(maximo, len(imagenes))).round().astype(int)
    sel = [imagenes[i] for i in sorted(set(idx))]
    cv2.imwrite(str(ruta), mosaico(sel, columnas=3, ancho_celda=640))


def _resumen(nombre, src, filas, metodos, objetivo_mm, n_etapas, d_sal, d_int):
    n = len(filas)
    lin = [f"Corrida {nombre}", f"Fuente: {src.ruta}", f"Fotogramas procesados: {n}", ""]
    for m in metodos:
        w = np.array([float(f[f"{m}_ancho_mm"]) for f in filas if f[f"{m}_valido"]])
        ms = np.array([float(f[f"{m}_ms"]) for f in filas])
        nombre_m = "PerfilNet" if m == "perfilnet" else "Rasgado"
        lin.append(f"{nombre_m}{' (principal)' if m == metodos[0] else ''}:")
        lin.append(f"  con medida: {len(w)} de {n} ({100 * len(w) / n:.0f} %)")
        if len(w):
            lin.append(f"  ancho: mediana {np.median(w):.1f} mm, media {w.mean():.1f} mm, desviación {w.std():.1f} mm, "
                       f"de {w.min():.1f} a {w.max():.1f} mm")
            if objetivo_mm:
                fuera = np.mean(np.abs(w - objetivo_mm) > 0.1 * objetivo_mm)
                lin.append(f"  respecto al objetivo ({objetivo_mm:.0f} mm): media {w.mean() - objetivo_mm:+.1f} mm; "
                           f"{100 * fuera:.1f} % de las medidas a más de 10 % del objetivo")
        for clave, txt in MOTIVOS.items():
            c = sum(f[f"{m}_motivo"] == clave for f in filas)
            if c:
                lin.append(f"  rechazados por «{txt}»: {c}")
        lin.append(f"  tiempo: mediana {np.median(ms):.0f} ms por fotograma")
        lin.append("")
    if set(metodos) >= {"perfilnet", "rasgado"}:
        ambos = [f for f in filas if f["perfilnet_valido"] and f["rasgado_valido"]]
        lin.append(f"Medidos por los dos: {len(ambos)}; solo PerfilNet: "
                   f"{sum(f['perfilnet_valido'] and not f['rasgado_valido'] for f in filas)}; solo rasgado: "
                   f"{sum(f['rasgado_valido'] and not f['perfilnet_valido'] for f in filas)}")
        if ambos:
            d = np.array([float(f["perfilnet_ancho_mm"]) - float(f["rasgado_ancho_mm"]) for f in ambos])
            lin.append(f"Diferencia PerfilNet - rasgado: media {d.mean():+.2f} mm, |dif.| mediana "
                       f"{np.median(np.abs(d)):.2f} mm, p90 {np.percentile(np.abs(d), 90):.2f} mm")
        lin.append("")
    lin.append(f"Resultados en {d_sal}")
    lin.append(f"Etapas de {n_etapas} fotogramas y tabla de estaciones en {d_int}")
    return "\n".join(lin) + "\n"

