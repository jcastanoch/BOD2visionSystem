#!/usr/bin/env python3
"""Genera el conjunto de entrenamiento de PerfilNet a partir de un video, sin etiquetar a mano.

    py -3.12 scripts/generar_datos_perfilnet.py videoAncho1.mp4

Las etiquetas salen del método de rasgado (``argos_vision/rasgado.py``): en cada
fotograma que ese método acepta (consenso de al menos 4 estaciones), cada estación del
consenso aporta un perfil transversal con sus dos bordes y sus ranuras ya localizados a
subpíxel. Son pseudo-etiquetas: la red aprende lo que el método de rasgado ve en los
casos claros, y el aumento de datos (``argos_vision/perfilnet.py``) le enseña a verlo
también con ruido, desenfoque, poco contraste, otra escala u oclusiones.

Los ejemplos negativos (perfil sin cordón: piso, boquilla, personas) se toman en puntos
de la misma imagen con rasgado muy bajo y orientación al azar.

Deja en archivosIntermedios/entrenamiento/:

* ``perfiles_<video>.npz``: los perfiles, sus líneas y el fotograma de cada uno;
* ``muestras_<video>.png``: algunos perfiles positivos con sus etiquetas y algunos negativos.
"""
import argparse
import sys
from pathlib import Path

import _ruta  # noqa: F401
import cv2
import numpy as np

from argos_vision.carpetas import INTERMEDIOS
from argos_vision.fuentes import Fuente
from argos_vision.rasgado import ParametrosRasgado, _franja, _franjas_utiles, mapa_rasgado, medir_fotograma


def figura_muestras(X, lin, ruta, rng, n_pos=12, n_neg=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = np.where(~np.isnan(lin).any(1))[0]
    neg = np.where(np.isnan(lin).any(1))[0]
    sel = list(rng.choice(pos, min(n_pos, len(pos)), replace=False)) + list(rng.choice(neg, min(n_neg, len(neg)), replace=False))
    if not sel:
        return
    cols = 4
    filas = (len(sel) + cols - 1) // cols
    fig, axs = plt.subplots(filas, cols, figsize=(14, 2.0 * filas), squeeze=False, dpi=90)
    for k, i in enumerate(sel):
        ax = axs[k // cols][k % cols]
        ax.plot(X[i], color="0.3", lw=1)
        if not np.isnan(lin[i]).any():
            for j, u in enumerate(lin[i]):
                ax.axvline(u, color="tab:purple" if j in (0, len(lin[i]) - 1) else "tab:red", lw=1, ls="--")
            ax.set_title("positivo (bordes morados, ranuras rojas)", fontsize=8)
        else:
            ax.set_title("negativo (sin cordón)", fontsize=8, color="0.4")
        ax.tick_params(labelsize=6)
    for k in range(len(sel), filas * cols):
        axs[k // cols][k % cols].axis("off")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="video (si no se encuentra tal cual, se busca en archivosEntrada/videos/)")
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--negativos", type=int, default=4, help="perfiles negativos por fotograma")
    ap.add_argument("--desde", type=int, default=0, help="primer fotograma")
    ap.add_argument("--max-fotogramas", type=int, default=0, help="cuántos procesar (0: todos)")
    ap.add_argument("--salida", help="archivo .npz (por defecto archivosIntermedios/entrenamiento/perfiles_<video>.npz)")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    try:
        src = Fuente(a.video)
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")
    salida = Path(a.salida) if a.salida else INTERMEDIOS / "entrenamiento" / f"perfiles_{src.nombre}.npz"
    salida.parent.mkdir(parents=True, exist_ok=True)

    par = ParametrosRasgado()
    rng = np.random.default_rng(a.semilla)
    X, lineas, fot, es_pos = [], [], [], []
    leidos = validos = 0
    for n, _, im in src.fotogramas(a.cada, a.desde, a.max_fotogramas):
        leidos += 1
        r = medir_fotograma(im, par)
        h0, w0 = im.shape[:2]
        g = cv2.cvtColor(cv2.resize(im, (round(w0 * r.escala), round(h0 * r.escala)), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if r.valido:
            validos += 1
            for e in r.estaciones:
                us, s = _franja(g, e.punto, e.normal, par.semiancho_perfil, par.semilargo_perfil)
                X.append(s.mean(0))
                lineas.append(np.array(e.lineas, np.float32) - us[0])  # índice dentro del perfil
                fot.append(n)
                es_pos.append(True)
        # negativos: rasgado muy bajo
        util = _franjas_utiles(g)
        H, W = g.shape
        x0, y0, x1, y1 = par.zona_texto
        util[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = False
        m, _ = mapa_rasgado(g, util, par)
        lim = par.semiancho_perfil + 2
        ys, xs = np.where((m < 0.05) & util)
        dentro = (xs > lim) & (xs < W - lim) & (ys > lim) & (ys < H - lim)
        ys, xs = ys[dentro], xs[dentro]
        for k in rng.choice(len(xs), min(a.negativos, len(xs)), replace=False) if len(xs) else []:
            ang = rng.uniform(0, np.pi)
            _, s = _franja(g, (int(xs[k]), int(ys[k])), np.array([np.cos(ang), np.sin(ang)]),
                           par.semiancho_perfil, par.semilargo_perfil)
            if np.isnan(s).any():
                continue
            X.append(s.mean(0))
            lineas.append(np.zeros(0, np.float32))
            fot.append(n)
            es_pos.append(False)
        if leidos % 100 == 0:
            print(f"fotograma {n}: {validos} aceptados, {sum(es_pos)} perfiles positivos, {len(X)} en total", flush=True)
    L = 2 * par.semiancho_perfil + 1
    lin = np.full((len(X), par.n_surcos + 2), np.nan, np.float32)
    for i, l in enumerate(lineas):
        if len(l):
            lin[i] = l
    X = np.array(X, np.float32).reshape(-1, L)
    np.savez_compressed(salida, perfiles=X, lineas=lin, fotograma=np.array(fot), positivo=np.array(es_pos))
    muestras = salida.with_name(salida.stem.replace("perfiles_", "muestras_") + ".png")
    figura_muestras(X, lin, muestras, rng)
    print(f"{leidos} fotogramas leídos, {validos} aceptados por el método de rasgado; "
          f"{sum(es_pos)} perfiles positivos y {len(X) - sum(es_pos)} negativos en {salida}")
    print(f"muestras dibujadas en {muestras}")


if __name__ == "__main__":
    main()
