#!/usr/bin/env python3
"""Entrena PerfilNet (``argos_vision/perfilnet.py``) con el conjunto de ``generar_datos_perfilnet.py``.

    py -3.12 scripts/entrenar_perfilnet.py archivosIntermedios/entrenamiento/perfiles_videoAncho1.npz

Solo usa NumPy: entrena en la CPU de un portátil en unos 15 minutos. La separación entre
entrenamiento y prueba es temporal (el último 20 % de los fotogramas queda para prueba),
para que los perfiles de prueba no sean casi copias de los de entrenamiento.

El modelo nuevo se guarda en ``archivosModelo/perfilnet_<fecha>.npz``; el modelo en uso,
``archivosModelo/perfilnet.npz``, no se toca (para usar el nuevo, páselo con
``--modelo`` a ``medir_ancho.py`` o renómbrelo). En
``archivosSalida/<fecha>_entrenamiento_perfilnet/`` quedan:

* ``curva_perdida.png``: la pérdida por época y, cada 5 épocas, los perfiles de prueba leídos;
* ``ejemplos_prueba.png``: perfiles de prueba con lo que ve la red y la etiqueta;
* ``errores_prueba.png``: histograma del error en mm frente a la etiqueta;
* ``resumen.txt``.
"""
import argparse
import datetime as dt
import time
from pathlib import Path

import _ruta  # noqa: F401
import numpy as np

from argos_vision.carpetas import MODELOS, SALIDA
from argos_vision.perfilnet import Adam, PerfilNet, aumentar, decodificar, normalizar, objetivos, perdida
from argos_vision.rasgado import ParametrosRasgado


def evaluar(red, X, lin, par):
    """Acierto por perfil frente a la pseudo-etiqueta del método de rasgado."""
    prob = red.predecir(X)
    pos = ~np.isnan(lin).any(1)
    err, falsos, perdidos = [], 0, 0
    for k in range(len(X)):
        r = decodificar(prob[k], par)
        if pos[k]:
            if r is None:
                perdidos += 1
            else:
                ref = par.paso_mm * (lin[k, -1] - lin[k, 0]) / np.diff(lin[k, 1:-1]).mean()
                err.append(r[0] - ref)
        elif r is not None:
            falsos += 1
    err = np.array(err)
    return dict(positivos=int(pos.sum()), leidos=len(err), perdidos=perdidos,
                negativos=int((~pos).sum()), falsos_positivos=falsos,
                error_medio_mm=float(np.abs(err).mean()) if len(err) else float("nan"),
                error_p95_mm=float(np.percentile(np.abs(err), 95)) if len(err) else float("nan")), err, prob


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def graficas(carpeta, hist, evals, X, lin, prob, err, rng):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
    ax.plot(range(1, len(hist) + 1), hist, "o-", ms=3)
    ax.set_xlabel("época")
    ax.set_ylabel("pérdida de entrenamiento")
    ax.grid(alpha=0.3)
    if evals:
        ax2 = ax.twinx()
        ep = [e for e, _ in evals]
        ax2.plot(ep, [100 * v["leidos"] / max(v["positivos"], 1) for _, v in evals], "s--", color="tab:green",
                 label="% de perfiles de prueba leídos")
        ax2.plot(ep, [100 * v["falsos_positivos"] / max(v["negativos"], 1) for _, v in evals], "^--",
                 color="tab:red", label="% de falsos positivos")
        ax2.set_ylabel("%")
        ax2.legend(fontsize=8, loc="center right")
    ax.set_title("Entrenamiento de PerfilNet", fontsize=10)
    fig.tight_layout()
    fig.savefig(carpeta / "curva_perdida.png")
    plt.close(fig)

    pos = np.where(~np.isnan(lin).any(1))[0]
    neg = np.where(np.isnan(lin).any(1))[0]
    sel = list(rng.choice(pos, min(6, len(pos)), replace=False)) + list(rng.choice(neg, min(2, len(neg)), replace=False))
    fig, axs = plt.subplots(4, 2, figsize=(13, 8.5), dpi=90)
    for k, i in enumerate(sel):
        ax = axs.flat[k]
        x = normalizar(X[i:i + 1])[0]
        ax.plot(x / (np.abs(x).max() + 1e-6), color="0.45", lw=1, label="perfil")
        ax.fill_between(range(len(x)), 0, prob[i][2], color="tab:green", alpha=0.15, label="dentro")
        ax.plot(prob[i][1], color="tab:red", label="ranura")
        ax.plot(prob[i][0], color="tab:purple", label="borde")
        if not np.isnan(lin[i]).any():
            for j, u in enumerate(lin[i]):
                ax.axvline(u, color="k", lw=0.7, ls=":")
        r = decodificar(prob[i], ParametrosRasgado())
        etiqueta = "positivo" if not np.isnan(lin[i]).any() else "negativo"
        ax.set_title(f"{etiqueta}: " + (f"la red lee {r[0]:.1f} mm" if r else "la red no lee ancho")
                     + ("  (líneas punteadas: etiqueta)" if etiqueta == "positivo" else ""), fontsize=8)
        ax.tick_params(labelsize=6)
        if k == 0:
            ax.legend(fontsize=6, ncol=4)
    for k in range(len(sel), 8):
        axs.flat[k].axis("off")
    fig.tight_layout()
    fig.savefig(carpeta / "ejemplos_prueba.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=100)
    if len(err):
        ax.hist(err, 40, color="tab:blue")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"Error en prueba: |e| medio {np.abs(err).mean():.2f} mm, p95 {np.percentile(np.abs(err), 95):.2f} mm",
                     fontsize=9)
    ax.set_xlabel("ancho de la red - etiqueta (mm)")
    ax.set_ylabel("perfiles")
    fig.tight_layout()
    fig.savefig(carpeta / "errores_prueba.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datos", nargs="+", help="uno o varios .npz de generar_datos_perfilnet.py")
    ap.add_argument("--salida", help="archivo del modelo (por defecto archivosModelo/perfilnet_<fecha>.npz)")
    ap.add_argument("--epocas", type=int, default=25)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--muestras-epoca", type=int, default=12000, help="perfiles por época (al azar, mitad positivos)")
    ap.add_argument("--fraccion-prueba", type=float, default=0.2)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    fecha = f"{dt.datetime.now():%Y%m%d_%H%M%S}"
    modelo = Path(a.salida) if a.salida else MODELOS / f"perfilnet_{fecha}.npz"
    carpeta = SALIDA / f"{fecha}_entrenamiento_perfilnet"
    carpeta.mkdir(parents=True, exist_ok=True)
    modelo.parent.mkdir(parents=True, exist_ok=True)

    ds = [np.load(r) for r in a.datos]
    X, lin, fot = (np.concatenate([d[k] for d in ds]) for k in ("perfiles", "lineas", "fotograma"))
    corte = np.quantile(fot, 1 - a.fraccion_prueba)
    ent, pru = fot < corte, fot >= corte
    print(f"entrenamiento: {ent.sum()} perfiles ({(~np.isnan(lin[ent]).any(1)).sum()} positivos); "
          f"prueba: {pru.sum()} ({(~np.isnan(lin[pru]).any(1)).sum()} positivos), desde el fotograma {int(corte)}")
    par = ParametrosRasgado()
    rng = np.random.default_rng(a.semilla)
    red = PerfilNet(semilla=a.semilla)
    opt = Adam(red.p, a.lr)
    Xe, Le = X[ent], lin[ent]
    hist, evals = [], []
    for ep in range(a.epocas):
        t0, tot = time.time(), 0.0
        opt.lr = a.lr * 0.5 * (1 + np.cos(np.pi * ep / a.epocas))  # coseno
        pos_e = np.where(~np.isnan(Le).any(1))[0]
        neg_e = np.where(np.isnan(Le).any(1))[0]
        m = min(a.muestras_epoca // 2, len(pos_e), len(neg_e))
        orden = rng.permutation(np.concatenate([rng.choice(pos_e, m, replace=False), rng.choice(neg_e, m, replace=False)]))
        n = len(orden)
        for i in range(0, n, a.lote):
            idx = orden[i:i + a.lote]
            xb, lb = aumentar(Xe[idx], Le[idx], rng)
            Y = objetivos(lb, X.shape[1])
            out, cache = red.adelante(normalizar(xb), guardar=True)
            l, dl = perdida(out, Y)
            opt.paso(red.p, red.atras(dl, cache))
            tot += l * len(idx)
        hist.append(tot / max(n, 1))
        msg = f"época {ep + 1:2d}  pérdida {hist[-1]:.4f}  ({time.time() - t0:.0f} s)"
        if (ep + 1) % 5 == 0 or ep + 1 == a.epocas:
            ev = evaluar(red, X[pru], lin[pru], par)[0]
            evals.append((ep + 1, ev))
            msg += (f"  prueba: leídos {ev['leidos']}/{ev['positivos']}, falsos {ev['falsos_positivos']}/"
                    f"{ev['negativos']}, error medio {ev['error_medio_mm']:.2f} mm (p95 {ev['error_p95_mm']:.2f})")
        print(msg, flush=True)
    ev, err, prob = evaluar(red, X[pru], lin[pru], par)
    red.guardar(str(modelo), fotograma_corte=int(corte), **{k: v for k, v in ev.items()})
    graficas(carpeta, hist, evals, X[pru], lin[pru], prob, err, rng)
    resumen = (f"Modelo: {modelo} ({red.n_parametros} parámetros)\nDatos: {', '.join(a.datos)}\n"
               f"Prueba (fotogramas desde {int(corte)}): {ev}\n")
    (carpeta / "resumen.txt").write_text(resumen, encoding="utf-8")
    print(resumen + f"Gráficas en {carpeta}")


if __name__ == "__main__":
    main()
