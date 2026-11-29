"""Entrena PerfilNet (``argos_vision/ia_perfil.py``) con el conjunto de ``ia_generar_dataset.py``.

Solo usa NumPy: entrena en la CPU de un portátil en pocos minutos. La separación entre
entrenamiento y prueba es temporal (los últimos fotogramas del video quedan para prueba),
para que los perfiles de prueba no sean casi copias de los de entrenamiento.

Ejemplo:

    python scripts/ia_entrenar.py datos/perfiles_videoAncho1.npz --salida modelos/perfilnet.npz
"""
import argparse
import time

import _ruta  # noqa: F401
import numpy as np

from argos_vision.estrias import ParametrosEstrias
from argos_vision.ia_perfil import Adam, PerfilNet, aumentar, decodificar, normalizar, objetivos, perdida


def evaluar(red, X, lin, par):
    """Acierto por perfil frente a la pseudo-etiqueta del método clásico."""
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
                error_p95_mm=float(np.percentile(np.abs(err), 95)) if len(err) else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datos", nargs="+", help="uno o varios .npz de ia_generar_dataset.py")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--muestras-epoca", type=int, default=12000, help="perfiles por época (al azar, mitad positivos)")
    ap.add_argument("--fraccion-prueba", type=float, default=0.2)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    ds = [np.load(r) for r in a.datos]
    X, lin, fot = (np.concatenate([d[k] for d in ds]) for k in ("perfiles", "lineas", "fotograma"))
    corte = np.quantile(fot, 1 - a.fraccion_prueba)
    ent, pru = fot < corte, fot >= corte
    print(f"entrenamiento: {ent.sum()} perfiles ({(~np.isnan(lin[ent]).any(1)).sum()} positivos); "
          f"prueba: {pru.sum()} ({(~np.isnan(lin[pru]).any(1)).sum()} positivos), desde el fotograma {int(corte)}")
    par = ParametrosEstrias()
    rng = np.random.default_rng(a.semilla)
    red = PerfilNet(semilla=a.semilla)
    opt = Adam(red.p, a.lr)
    Xe, Le = X[ent], lin[ent]
    n = len(Xe)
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
        msg = f"época {ep + 1:2d}  pérdida {tot / n:.4f}  ({time.time() - t0:.0f} s)"
        if (ep + 1) % 5 == 0 or ep + 1 == a.epocas:
            ev = evaluar(red, X[pru], lin[pru], par)
            msg += (f"  prueba: leídos {ev['leidos']}/{ev['positivos']}, falsos {ev['falsos_positivos']}/"
                    f"{ev['negativos']}, error medio {ev['error_medio_mm']:.2f} mm (p95 {ev['error_p95_mm']:.2f})")
        print(msg, flush=True)
    ev = evaluar(red, X[pru], lin[pru], par)
    red.guardar(a.salida, fotograma_corte=int(corte), **{k: v for k, v in ev.items()})
    print(f"modelo con {red.n_parametros} parámetros guardado en {a.salida}")
    print(ev)


if __name__ == "__main__":
    main()
