"""Genera el conjunto de entrenamiento de PerfilNet a partir de un video, sin etiquetar a mano.

Las etiquetas salen del método de las estrías (``argos_vision/estrias.py``): en cada
fotograma que ese método acepta (consenso de al menos 4 estaciones), cada estación del
consenso aporta un perfil transversal con sus dos bordes y sus ranuras ya localizados
a subpíxel. Son pseudo-etiquetas: el modelo aprende lo que el método clásico ve en los
casos claros, y el aumento de datos (``argos_vision/ia_perfil.py``) le enseña a verlo
también con ruido, desenfoque, poco contraste, otra escala u oclusiones.

Los ejemplos negativos (perfil sin cordón: piso, boquilla, personas) se toman en puntos
de la misma imagen con estriado muy bajo y orientación al azar.

Ejemplo:

    python scripts/ia_generar_dataset.py videosMedicion1/videoAncho1.mp4 --cada 5 \
        --salida datos/perfiles_videoAncho1.npz
"""
import argparse
import sys

import _ruta  # noqa: F401
import cv2
import numpy as np

from argos_vision.estrias import ParametrosEstrias, _franja, _franjas_utiles, mapa_estriado, medir_fotograma


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--negativos", type=int, default=4, help="perfiles negativos por fotograma")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--desde", type=int, default=0, help="primer fotograma")
    ap.add_argument("--hasta", type=int, default=0, help="último fotograma (0: hasta el final)")
    a = ap.parse_args()

    par = ParametrosEstrias()
    rng = np.random.default_rng(a.semilla)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"No se pudo abrir {a.video}")
    X, lineas, fot, es_pos = [], [], [], []
    n = validos = 0
    if a.desde:
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.desde)
        n = a.desde
    while True:
        ok, im = cap.read()
        if not ok or (a.hasta and n > a.hasta):
            break
        if n % a.cada:
            n += 1
            continue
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
        # negativos: estriado muy bajo
        util = _franjas_utiles(g)
        H, W = g.shape
        x0, y0, x1, y1 = par.zona_texto
        util[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = False
        m, _ = mapa_estriado(g, util, par)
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
        if (n // a.cada) % 100 == 0:
            print(f"fotograma {n}: {validos} válidos, {sum(es_pos)} perfiles positivos, {len(X)} en total", flush=True)
        n += 1
    L = 2 * par.semiancho_perfil + 1
    lin = np.full((len(X), par.n_surcos + 2), np.nan, np.float32)
    for i, l in enumerate(lineas):
        if len(l):
            lin[i] = l
    np.savez_compressed(a.salida, perfiles=np.array(X, np.float32).reshape(-1, L), lineas=lin,
                        fotograma=np.array(fot), positivo=np.array(es_pos))
    print(f"{n} fotogramas leídos, {validos} aceptados por el método de las estrías; "
          f"{sum(es_pos)} perfiles positivos y {len(X) - sum(es_pos)} negativos en {a.salida}")


if __name__ == "__main__":
    main()
