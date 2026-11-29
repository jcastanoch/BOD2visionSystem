"""Mide el ancho del cordón con PerfilNet y, si se pide, lo compara con el método clásico.

Ejemplo (último 20 % del video, que el modelo no vio al entrenar):

    python scripts/medir_ancho_ia.py videosMedicion1/videoAncho1.mp4 --modelo modelos/perfilnet.npz \
        --desde 19750 --cada 5 --comparar --csv anchos_ia.csv

Con ``--comparar`` cada fotograma se mide también con ``argos_vision/estrias.py`` y al final
se resume la cobertura (fotogramas con medida) y la diferencia entre los dos.
"""
import argparse
import csv
import time

import _ruta  # noqa: F401
import cv2
import numpy as np
from medir_ancho_estrias import fotogramas

from argos_vision import estrias
from argos_vision.estrias import ParametrosEstrias
from argos_vision.ia_perfil import PerfilNet, medir_fotograma


def dibujar(imagen, res, par):
    h0, w0 = imagen.shape[:2]
    v = cv2.resize(imagen, (round(w0 * res.escala), round(h0 * res.escala)), interpolation=cv2.INTER_AREA)
    W = v.shape[1]
    for e in res.estaciones[:6]:
        x, y = e.punto
        P = lambda u: (int(round(x + u * e.normal[0])), int(round(y + u * e.normal[1])))  # noqa: E731
        cv2.line(v, P(e.lineas[0]), P(e.lineas[-1]), (0, 255, 0), 2)
        for j, u in enumerate(e.lineas):
            cv2.circle(v, P(u), 3, (255, 0, 255) if j in (0, len(e.lineas) - 1) else (0, 0, 255), -1)
    txt = (f"IA: W = {res.ancho_mm:.1f} mm (+-{res.desviacion_mm:.1f}, {len(res.estaciones)} est.)"
           if res.valido else f"IA: rechazado ({res.motivo})")
    cv2.rectangle(v, (0, 0), (W, 36), (0, 0, 0), -1)
    cv2.putText(v, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if res.valido else (0, 0, 255), 2)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fuente")
    ap.add_argument("--modelo", default="modelos/perfilnet.npz")
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--desde", type=int, default=0)
    ap.add_argument("--max-fotogramas", type=int, default=0)
    ap.add_argument("--ancho-trabajo", type=int, default=960, help="ancho al que se reduce el fotograma")
    ap.add_argument("--comparar", action="store_true", help="medir también con el método clásico")
    ap.add_argument("--csv")
    ap.add_argument("--video-salida")
    ap.add_argument("--perspectiva", action="store_true",
                    help="ancho con homografía de la recta en vez de la regla afín (README §3.10)")
    ap.add_argument("--max-curva", type=float, default=0.0,
                    help="descarta estaciones donde las ranuras giran más de estos grados (0: no)")
    ap.add_argument("--sin-recorte", action="store_true", help="calcula el mapa de estriado en toda la imagen")
    ap.add_argument("--ranuras-flexibles", action="store_true",
                    help="acepta perfiles con 4 o más ranuras (comportamiento anterior)")
    a = ap.parse_args()

    red = PerfilNet.cargar(a.modelo)
    par = ParametrosEstrias(ancho_trabajo=a.ancho_trabajo, perspectiva=a.perspectiva, max_curva_grados=a.max_curva, recorte_mapa=not a.sin_recorte,
                            ranuras_exactas=not a.ranuras_flexibles)
    filas, t_ia, t_cl, escritor = [], [], [], None
    for n, t, im in fotogramas(a.fuente, a.cada, a.desde, a.max_fotogramas):
        if im is None:
            continue
        t0 = time.perf_counter()
        r = medir_fotograma(im, red, par)
        t_ia.append(time.perf_counter() - t0)
        fila = dict(fotograma=n, ia_valido=int(r.valido), ia_motivo=r.motivo,
                    ia_ancho_mm=f"{r.ancho_mm:.2f}" if r.valido else "")
        if a.comparar:
            t0 = time.perf_counter()
            c = estrias.medir_fotograma(im, par)
            t_cl.append(time.perf_counter() - t0)
            fila.update(clasico_valido=int(c.valido), clasico_ancho_mm=f"{c.ancho_mm:.2f}" if c.valido else "")
        filas.append(fila)
        print(f"fotograma {n:6d}  IA " + (f"{r.ancho_mm:6.1f} mm" if r.valido else f"rechazado ({r.motivo})")
              + (f"   clásico " + (f"{c.ancho_mm:6.1f} mm" if c.valido else "rechazado") if a.comparar else ""),
              flush=True)
        if a.video_salida:
            v = dibujar(im, r, par)
            if escritor is None:
                escritor = cv2.VideoWriter(a.video_salida, cv2.VideoWriter_fourcc(*"mp4v"), 10, (v.shape[1], v.shape[0]))
            escritor.write(v)
    if escritor is not None:
        escritor.release()
    if a.csv and filas:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
    if not filas:
        return
    ia = np.array([float(f["ia_ancho_mm"]) for f in filas if f["ia_valido"]])
    print(f"\n{len(filas)} fotogramas. IA: {len(ia)} con medida"
          + (f", mediana {np.median(ia):.1f} mm, desviación {ia.std():.1f} mm" if len(ia) else "")
          + f"; {1000 * np.median(t_ia):.0f} ms por fotograma (mediana)")
    if a.comparar:
        cl = [f for f in filas if f["clasico_valido"]]
        ambos = [f for f in filas if f["clasico_valido"] and f["ia_valido"]]
        print(f"clásico: {len(cl)} con medida; {1000 * np.median(t_cl):.0f} ms por fotograma")
        print(f"ambos: {len(ambos)}; solo IA: {sum(f['ia_valido'] and not f['clasico_valido'] for f in filas)}; "
              f"solo clásico: {sum(f['clasico_valido'] and not f['ia_valido'] for f in filas)}")
        if ambos:
            d = np.array([float(f["ia_ancho_mm"]) - float(f["clasico_ancho_mm"]) for f in ambos])
            print(f"diferencia IA - clásico donde miden los dos: media {d.mean():+.2f} mm, "
                  f"media absoluta {np.abs(d).mean():.2f} mm, p95 {np.percentile(np.abs(d), 95):.2f} mm")


if __name__ == "__main__":
    main()
