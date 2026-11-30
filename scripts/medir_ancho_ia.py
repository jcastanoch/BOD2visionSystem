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


def _texto(v, txt, org, escala, color, grosor=2):
    """Texto con contorno negro, legible sobre el cemento claro."""
    cv2.putText(v, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(v, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def dibujar(imagen, res, par, n=None, estimado=None, clasico=None, t=None, discrepancia_mm=2.0):
    """Fotograma anotado a la resolución de trabajo.

    Barra superior, línea 1: ancho estimado (mediana de las últimas medidas válidas), que es
    el valor que usaría el control. Línea 2: la medida de este fotograma con la IA y, si se
    pasa ``clasico``, la del método de las estrías y la diferencia (en naranja si supera
    ``discrepancia_mm``). Sobre el cordón: estaciones y ancho.
    """
    h0, w0 = imagen.shape[:2]
    v = cv2.resize(imagen, (round(w0 * res.escala), round(h0 * res.escala)), interpolation=cv2.INTER_AREA)
    W = v.shape[1]
    for e in res.estaciones[:6]:
        x, y = e.punto
        P = lambda u: (int(round(x + u * e.normal[0])), int(round(y + u * e.normal[1])))  # noqa: E731
        cv2.line(v, P(e.lineas[0]), P(e.lineas[-1]), (0, 255, 0), 2)
        for j, u in enumerate(e.lineas):
            cv2.circle(v, P(u), 3, (255, 0, 255) if j in (0, len(e.lineas) - 1) else (0, 0, 255), -1)
    if res.valido and res.estaciones:  # el ancho junto al cordón, al lado de la estación más cercana
        e = res.estaciones[0]
        x, y = e.punto
        fin = (x + e.lineas[-1] * e.normal[0], y + e.lineas[-1] * e.normal[1])
        org = (int(min(max(fin[0] + 10, 5), W - 130)), int(min(max(fin[1] + 10, 100), v.shape[0] - 10)))
        _texto(v, f"{res.ancho_mm:.1f} mm", org, 0.8, (0, 255, 0))
    cv2.rectangle(v, (0, 0), (W, 72), (0, 0, 0), -1)
    pre = "" if n is None else f"f{n}" + ("" if t is None else f" ({t:.1f} s)") + "   "
    if estimado is not None:
        l1, c1 = f"{pre}Ancho estimado: {estimado:.1f} mm", (255, 255, 255)
    else:
        l1, c1 = f"{pre}Ancho estimado: sin datos", (160, 160, 160)
    cv2.putText(v, l1, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, c1, 2, cv2.LINE_AA)
    l2 = (f"IA: {res.ancho_mm:.1f} mm (+-{res.desviacion_mm:.1f}, {len(res.estaciones)} est.)"
          if res.valido else f"IA: rechazado ({res.motivo})")
    cv2.putText(v, l2, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255) if res.valido else (0, 0, 255), 2,
                cv2.LINE_AA)
    if clasico is not None:
        if clasico.valido:
            l3, col = f"Estrias: {clasico.ancho_mm:.1f} mm", (255, 255, 255)
            if res.valido:
                d = res.ancho_mm - clasico.ancho_mm
                l3 += f"  (dif. {d:+.1f})"
                if abs(d) > discrepancia_mm:
                    col = (0, 165, 255)
        else:
            l3, col = "Estrias: rechazado", (160, 160, 160)
        cv2.putText(v, l3, (W // 2 + 20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
    return v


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
    ap.add_argument("--video-salida", help="video anotado: ancho estimado, medida de la IA (y de estrías con --comparar)")
    ap.add_argument("--ventana", type=int, default=10, help="medidas válidas que promedia el ancho estimado (mediana)")
    ap.add_argument("--perspectiva", action="store_true",
                    help="ancho con homografía de la recta en vez de la regla afín (README §3.10)")
    a = ap.parse_args()

    red = PerfilNet.cargar(a.modelo)
    par = ParametrosEstrias(ancho_trabajo=a.ancho_trabajo, franja_curva=True, perspectiva=a.perspectiva)
    par_clasico = ParametrosEstrias(ancho_trabajo=a.ancho_trabajo, perspectiva=a.perspectiva)
    filas, t_ia, t_cl, escritor = [], [], [], None
    estimador = Estimador(a.ventana)
    for n, t, im in fotogramas(a.fuente, a.cada, a.desde, a.max_fotogramas):
        if im is None:
            continue
        t0 = time.perf_counter()
        r = medir_fotograma(im, red, par)
        t_ia.append(time.perf_counter() - t0)
        est = estimador.agregar(r.ancho_mm if r.valido else None)
        fila = dict(fotograma=n, ia_valido=int(r.valido), ia_motivo=r.motivo,
                    ia_ancho_mm=f"{r.ancho_mm:.2f}" if r.valido else "",
                    ancho_estimado_mm=f"{est:.2f}" if est is not None else "")
        c = None
        if a.comparar:
            t0 = time.perf_counter()
            c = estrias.medir_fotograma(im, par_clasico)
            t_cl.append(time.perf_counter() - t0)
            fila.update(clasico_valido=int(c.valido), clasico_ancho_mm=f"{c.ancho_mm:.2f}" if c.valido else "")
        filas.append(fila)
        print(f"fotograma {n:6d}  IA " + (f"{r.ancho_mm:6.1f} mm" if r.valido else f"rechazado ({r.motivo})")
              + (f"   clásico " + (f"{c.ancho_mm:6.1f} mm" if c.valido else "rechazado") if a.comparar else ""),
              flush=True)
        if a.video_salida:
            v = dibujar(im, r, par, n, est, c, t)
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
