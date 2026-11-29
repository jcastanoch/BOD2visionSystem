"""Ancho del cordón con la U-Net ligera (sin PyTorch: OpenCV DNN + ONNX).

1. La red segmenta la cara superior estriada en un recorte fijo alrededor de la
   boquilla (probabilidad P por píxel).
2. Dirección transversal: tensor de estructura de P (sus bordes son paralelos al
   cordón).
3. En estaciones dentro del anillo de la boquilla: perfil transversal de P ->
   bordes donde P cruza 0.5 (subpíxel) -> d_bordes; perfil de gris entre los
   bordes -> paso de las ranuras p por autocorrelación (independiente de d).
4. W = paso_mm * d_bordes / p, con consenso entre estaciones (como estrias.py).

    python ia/medir_ia.py modelo_cordon.onnx "fotogramasAncho1/*.jpg" --csv anchos_ia.csv
    python ia/medir_ia.py modelo_cordon.onnx videosMedicion1/videoAncho1.mp4 --cada 5
"""
import argparse
import csv
import glob
import os
import sys
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np

from comun import ANCHO_TRABAJO, RECORTE, a_trabajo, entrada_red, recortar

BOQUILLA = (175.0, 345.0)  # punto de depósito en la imagen de 960 x 540


@dataclass
class ParamIA:
    paso_mm: float = 10.0
    radio_min: float = 35.0
    radio_max: float = 140.0
    malla: int = 10
    semiancho: int = 80
    semilargo: int = 10
    esp_px: tuple = (5.0, 16.0)
    pasos_validos: tuple = (4.3, 6.5)  # ancho entre 43 y 65 mm con ranuras a 10 mm
    min_autocorr: float = 0.4
    min_area_px: int = 1500
    min_coherencia: float = 0.5
    max_desacuerdo_grados: float = 20.0
    min_estaciones: int = 4
    tolerancia_rel: float = 0.10
    fraccion_consenso: float = 0.6


@dataclass
class Resultado:
    valido: bool
    motivo: str = ""
    ancho_mm: float = float("nan")
    desviacion_mm: float = float("nan")
    estaciones: list = field(default_factory=list)
    n_estaciones: int = 0
    prob: np.ndarray = None


class Red:
    def __init__(self, ruta_onnx):
        self.net = cv2.dnn.readNetFromONNX(ruta_onnx)

    def __call__(self, g_recorte):
        self.net.setInput(entrada_red(g_recorte))
        lg = self.net.forward()[0, 0]
        return 1 / (1 + np.exp(-lg))


def _orientacion(P, s=12.0):
    gx = cv2.Sobel(P, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(P, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy, jyy = [cv2.GaussianBlur(a, (0, 0), s) for a in (gx * gx, gx * gy, gy * gy)]
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return 0.5 * np.arctan2(2 * jxy, jxx - jyy), coh


def _muestrear(img, p, nrm, semiancho, semilargo):
    t = np.array([-nrm[1], nrm[0]])
    us = np.arange(-semiancho, semiancho + 1, dtype=np.float32)
    vs = np.arange(-semilargo, semilargo + 1, dtype=np.float32)
    U, V = np.meshgrid(us, vs)
    X = (p[0] + U * nrm[0] + V * t[0]).astype(np.float32)
    Y = (p[1] + U * nrm[1] + V * t[1]).astype(np.float32)
    return us, cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def _cruces(prob, u):
    """Bordes del tramo con P > 0.5 que contiene u = 0, en subpíxel."""
    i0 = int(np.argmin(np.abs(u)))
    if prob[i0] < 0.5:
        return None
    a = i0
    while a > 0 and prob[a - 1] >= 0.5:
        a -= 1
    b = i0
    while b < len(prob) - 1 and prob[b + 1] >= 0.5:
        b += 1
    if a == 0 or b == len(prob) - 1:
        return None  # el tramo toca el extremo del perfil: no se ven los dos bordes
    ia = a - 1 + (0.5 - prob[a - 1]) / (prob[a] - prob[a - 1])
    ib = b + (prob[b] - 0.5) / (prob[b] - prob[b + 1])
    return u[0] + ia, u[0] + ib


def _paso(gris, lo, hi, minimo=0.4):
    """Separación de ranuras por autocorrelación del perfil de gris entre los bordes."""
    z = gris[int(np.ceil(lo)):int(np.floor(hi)) + 1].astype(np.float64)
    if len(z) < 20:
        return None
    z = z - cv2.GaussianBlur(z.reshape(1, -1), (0, 0), 6).ravel()
    z = z - z.mean()
    n = len(z)
    ac = np.array([np.dot(z[:n - k], z[k:]) / (n - k) for k in range(0, min(n // 2, 20))])
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    cand = [k for k in range(4, len(ac) - 1) if ac[k] >= ac[k - 1] and ac[k] > ac[k + 1] and ac[k] > minimo]
    if not cand:
        return None
    k = cand[0]
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    den = a - 2 * b + c
    return k + (0.5 * (a - c) / den if den < 0 else 0.0)


def _ajustar_bordes(gris, u, c, p):
    """Lleva cada borde de la máscara a la línea oscura del borde más cercana (±0.5 p).

    La red da la zona; la línea de sombra del borde da la posición fina, con
    precisión subpíxel. Si no hay una línea clara cerca, se deja el borde de la red.
    """
    g = gris.astype(np.float64)
    d = cv2.GaussianBlur(g.reshape(1, -1), (0, 0), 8).ravel() - cv2.GaussianBlur(g.reshape(1, -1), (0, 0), 1).ravel()
    out = []
    for b in c:
        i0 = b - u[0]
        lo, hi = int(np.ceil(i0 - 0.5 * p)), int(np.floor(i0 + 0.5 * p))
        cand = [i for i in range(max(lo, 1), min(hi, len(d) - 2) + 1) if d[i] >= d[i - 1] and d[i] > d[i + 1] and d[i] > 2.0]
        if not cand:
            out.append(b)
            continue
        i = min(cand, key=lambda k: abs(k - i0))
        a_, b_, c_ = d[i - 1], d[i], d[i + 1]
        den = a_ - 2 * b_ + c_
        out.append(u[0] + i + (0.5 * (a_ - c_) / den if den < 0 else 0.0))
    return tuple(out)


def medir(imagen, red, par=None):
    par = par or ParamIA()
    _, g = a_trabajo(imagen)
    x0, y0, w, h = RECORTE
    gr = recortar(g)
    P = red(gr).astype(np.float32)
    gf = gr.astype(np.float32)
    # dirección transversal: la dan las ranuras (tensor de estructura del gris),
    # que dentro de la zona segmentada son la textura dominante
    ang, coherencia = _orientacion(cv2.GaussianBlur(gr.astype(np.float32), (0, 0), 1.5), s=6.0)
    cx, cy = BOQUILLA[0] - x0, BOQUILLA[1] - y0
    # la dirección de la máscara (sus bordes) debe coincidir con la de las ranuras
    ang_m, _ = _orientacion(P, s=12.0)
    # componentes conexas de la máscara: se descartan las manchas pequeñas
    nc, comp, st, _ = cv2.connectedComponentsWithStats((P > 0.5).astype(np.uint8), connectivity=8)
    grande = np.zeros(nc, bool)
    grande[1:] = st[1:, cv2.CC_STAT_AREA] >= par.min_area_px
    est = []
    for y in range(par.semilargo, h - par.semilargo, par.malla):
        for x in range(0, w, par.malla):
            r = np.hypot(x - cx, y - cy)
            if not (par.radio_min < r < par.radio_max) or P[y, x] < 0.5 or not grande[comp[y, x]] \
                    or coherencia[y, x] < par.min_coherencia:
                continue
            a = ang[y, x]
            if abs((a - ang_m[y, x] + np.pi / 2) % np.pi - np.pi / 2) > np.radians(par.max_desacuerdo_grados):
                continue
            nrm = np.array([np.cos(a), np.sin(a)])
            u, sP = _muestrear(P, (x, y), nrm, par.semiancho, par.semilargo)
            if np.isnan(sP).any():
                continue
            c = _cruces(sP.mean(0), u)
            if c is None:
                continue
            _, sg = _muestrear(gf, (x, y), nrm, par.semiancho, par.semilargo)
            p = _paso(sg.mean(0), c[0] - u[0], c[1] - u[0], par.min_autocorr)
            if p is None or not (par.esp_px[0] <= p <= par.esp_px[1]):
                continue
            c = _ajustar_bordes(sg.mean(0), u, c, p)
            d = c[1] - c[0]
            if not (par.pasos_validos[0] <= d / p <= par.pasos_validos[1]):
                continue
            est.append(dict(p=(x + x0, y + y0), nrm=nrm, bordes=c, esp=p, W=par.paso_mm * d / p))
    if len(est) < par.min_estaciones:
        return Resultado(False, "pocas_estaciones", n_estaciones=len(est), prob=P)
    med = np.median([e["W"] for e in est])
    cons = [e for e in est if abs(e["W"] - med) < par.tolerancia_rel * med]
    if len(cons) < par.min_estaciones or len(cons) < par.fraccion_consenso * len(est):
        return Resultado(False, "sin_consenso", n_estaciones=len(est), prob=P)
    Ws = np.array([e["W"] for e in cons])
    return Resultado(True, "", float(np.median(Ws)), float(Ws.std()), cons, len(est), P)


def dibujar(imagen, res):
    im, _ = a_trabajo(imagen)
    v = im.copy() if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    x0, y0, w, h = RECORTE
    if res.prob is not None:
        roi = v[y0:y0 + h, x0:x0 + w]
        m = res.prob > 0.5
        roi[m] = (0.6 * roi[m] + np.array([0, 100, 0])).astype(np.uint8)
    cv2.rectangle(v, (x0, y0), (x0 + w - 1, y0 + h - 1), (200, 200, 200), 1)
    cv2.circle(v, (int(BOQUILLA[0]), int(BOQUILLA[1])), 6, (255, 0, 255), 2)
    for e in res.estaciones[:8]:
        x, y = e["p"]; n = e["nrm"]
        P = lambda s: (int(round(x + s * n[0])), int(round(y + s * n[1])))
        cv2.line(v, P(e["bordes"][0]), P(e["bordes"][1]), (0, 255, 255), 2)
    txt = f"IA: W = {res.ancho_mm:.1f} mm (+-{res.desviacion_mm:.1f})" if res.valido else f"IA: rechazado ({res.motivo})"
    cv2.rectangle(v, (0, 0), (v.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(v, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if res.valido else (0, 0, 255), 2)
    return v


def fotogramas(fuente, cada):
    if any(c in fuente for c in "*?["):
        for r in sorted(glob.glob(fuente))[::cada]:
            yield os.path.splitext(os.path.basename(r))[0], cv2.imread(r)
        return
    cap = cv2.VideoCapture(fuente)
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if n % cada == 0:
            yield n, im
        n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelo")
    ap.add_argument("fuente")
    ap.add_argument("--cada", type=int, default=1)
    ap.add_argument("--csv")
    ap.add_argument("--video-salida")
    a = ap.parse_args()
    red = Red(a.modelo)
    filas, Ws, tiempos, vw = [], [], [], None
    for n, im in fotogramas(a.fuente, a.cada):
        t = time.perf_counter()
        r = medir(im, red)
        tiempos.append(time.perf_counter() - t)
        filas.append(dict(fotograma=n, valido=int(r.valido), motivo=r.motivo,
                          ancho_mm=f"{r.ancho_mm:.2f}" if r.valido else "",
                          desviacion_mm=f"{r.desviacion_mm:.2f}" if r.valido else "",
                          estaciones=len(r.estaciones)))
        if r.valido:
            Ws.append(r.ancho_mm)
        print(f"{n}  " + (f"ancho {r.ancho_mm:6.1f} mm" if r.valido else f"rechazado ({r.motivo})"), flush=True)
        if a.video_salida:
            v = dibujar(im, r)
            if vw is None:
                vw = cv2.VideoWriter(a.video_salida, cv2.VideoWriter_fourcc(*"mp4v"), 10, (v.shape[1], v.shape[0]))
            vw.write(v)
    if vw is not None:
        vw.release()
    if a.csv and filas:
        with open(a.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(filas[0])); wr.writeheader(); wr.writerows(filas)
    print(f"\n{len(filas)} fotogramas, {len(Ws)} con medida válida; tiempo medio {1000 * np.mean(tiempos):.0f} ms por fotograma")
    if Ws:
        x = np.array(Ws)
        print(f"ancho: media {x.mean():.1f} mm, desviación {x.std():.1f}, mínimo {x.min():.1f}, máximo {x.max():.1f}")


if __name__ == "__main__":
    main()
