"""Ancho del cordón con los surcos de la cara superior como regla local, buscados con la FFT.

Variante del método de las estrías (``argos_vision/estrias.py``) que no necesita conocer
el punto de depósito: recorre toda la imagen buscando zonas con un patrón periódico.

Por cada fotograma:

1. Quita la iluminación (imagen menos su versión suavizada) y recorre la imagen en
   parches de 128 px. En cada parche calcula la FFT 2D con ventana de Hann y la
   "blanquea" multiplicándola por la frecuencia al cuadrado, para que no ganen siempre
   las frecuencias bajas. El pico dominante entre periodos de 12 y 50 px da el paso y
   la orientación de los surcos; la fuerza del pico frente al resto de la banda dice
   cuán periódico es el parche.
2. En los parches más fuertes (sin solaparse), toma un perfil perpendicular a los
   surcos en la imagen, promediado 50 px a lo largo de ellos, lo filtra con una
   diferencia de gaussianas centrada en el paso y localiza los picos.
3. Acepta la zona si hay de 4 a 9 picos con separación regular (variación < 30 %) y el
   paso está entre 12 y 30 px. El ancho es la distancia entre los picos extremos
   dividida por el paso, multiplicada por ``--paso-mm``.

El cociente no depende de la dirección del corte: cualquier recta que cruce surcos
paralelos e igualmente espaciados los corta en puntos igualmente espaciados, así que
el ancho en px y el paso en px cambian en la misma proporción (válido mientras la
perspectiva sea aproximadamente afín dentro del cordón).

Limitación: como los surcos los deja la boquilla, su número y su paso son casi fijos;
la distancia entre surcos extremos casi siempre da (n - 1) pasos. Sirve como regla
(px por cm en cada zona) pero por sí sola no detecta un cordón aplastado o desbordado;
para eso hay que medir los bordes reales del cordón (como hace ``estrias.py``).

Ejemplo:

    python scripts/medir_ancho_surcos_fft.py "fotogramasAncho1/*.jpg" --salida medicionAncho1

Resultado con los 83 fotogramas de videoAncho1 (uno de cada 300): zonas fiables en 71
fotogramas; 6 surcos en 102 de 169 zonas, con 50.8 mm de mediana (p10 49.0, p90 52.8).
"""
import argparse
import csv
import glob
import os
import warnings

import cv2
import numpy as np

P = 128  # tamaño del parche
PASO_MALLA = 48
PER_MIN, PER_MAX = 12, 50  # periodos buscados en la FFT (px)
ACEPTA_PER = (12, 30)  # paso aceptado tras medir el perfil (px)
ACEPTA_PICOS = (4, 9)
MAX_IRREG = 0.3

_ventana = np.outer(np.hanning(P), np.hanning(P))
_fy = np.fft.fftfreq(P)[:, None]
_fx = np.fft.fftfreq(P)[None, :]
_fr = np.hypot(_fx, _fy)
_banda = (_fr >= 1 / PER_MAX) & (_fr <= 1 / PER_MIN)


def analiza_parche(g):
    """(fuerza del pico, periodo px, ángulo del vector de onda) de un parche."""
    g = g - g.mean()
    s = np.abs(np.fft.fft2(g * _ventana)) ** 2 * _fr ** 2  # espectro blanqueado
    sb = np.where(_banda, s, 0)
    if sb.max() <= 0:  # parche plano (franja negra)
        return 0.0, float(PER_MAX), 0.0
    k = np.unravel_index(np.argmax(sb), s.shape)
    e = 0.0
    for a, b in (k, ((-k[0]) % P, (-k[1]) % P)):  # pico y su simétrico, vecindad 3x3
        e += s[np.ix_([(a + d) % P for d in (-1, 0, 1)], [(b + d) % P for d in (-1, 0, 1)])].sum()
    fuerza = e / 18 / (s[_banda].sum() / _banda.sum() + 1e-9)
    return fuerza, 1 / _fr[k], np.arctan2(_fy[k[0], 0], _fx[0, k[1]])


def perfil_perpendicular(g, c, ang, L=260, W=50):
    u = np.array([np.cos(ang), np.sin(ang)])  # perpendicular a los surcos
    v = np.array([-u[1], u[0]])  # a lo largo de los surcos
    t = np.arange(-L, L + 1)
    w = np.arange(-W // 2, W // 2 + 1)
    X = c[0] + t[None, :] * u[0] + w[:, None] * v[0]
    Y = c[1] + t[None, :] * u[1] + w[:, None] * v[1]
    m = cv2.remap(g, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pr = np.nanmean(m, axis=0)
    return t, np.nan_to_num(pr, nan=float(np.nanmean(pr)) if np.isfinite(pr).any() else 0.0), u, v


def picos_del_perfil(pr, p):
    """Picos (crestas) del perfil filtrado alrededor del paso p, dentro de la zona estriada central."""
    f = pr[None, :].astype(np.float32)
    bp = (cv2.GaussianBlur(f, (0, 0), p / 6) - cv2.GaussianBlur(f, (0, 0), p / 1.5)).ravel()
    env = cv2.GaussianBlur((bp ** 2)[None, :].astype(np.float32), (0, 0), p * 0.6).ravel() ** 0.5
    i0 = len(bp) // 2
    thr = 0.35 * env[max(i0 - int(p), 0):i0 + int(p) + 1].max()
    a = i0
    while a > 0 and env[a] > thr:
        a -= 1
    b = i0
    while b < len(bp) - 1 and env[b] > thr:
        b += 1
    seg = bp[a:b + 1]
    if len(seg) < 3:
        return []
    pk = [a + i for i in range(1, len(seg) - 1)
          if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.25 * seg.max()]
    sel = []
    for q in pk:  # separación mínima 0.6 p
        if not sel or q - sel[-1] > 0.6 * p:
            sel.append(q)
        elif bp[q] > bp[sel[-1]]:
            sel[-1] = q
    return sel


def medir_fotograma(img, paso_mm=10.0, max_zonas=3):
    """Lista de zonas aceptadas: dict con centro, ángulo, paso_px, picos (px sobre el perfil) y ancho_mm."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    H, W = g.shape
    gh = g - cv2.GaussianBlur(g, (0, 0), 25)
    util = np.where(g.mean(1) > 15)[0]  # sin las franjas negras
    y_ini, y_fin = (int(util[0]), int(util[-1])) if len(util) else (0, H)
    cand = []
    for y in range(y_ini, y_fin - P, PASO_MALLA):
        for x in range(0, W - P, PASO_MALLA):
            if x < 0.3 * W and y > 0.74 * H:  # texto de la cámara
                continue
            f, per, ang = analiza_parche(gh[y:y + P, x:x + P])
            cand.append((f, per, ang, x + P // 2, y + P // 2))
    cand.sort(key=lambda r: -r[0])
    zonas = []
    for f, per, ang, cx, cy in cand[:60]:
        if len(zonas) >= max_zonas:
            break
        if any(np.hypot(cx - z["centro"][0], cy - z["centro"][1]) < 150 for z in zonas):
            continue
        t, pr, u, v = perfil_perpendicular(gh, (cx, cy), ang)
        pk = picos_del_perfil(pr, per)
        if not (ACEPTA_PICOS[0] <= len(pk) <= ACEPTA_PICOS[1]):
            continue
        d = np.diff(pk)
        p = float(np.median(d))
        irreg = float(d.std() / d.mean())
        if irreg > MAX_IRREG or not (ACEPTA_PER[0] <= p <= ACEPTA_PER[1]):
            continue
        picos = [float(t[q]) for q in pk]
        zonas.append(dict(centro=(cx, cy), angulo=float(np.degrees(ang)), fuerza=float(f), paso_px=p,
                          irregularidad=irreg, picos=picos, u=u, v=v,
                          ancho_mm=paso_mm * (picos[-1] - picos[0]) / p))
    return zonas


def dibujar(img, zonas):
    vis = img.copy()
    for k, z in enumerate(zonas, 1):
        c, u, v, pk, p = np.array(z["centro"], float), z["u"], z["v"], z["picos"], z["paso_px"]
        A, B = c + (pk[0] - p / 2) * u, c + (pk[-1] + p / 2) * u
        cv2.line(vis, tuple(A.astype(int)), tuple(B.astype(int)), (0, 0, 255), 3)
        for q in pk:
            Q = c + q * u
            cv2.line(vis, tuple((Q - 25 * v).astype(int)), tuple((Q + 25 * v).astype(int)), (0, 255, 0), 2)
        txt = f"{k}: paso={p:.1f}px {len(pk)} surcos ancho={z['ancho_mm']:.0f}mm"
        org = (int(min(max(c[0] - 200, 5), vis.shape[1] - 420)), int(max(c[1] - 60, 110)))
        cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if not zonas:
        cv2.putText(vis, "sin surcos fiables", (700, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagenes", help='patrón de imágenes entre comillas, p. ej. "fotogramasAncho1/*.jpg"')
    ap.add_argument("--salida", required=True, help="carpeta para las imágenes anotadas y el CSV")
    ap.add_argument("--paso-mm", type=float, default=10.0, help="separación entre surcos de la boquilla")
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    filas = []
    for ruta in sorted(glob.glob(a.imagenes)):
        img = cv2.imread(ruta)
        if img is None:
            continue
        nombre = os.path.basename(ruta)
        zonas = medir_fotograma(img, a.paso_mm)
        cv2.imwrite(os.path.join(a.salida, nombre), dibujar(img, zonas), [cv2.IMWRITE_JPEG_QUALITY, 85])
        for k, z in enumerate(zonas, 1):
            filas.append([nombre, k, f"{z['fuerza']:.1f}", *z["centro"], f"{z['angulo']:.0f}", f"{z['paso_px']:.2f}",
                          f"{z['irregularidad']:.2f}", f"{z['picos'][-1] - z['picos'][0]:.0f}", len(z["picos"]),
                          f"{z['ancho_mm']:.1f}"])
        if not zonas:
            filas.append([nombre] + [""] * 8 + [0, ""])
        print(nombre, " | ".join(f"paso={z['paso_px']:.1f}px n={len(z['picos'])} ancho={z['ancho_mm']:.0f}mm"
                                 for z in zonas) or "sin surcos", flush=True)
    with open(os.path.join(a.salida, "ancho_surcos_fft.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fotograma", "zona", "fuerza_pico_fft", "x", "y", "angulo_deg", "paso_px",
                    "irregularidad_paso", "distancia_picos_px", "n_surcos", "ancho_mm"])
        w.writerows(filas)


if __name__ == "__main__":
    main()
