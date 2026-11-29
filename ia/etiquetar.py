"""Etiquetas automáticas para entrenar la red, con el método de estrías como maestro.

Clases: 1 = cara superior estriada del cordón, 0 = otra cosa, 255 = no se sabe
(no entra en la pérdida). Una zona es "cara superior" solo si una estación del
método de estrías la valida (4 ranuras regulares + 2 bordes); se etiqueta el
rectángulo entre los dos bordes. Es "otra cosa" solo donde no hay nada estriado
cerca. Lo demás queda sin etiqueta: se prefiere no enseñar a enseñar mal.

    python ia/etiquetar.py "fotogramasAncho1/*.jpg" datos_ia
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np

from argos_vision.estrias import (ParametrosEstrias, _franja, _franjas_utiles, _suave,
                                  ancho_de_perfil, mapa_estriado)
from comun import RECORTE, a_trabajo, recortar


def etiquetar(imagen, par=None, malla=8):
    par = par or ParametrosEstrias()
    im, g = a_trabajo(imagen)
    g = g.astype(np.float32)
    H, W = g.shape
    util = _franjas_utiles(g)
    x0, y0, x1, y1 = par.zona_texto
    util[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = False
    m, ang = mapa_estriado(g, util, par)
    rx, ry, rw, rh = RECORTE
    sup = np.zeros((H, W), np.uint8)
    fuera = np.zeros((H, W), np.uint8)  # franjas justo afuera de los bordes: seguro no es cara superior
    rects = []
    n_est = 0
    for y in range(ry + 10, ry + rh - 10, malla):
        for x in range(rx + 10, rx + rw - 10, malla):
            if m[y, x] < par.umbral_estriado:
                continue
            a = ang[y, x]
            nrm = np.array([np.cos(a), np.sin(a)])
            us, s = _franja(g, (x, y), nrm, par.semiancho_perfil, 8)
            if np.isnan(s).any():
                continue
            h = s.shape[0] // 2
            a1 = s[:h].mean(0); a1 = a1 - _suave(a1, 8)
            a2 = s[h + 1:].mean(0); a2 = a2 - _suave(a2, 8)
            if (a1 * a2).sum() / np.sqrt((a1 * a1).sum() * (a2 * a2).sum() + 1e-9) < par.min_correlacion:
                continue
            r = ancho_de_perfil(s.mean(0), par)
            if r is None:
                continue
            _, lin, p = r
            u0, u1 = us[0] + lin[0], us[0] + lin[-1]
            t = np.array([-nrm[1], nrm[0]]) * 6
            for ua, ub in ((u0 - 1.0 * p, u0 - 0.25 * p), (u1 + 0.25 * p, u1 + 1.0 * p)):
                cf = [np.array([x, y]) + u * nrm + sgn * t for u, sgn in ((ua, -1), (ub, -1), (ub, 1), (ua, 1))]
                cv2.fillConvexPoly(fuera, np.round(np.array(cf)).astype(np.int32), 1)
            c = [np.array([x, y]) + u * nrm + sgn * t for u, sgn in ((u0, -1), (u1, -1), (u1, 1), (u0, 1))]
            c = np.round(np.array(c)).astype(np.int32)
            cv2.fillConvexPoly(sup, c, 1)
            rects.append((np.array([x, y], float), a, c))
            n_est += 1
    # rellenar huecos entre estaciones vecinas del mismo tramo (orientación parecida)
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            pi, ai, ci = rects[i]
            pj, aj, cj = rects[j]
            da = abs((ai - aj + np.pi / 2) % np.pi - np.pi / 2)
            if np.linalg.norm(pi - pj) < 30 and da < np.radians(12):
                cv2.fillConvexPoly(sup, cv2.convexHull(np.vstack([ci, cj])), 1)
    et = np.full((H, W), 255, np.uint8)
    cerca = cv2.dilate((m > 0.25).astype(np.uint8), np.ones((7, 7), np.uint8)) | cv2.dilate(sup, np.ones((21, 21), np.uint8))
    et[(cerca == 0) & util] = 0
    et[(fuera > 0) & (sup == 0)] = 0
    et[sup > 0] = 1
    et[~util] = 255
    return recortar(g).astype(np.uint8), recortar(et), n_est


if __name__ == "__main__":
    fuente, salida = sys.argv[1], sys.argv[2]
    os.makedirs(salida, exist_ok=True)
    for ruta in sorted(glob.glob(fuente)):
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        g, et, n = etiquetar(cv2.imread(ruta))
        cv2.imwrite(os.path.join(salida, nombre + "_img.png"), g)
        cv2.imwrite(os.path.join(salida, nombre + "_et.png"), et)
        print(nombre, "estaciones", n, "sup%", round(100 * (et == 1).mean(), 1), "fondo%", round(100 * (et == 0).mean(), 1))
