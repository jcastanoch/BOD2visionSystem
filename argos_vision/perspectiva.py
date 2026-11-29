"""Ancho con corrección exacta de perspectiva a lo largo de un corte (homografía de la recta).

Los métodos de la cámara oblicua (estrías, PerfilNet, Rill-García) encuentran, sobre un
corte que cruza el cordón, la posición en píxeles de 6 líneas: un borde, las ranuras y el
otro borde. La fórmula afín ``W = paso_mm * d_bordes / p`` supone que, a lo largo del
corte, la imagen es una semejanza (ranuras igualmente espaciadas en la imagen). Eso es
solo una aproximación de primer orden.

Modelo exacto. La cara superior del cordón es (localmente) un plano, y el corte es una
recta de la imagen; su preimagen es una recta del plano. La cámara (modelo estenopeico,
ya sin distorsión) restringida a esa recta es una homografía de la recta proyectiva:

    X = (a u + b) / (c u + 1)

donde u es la posición en el corte (px) y X la posición sobre la recta del plano. Tiene 3
grados de libertad. Las ranuras cortan esa recta en puntos igualmente espaciados (teorema
de Tales: rectas paralelas equidistantes cortan cualquier transversal en segmentos
iguales), así que se les puede asignar X_k = paso_mm * k, k = 0..n-1. Con n >= 4 ranuras hay
n ecuaciones y 3 incógnitas: se resuelve por mínimos cuadrados y sobra al menos una
ecuación, que sirve de control (con 4 puntos, el control equivale a que la razón doble
medida coincida con la de 4 puntos equidistantes, 4/3, que es un invariante proyectivo).

Si el corte no es perpendicular al cordón, las distancias sobre la transversal se
alargan por 1/cos(theta), pero igual para ranuras y bordes, y al fijar la separación de
las ranuras en paso_mm el ancho sale perpendicular (de nuevo por Tales).

El ancho es W = X(u_borde_der) - X(u_borde_izq). Los bordes quedan fuera del intervalo de
las ranuras, así que es una extrapolación: se exige que el denominador no se anule
entre los bordes y que la corrección no sea desproporcionada.
"""
from __future__ import annotations

import numpy as np


def ancho_proyectivo(lineas, paso_mm=10.0, max_residuo_rel=0.08, max_correccion=0.25):
    """Ancho en mm a partir de las posiciones (px, crecientes) [borde, ranuras..., borde].

    Devuelve None si el ajuste no es fiable:
    - residuo cuadrático medio de las ranuras mayor que ``max_residuo_rel * paso_mm``;
    - el término proyectivo |c u| supera ``max_correccion`` entre los bordes (la
      perspectiva a lo largo de 5-6 cm del cordón es pequeña; un valor grande indica
      líneas mal ubicadas, no perspectiva);
    - el denominador se anula entre los bordes.
    """
    x = np.asarray(lineas, float)
    ran = x[1:-1]
    n = len(ran)
    if n < 4:
        return None
    # coordenadas normalizadas para que el sistema esté bien condicionado
    x0 = ran.mean()
    s = float(np.mean(np.diff(ran)))
    if s <= 0:
        return None
    u = (x - x0) / s
    ur = u[1:-1]
    X = paso_mm * (np.arange(n) - (n - 1) / 2)
    A = np.column_stack([ur, np.ones(n), -ur * X])
    (a, b, c), *_ = np.linalg.lstsq(A, X, rcond=None)
    den = c * u + 1
    if np.any(den <= 0) or np.max(np.abs(c * u)) > max_correccion:
        return None
    Xr = (a * ur + b) / (c * ur + 1)
    if np.sqrt(np.mean((Xr - X) ** 2)) > max_residuo_rel * paso_mm:
        return None
    Xe = (a * u[[0, -1]] + b) / den[[0, -1]]
    return float(Xe[1] - Xe[0])
