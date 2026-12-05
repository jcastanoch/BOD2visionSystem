"""Salidas visuales de un fotograma: el fotograma anotado y una imagen por cada etapa.

* :func:`anotar` dibuja sobre el fotograma el ancho estimado, la medida de cada método y,
  sobre el cordón, las estaciones con sus bordes y ranuras. Es el cuadro del video de salida.
* :func:`imagenes_etapas` devuelve una imagen por etapa del procesamiento (ver la lista
  en :mod:`argos_vision.rasgado`), a partir del diagnóstico que llenan
  ``medir_fotograma(..., diag=...)``.
* :func:`mosaico` junta varias imágenes en una cuadrícula con su título.

Colores (BGR, los mismos en todas las imágenes):
borde del cordón = magenta, ranura = rojo, cordón medido = verde, boquilla = magenta,
anillo de búsqueda = cian, recorte = blanco, zona ignorada = rojo translúcido.
"""
from __future__ import annotations

import cv2
import numpy as np

from .rasgado import (MALLA_BAJO_UMBRAL, MALLA_BORDE, MALLA_DIRECCION, MALLA_ESTACION, MALLA_GIRO, MOTIVOS,
                      Resultado)

MAGENTA, ROJO, VERDE, CIAN, BLANCO, AMARILLO, NARANJA, GRIS, AZUL = (
    (255, 0, 255), (0, 0, 255), (0, 220, 0), (255, 255, 0), (255, 255, 255), (0, 255, 255), (0, 165, 255),
    (150, 150, 150), (255, 120, 0))
NOMBRE = {"rasgado": "Rasgado", "perfilnet": "PerfilNet"}


# ------------------------------------------------------------------ utilidades de dibujo
def texto(v, txt, org, escala=0.6, color=BLANCO, grosor=2):
    """Texto con contorno negro, legible sobre el cemento claro."""
    cv2.putText(v, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), grosor + 3, cv2.LINE_AA)
    cv2.putText(v, txt, org, cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)


def titulo(imagen, txt, alto=None):
    """Añade encima de la imagen una franja negra con un título (partido en líneas si no cabe)."""
    im = a_color(imagen)
    W = im.shape[1]
    esc = float(np.clip(W / 1000.0, 0.45, 0.8))
    lineas, actual = [], ""
    for palabra in txt.split():
        prueba = (actual + " " + palabra).strip()
        if cv2.getTextSize(prueba, cv2.FONT_HERSHEY_SIMPLEX, esc, 1)[0][0] > W - 16 and actual:
            lineas.append(actual)
            actual = palabra
        else:
            actual = prueba
    lineas.append(actual)
    paso = int(32 * esc + 8)
    barra = np.zeros((alto or paso * len(lineas) + 6, W, 3), np.uint8)
    for i, l in enumerate(lineas):
        cv2.putText(barra, l, (8, paso * (i + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, esc, BLANCO, 1, cv2.LINE_AA)
    return np.vstack([barra, im])


def a_color(im):
    im = np.asarray(im)
    if im.dtype != np.uint8:
        im = np.clip(im, 0, 255).astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im.copy()


def mapa_color(m, vmin=0.0, vmax=1.0, cmap=cv2.COLORMAP_INFERNO):
    u = np.clip((np.asarray(m, np.float32) - vmin) / (vmax - vmin + 1e-9), 0, 1)
    return cv2.applyColorMap((u * 255).astype(np.uint8), cmap)


def figura_a_imagen(fig):
    """Figura de matplotlib -> imagen BGR (uint8). Cierra la figura."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def mosaico(imagenes, columnas=3, ancho_celda=480):
    """Cuadrícula con las imágenes (ya tituladas) reducidas a ``ancho_celda``."""
    celdas = []
    for im in imagenes:
        im = a_color(im)
        f = ancho_celda / im.shape[1]
        celdas.append(cv2.resize(im, (ancho_celda, max(1, round(im.shape[0] * f))), interpolation=cv2.INTER_AREA))
    filas = []
    for i in range(0, len(celdas), columnas):
        fila = celdas[i:i + columnas]
        alto = max(c.shape[0] for c in fila)
        fila = [np.vstack([c, np.zeros((alto - c.shape[0], c.shape[1], 3), np.uint8)]) for c in fila]
        fila += [np.zeros((alto, ancho_celda, 3), np.uint8)] * (columnas - len(fila))
        filas.append(np.hstack(fila))
    sep = 4
    out = []
    for f in filas:
        out += [f, np.zeros((sep, f.shape[1], 3), np.uint8)]
    return np.vstack(out[:-1]) if out else np.zeros((10, 10, 3), np.uint8)


def _punto(e_punto, normal, u):
    return (int(round(e_punto[0] + u * normal[0])), int(round(e_punto[1] + u * normal[1])))


def dibujar_estacion(v, punto, normal, lineas, color=VERDE, grosor=2, desplazar=(0, 0)):
    """Línea de borde a borde con los bordes en magenta y las ranuras en rojo."""
    ox, oy = desplazar
    p = (punto[0] - ox, punto[1] - oy)
    cv2.line(v, _punto(p, normal, lineas[0]), _punto(p, normal, lineas[-1]), color, grosor, cv2.LINE_AA)
    for j, u in enumerate(lineas):
        es_borde = j in (0, len(lineas) - 1)
        cv2.circle(v, _punto(p, normal, u), 3 if es_borde else 2, MAGENTA if es_borde else ROJO, -1, cv2.LINE_AA)


def reducir(imagen, escala):
    h0, w0 = imagen.shape[:2]
    if escala == 1.0:
        return imagen.copy()
    return cv2.resize(imagen, (round(w0 * escala), round(h0 * escala)), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ fotograma anotado
def _linea_metodo(res: Resultado):
    nombre = NOMBRE.get(res.metodo, res.metodo)
    if res.valido:
        return f"{nombre}: {res.ancho_mm:.1f} mm (+-{res.desviacion_mm:.1f}, {len(res.estaciones)} est.)", AMARILLO
    return f"{nombre}: rechazado - {MOTIVOS.get(res.motivo, res.motivo)}", (90, 90, 255)


def anotar(imagen, principal: Resultado, otro: Resultado | None = None, n=None, t=None, estimado=None,
           objetivo_mm=None, discrepancia_mm=2.0, max_estaciones=6):
    """Fotograma anotado a la resolución de trabajo (el cuadro del video de salida).

    Barra superior, línea 1: número y tiempo del fotograma y el **ancho estimado** (mediana
    de las últimas medidas válidas del método principal, el valor que usaría el control),
    con su diferencia respecto al objetivo. Línea 2: la medida de este fotograma con el
    método principal y, si se da ``otro``, con el otro método (en naranja si difieren más
    de ``discrepancia_mm``). Sobre el cordón: las estaciones del consenso del método
    principal y el ancho junto a la más cercana a la boquilla.
    """
    v = reducir(imagen, principal.escala)
    H, W = v.shape[:2]
    for e in principal.estaciones[:max_estaciones]:
        dibujar_estacion(v, e.punto, e.normal, e.lineas)
    if otro is not None:
        for e in otro.estaciones[:3]:
            dibujar_estacion(v, e.punto, e.normal, e.lineas, color=NARANJA, grosor=1)
    if principal.valido and principal.estaciones:
        e = principal.estaciones[0]
        fin = _punto(e.punto, e.normal, e.lineas[-1])
        org = (int(min(max(fin[0] + 10, 5), W - 130)), int(min(max(fin[1] + 10, 110), H - 10)))
        texto(v, f"{principal.ancho_mm:.1f} mm", org, 0.8, VERDE)
    alto_barra = 72 if otro is None else 98
    cv2.rectangle(v, (0, 0), (W, alto_barra), (0, 0, 0), -1)
    pre = "" if n is None else f"f{n}" + ("" if t is None else f"  {t:.1f} s") + "   "
    if estimado is not None:
        l1 = f"{pre}Ancho estimado: {estimado:.1f} mm"
        if objetivo_mm:
            l1 += f"  (objetivo {objetivo_mm:.0f}, dif. {estimado - objetivo_mm:+.1f})"
        c1 = BLANCO
    else:
        l1, c1 = f"{pre}Ancho estimado: sin datos recientes", GRIS
    cv2.putText(v, l1, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c1, 2, cv2.LINE_AA)
    l2, c2 = _linea_metodo(principal)
    cv2.putText(v, l2, (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c2, 2, cv2.LINE_AA)
    if otro is not None:
        l3, c3 = _linea_metodo(otro)
        if otro.valido and principal.valido:
            d = principal.ancho_mm - otro.ancho_mm
            l3 += f"  dif. {d:+.1f}"
            c3 = NARANJA if abs(d) > discrepancia_mm else BLANCO
        elif not otro.valido:
            c3 = GRIS
        cv2.putText(v, l3, (8, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c3, 2, cv2.LINE_AA)
    return v


# ------------------------------------------------------------------ imágenes por etapa
def _recorte(diag, im):
    x0, y0, x1, y1 = diag["recorte"]
    return im[y0:y1, x0:x1]


def _anillo(v, diag, desplazar=(0, 0), grosor=1):
    cx, cy = diag["boquilla"]
    ox, oy = desplazar
    c = (int(round(cx - ox)), int(round(cy - oy)))
    for r in diag["radios"]:
        cv2.circle(v, c, int(r), CIAN, grosor, cv2.LINE_AA)
    cv2.circle(v, c, 6, MAGENTA, 2, cv2.LINE_AA)


def etapa_entrada(imagen, diag):
    v = reducir(imagen, diag["escala"])
    malo = ~diag["util"]
    if malo.any():
        roja = v.copy()
        roja[malo] = (0.5 * roja[malo] + 0.5 * np.array(ROJO)).astype(np.uint8)
        v = roja
    x0, y0, x1, y1 = diag["recorte"]
    cv2.rectangle(v, (x0, y0), (x1 - 1, y1 - 1), BLANCO, 2)
    _anillo(v, diag, grosor=2)
    return titulo(v, "1. Entrada: zona ignorada (rojo), recorte (blanco), anillo de busqueda (cian)")


def etapa_valles(diag):
    v = mapa_color(diag["valles"], 0, 1, cv2.COLORMAP_INFERNO)
    x0, y0 = diag["recorte"][:2]
    _anillo(v, diag, (x0, y0))
    return titulo(v, "2. Valles: lineas oscuras realzadas (hessiana)")


def etapa_direccion(diag):
    ang, coh = diag["angulo"], diag["coherencia"]
    hsv = np.zeros(ang.shape + (3,), np.uint8)
    hsv[..., 0] = ((ang % np.pi) / np.pi * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = (np.clip(coh, 0, 1) * 255).astype(np.uint8)
    v = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    x0, y0 = diag["recorte"][:2]
    _anillo(v, diag, (x0, y0))
    # rueda de colores: qué color corresponde a cada dirección de la normal
    r, c = 22, (v.shape[1] - 30, 30)
    for k in range(36):
        a = k * np.pi / 36
        col = cv2.cvtColor(np.uint8([[[int(a / np.pi * 179), 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        for s in (1, -1):
            cv2.line(v, c, (int(c[0] + s * r * np.cos(a)), int(c[1] + s * r * np.sin(a))), col, 2)
    return titulo(v, "3. Direccion normal a las ranuras (color) y coherencia (brillo)")


def etapa_mapa(diag):
    m = diag["mapa"]
    v = mapa_color(m, 0, 1, cv2.COLORMAP_VIRIDIS)
    cont, _ = cv2.findContours((m > diag["umbral"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cont, -1, BLANCO, 1, cv2.LINE_AA)
    x0, y0 = diag["recorte"][:2]
    _anillo(v, diag, (x0, y0))
    return titulo(v, f"4. Mapa de rasgado (contorno: umbral {diag['umbral']:.2f})")


def etapa_estaciones(diag):
    g = _recorte(diag, diag["gris"])
    v = a_color(0.6 * g + 40)
    x0, y0 = diag["recorte"][:2]
    _anillo(v, diag, (x0, y0))
    estilo = {MALLA_BAJO_UMBRAL: (GRIS, 1), MALLA_DIRECCION: (NARANJA, 3), MALLA_GIRO: (AMARILLO, 3),
              MALLA_BORDE: (AZUL, 3), MALLA_ESTACION: (VERDE, 4)}
    cuenta = {k: 0 for k in estilo}
    for (x, y), est in diag.get("malla", {}).items():
        col, r = estilo[est]
        cuenta[est] += 1
        p = (x - x0, y - y0)
        if est == MALLA_DIRECCION:
            cv2.drawMarker(v, p, col, cv2.MARKER_TILTED_CROSS, 8, 2)
        else:
            cv2.circle(v, p, r, col, -1 if est != MALLA_BAJO_UMBRAL else 1, cv2.LINE_AA)
    leyenda = [(VERDE, f"estacion ({cuenta[MALLA_ESTACION]})"), (NARANJA, f"direccion distinta ({cuenta[MALLA_DIRECCION]})"),
               (AMARILLO, f"curva ({cuenta[MALLA_GIRO]})"), (AZUL, f"sale de la imagen ({cuenta[MALLA_BORDE]})"),
               (GRIS, f"poco rasgado ({cuenta[MALLA_BAJO_UMBRAL]})")]
    for i, (col, t) in enumerate(leyenda):
        texto(v, t, (8, 18 + 18 * i), 0.45, col, 1)
    return titulo(v, "5. Estaciones: puntos del anillo con rasgado alto")


def etapa_lecturas(diag, metodo):
    """Cada estación sobre el recorte: verde si su perfil dio un ancho, rojo si no; con su número."""
    g = _recorte(diag, diag["gris"])
    v = a_color(0.7 * g + 30)
    x0, y0 = diag["recorte"][:2]
    _anillo(v, diag, (x0, y0))
    for k, lec in enumerate(diag.get("lecturas", [])):
        lineas = _lineas_lectura(lec)
        p = lec["punto"]
        if lineas is not None:
            dibujar_estacion(v, p, lec["normal"], lineas, VERDE, 1, (x0, y0))
        else:
            q = (p[0] - x0, p[1] - y0)
            cv2.line(v, _punto(q, lec["normal"], -12), _punto(q, lec["normal"], 12), ROJO, 1, cv2.LINE_AA)
        if k < 12 or lineas is not None:
            texto(v, str(k + 1), (p[0] - x0 + 4, p[1] - y0 - 4), 0.4, BLANCO, 1)
    n = len(diag.get("lecturas", []))
    ok = sum(_lineas_lectura(lec) is not None for lec in diag.get("lecturas", []))
    return titulo(v, f"6. Lectura de perfiles ({NOMBRE[metodo]}): {ok} de {n} estaciones con ancho")


def _lineas_lectura(lec):
    """Posiciones (px a lo largo de la normal, relativas al punto) o None si la lectura falló."""
    us = lec["us"]
    if "lectura" in lec:
        lt = lec["lectura"]
        return None if lt.ancho_mm is None else [float(us[0] + i) for i in lt.lineas]
    r = lec.get("resultado")
    return None if r is None else [float(us[0] + u) for u in r[1]]


def etapa_perfiles(diag, metodo, max_perfiles=6):
    """Gráfica de los perfiles de las primeras estaciones con lo que leyó cada método."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    todas = list(enumerate(diag.get("lecturas", [])))
    if not todas:
        return None
    # primero las estaciones que dieron un ancho; el número es el mismo de la etapa 6
    lecs = sorted(todas, key=lambda kl: _lineas_lectura(kl[1]) is None)[:max_perfiles]
    n = len(lecs)
    cols = 2 if n > 1 else 1
    filas = (n + cols - 1) // cols
    fig, axs = plt.subplots(filas, cols, figsize=(6.4 * cols, 2.3 * filas), squeeze=False, dpi=80)
    for k, (num, lec) in enumerate(lecs):
        ax = axs[k // cols][k % cols]
        us = lec["us"]
        perfil = np.asarray(lec["perfil"], float)
        pn = (perfil - perfil.mean()) / (perfil.std() + 1e-6)
        ax.plot(us, pn, color="0.45", lw=1, label="perfil (gris normalizado)")
        lineas = _lineas_lectura(lec)
        if metodo == "rasgado":
            lt = lec["lectura"]
            d = np.asarray(lt.senal, float)
            ax.plot(us, d / (np.abs(d).max() + 1e-6) * 2, color="tab:blue", lw=1, label="señal de valles")
            estado = f"{lt.ancho_mm:.1f} mm" if lt.ancho_mm is not None else f"rechazada: {lt.motivo}"
        else:
            prob = lec["prob"]
            ax.fill_between(us, 0, prob[2] * 2, color="tab:green", alpha=0.15, label="dentro (red)")
            ax.plot(us, prob[1] * 2, color="tab:red", lw=1.2, label="ranura (red)")
            ax.plot(us, prob[0] * 2, color="tab:purple", lw=1.2, label="borde (red)")
            ax.axhline(lec["umbral"] * 2, color="tab:red", lw=0.6, ls=":")
            r = lec["resultado"]
            estado = f"{r[0]:.1f} mm (confianza {r[3]:.2f})" if r is not None else f"rechazada: {lec['motivo']}"
        if lineas is not None:
            for j, u in enumerate(lineas):
                ax.axvline(u, color="tab:purple" if j in (0, len(lineas) - 1) else "tab:red", lw=1, ls="--")
        ax.set_title(f"Estación {num + 1}: {estado}", fontsize=9, color="green" if lineas is not None else "firebrick")
        ax.tick_params(labelsize=7)
        ax.set_xlim(us[0], us[-1])
        if k == 0:
            ax.legend(fontsize=6, loc="lower left", ncol=2)
    for k in range(n, filas * cols):
        axs[k // cols][k % cols].axis("off")
    fig.supxlabel("px a lo largo de la normal (0 = estación)", fontsize=8)
    fig.tight_layout()
    return titulo(figura_a_imagen(fig), f"6b. Perfiles de las estaciones ({NOMBRE[metodo]})")


def etapa_consenso(diag, res: Resultado):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchos = np.asarray(diag.get("anchos", []), float)
    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=80)
    if len(anchos):
        med = diag["mediana"]
        tol = diag["tolerancia_rel"] * med
        ax.axhspan(med - tol, med + tol, color="tab:green", alpha=0.12, label=f"mediana ± {100 * diag['tolerancia_rel']:.0f} %")
        ax.axhline(med, color="tab:green", lw=1)
        dentro = np.abs(anchos - med) < tol
        x = np.arange(1, len(anchos) + 1)
        ax.scatter(x[dentro], anchos[dentro], color="tab:green", s=22, zorder=3, label="en el consenso")
        ax.scatter(x[~dentro], anchos[~dentro], color="tab:red", s=22, zorder=3, label="fuera")
        ax.set_xlabel("estación con lectura válida", fontsize=8)
        ax.set_ylabel("ancho (mm)", fontsize=8)
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "ninguna estación dio un ancho", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    veredicto = (f"{res.ancho_mm:.1f} mm con {len(res.estaciones)} estaciones" if res.valido
                 else f"rechazado: {MOTIVOS.get(res.motivo, res.motivo)} (mínimo {diag.get('min_estaciones', '?')})")
    ax.set_title(veredicto, fontsize=9, color="green" if res.valido else "firebrick")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    return titulo(figura_a_imagen(fig), f"7. Consenso ({NOMBRE[res.metodo]})")


def imagenes_etapas(imagen, medidas: dict, anotado=None):
    """Una imagen por etapa. ``medidas`` es ``{metodo: (resultado, diag)}``.

    Las etapas 1 a 5 se dibujan con el diagnóstico del primer método (son comunes); la
    lectura de perfiles y el consenso, con el de cada uno. Devuelve una lista de
    ``(nombre_de_archivo, imagen)``.
    """
    out = []
    metodos = list(medidas)
    res0, d0 = medidas[metodos[0]]
    if "gris" in d0:
        out.append(("01_entrada.jpg", etapa_entrada(imagen, d0)))
    if "valles" in d0:
        out += [("02_valles.jpg", etapa_valles(d0)), ("03_direccion.jpg", etapa_direccion(d0)),
                ("04_mapa_rasgado.jpg", etapa_mapa(d0))]
    if "malla" in d0:
        out.append(("05_estaciones.jpg", etapa_estaciones(d0)))
    for m in metodos:
        res, d = medidas[m]
        if d.get("lecturas"):
            out.append((f"06_lecturas_{m}.jpg", etapa_lecturas(d, m)))
            p = etapa_perfiles(d, m)
            if p is not None:
                out.append((f"06b_perfiles_{m}.png", p))
        if "anchos" in d:
            out.append((f"07_consenso_{m}.png", etapa_consenso(d, res)))
    if anotado is not None:
        out.append(("08_resultado.jpg", titulo(anotado, "8. Resultado")))
    return out
