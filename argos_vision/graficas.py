"""Gráficas de una corrida completa (se guardan en ``archivosSalida/<corrida>/``).

Todas se hacen a partir de las filas de ``anchos.csv`` (una por fotograma procesado):

* ``grafica_ancho_tiempo.png``: el ancho de cada método fotograma a fotograma, el ancho
  estimado (lo que usaría el control), el objetivo y, abajo, una marca en cada
  fotograma rechazado, coloreada por motivo.
* ``grafica_histograma.png``: distribución de los anchos medidos por cada método.
* ``grafica_rechazos.png``: cuántos fotogramas midió cada método y por qué rechazó los demás.
* ``grafica_comparacion.png``: PerfilNet contra rasgado en los fotogramas que midieron los
  dos, y la diferencia entre ambos a lo largo del video.
* ``grafica_tiempos.png``: milisegundos por fotograma de cada método.
* ``00_tablero.png``: las anteriores juntas en una sola imagen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rasgado import MOTIVOS

COLOR = {"perfilnet": "tab:blue", "rasgado": "tab:orange"}
NOMBRE = {"perfilnet": "PerfilNet", "rasgado": "Rasgado"}
COLOR_MOTIVO = {"sin_imagen": "0.3", "sin_rasgado": "0.65", "pocas_estaciones": "tab:red", "sin_consenso": "tab:purple"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _col(filas, clave):
    return np.array([float(f[clave]) if f.get(clave) not in ("", None) else np.nan for f in filas])


def _eje_x(filas):
    t = _col(filas, "tiempo_s")
    if np.isfinite(t).all() and len(t):
        return t, "tiempo del video (s)"
    return _col(filas, "fotograma"), "fotograma"


def ancho_tiempo(filas, metodos, objetivo_mm, ruta):
    plt = _plt()
    x, etiqueta = _eje_x(filas)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 5.2), dpi=100, sharex=True,
                                  gridspec_kw=dict(height_ratios=[4, 1]))
    if objetivo_mm:
        ax.axhspan(objetivo_mm * 0.95, objetivo_mm * 1.05, color="0.9", label="objetivo ± 5 %")
        ax.axhline(objetivo_mm, color="0.5", lw=0.8, ls="--")
    for m in metodos:
        w = _col(filas, f"{m}_ancho_mm")
        ax.plot(x, w, ".", ms=3.5, color=COLOR[m], alpha=0.7, label=f"{NOMBRE[m]} ({np.isfinite(w).sum()} medidas)")
    est = _col(filas, "ancho_estimado_mm")
    ax.plot(x, est, "-", color="k", lw=1.4, label="ancho estimado (mediana móvil)")
    ax.set_ylabel("ancho (mm)")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)
    vals = np.concatenate([_col(filas, f"{m}_ancho_mm") for m in metodos])
    vals = vals[np.isfinite(vals)]
    if len(vals):
        lo, hi = np.percentile(vals, [1, 99])
        c = objetivo_mm or np.median(vals)
        ax.set_ylim(min(lo, c * 0.9) - 2, max(hi, c * 1.1) + 2)
    for i, m in enumerate(metodos):
        mot = [f.get(f"{m}_motivo", "") for f in filas]
        for clave, col in COLOR_MOTIVO.items():
            sel = np.array([q == clave for q in mot])
            if sel.any():
                ax2.plot(x[sel], np.full(sel.sum(), i), "|", color=col, ms=9, label=MOTIVOS[clave])
    ax2.set_yticks(range(len(metodos)), [NOMBRE[m] for m in metodos], fontsize=8)
    ax2.set_ylim(-0.6, len(metodos) - 0.4)
    ax2.set_xlabel(etiqueta)
    ax2.set_title("fotogramas rechazados (color = motivo)", fontsize=8)
    h, lab = ax2.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    if uniq:
        ax2.legend(uniq.values(), uniq.keys(), fontsize=6, ncol=4, loc="upper right", bbox_to_anchor=(1.0, 1.32),
                   frameon=False)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def histograma(filas, metodos, objetivo_mm, ruta):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=100)
    todos = [w[np.isfinite(w)] for w in (_col(filas, f"{m}_ancho_mm") for m in metodos)]
    if any(len(w) for w in todos):
        allv = np.concatenate([w for w in todos if len(w)])
        bins = np.linspace(np.floor(allv.min()) - 0.5, np.ceil(allv.max()) + 0.5, 40)
        for m, w in zip(metodos, todos):
            if len(w):
                ax.hist(w, bins, alpha=0.55, color=COLOR[m],
                        label=f"{NOMBRE[m]}: mediana {np.median(w):.1f} mm, desv. {w.std():.1f}")
        if objetivo_mm:
            ax.axvline(objetivo_mm, color="k", ls="--", lw=1, label=f"objetivo {objetivo_mm:.0f} mm")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "sin medidas", ha="center", transform=ax.transAxes)
    ax.set_xlabel("ancho (mm)")
    ax.set_ylabel("fotogramas")
    ax.set_title("Distribución de los anchos medidos", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def rechazos(filas, metodos, ruta):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 1.2 + 0.9 * len(metodos)), dpi=100)
    n = len(filas)
    for i, m in enumerate(metodos):
        ok = sum(f.get(f"{m}_valido") == 1 for f in filas)
        ax.barh(i, ok, color="tab:green", label="con medida" if i == 0 else None)
        ax.text(ok / 2, i, f"{ok}", ha="center", va="center", color="w", fontsize=8)
        izq = ok
        for clave, col in COLOR_MOTIVO.items():
            k = sum(f.get(f"{m}_motivo") == clave for f in filas)
            if k:
                ax.barh(i, k, left=izq, color=col, label=MOTIVOS[clave] if i == 0 else None)
                if k > 0.04 * n:
                    ax.text(izq + k / 2, i, f"{k}", ha="center", va="center", color="w", fontsize=8)
                izq += k
    ax.set_yticks(range(len(metodos)), [NOMBRE[m] for m in metodos])
    ax.set_xlabel(f"fotogramas (de {n} procesados)")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(dict(zip(lab, h)).values(), dict(zip(lab, h)).keys(), fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.35 if len(metodos) > 1 else -0.6), ncol=3)
    ax.set_title("Qué pasó con cada fotograma", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def comparacion(filas, ruta):
    plt = _plt()
    a, b = _col(filas, "perfilnet_ancho_mm"), _col(filas, "rasgado_ancho_mm")
    x, etiqueta = _eje_x(filas)
    ambos = np.isfinite(a) & np.isfinite(b)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=100, gridspec_kw=dict(width_ratios=[1, 1.6]))
    if ambos.any():
        lo, hi = min(a[ambos].min(), b[ambos].min()) - 1, max(a[ambos].max(), b[ambos].max()) + 1
        ax1.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax1.scatter(b[ambos], a[ambos], s=10, alpha=0.6)
        ax1.set_xlim(lo, hi)
        ax1.set_ylim(lo, hi)
        d = a[ambos] - b[ambos]
        ax1.set_title(f"{ambos.sum()} fotogramas con las dos medidas\n"
                      f"diferencia media {d.mean():+.2f} mm, |dif.| mediana {np.median(np.abs(d)):.2f} mm", fontsize=9)
        ax2.axhspan(-2, 2, color="0.92")
        ax2.plot(x[ambos], d, ".", ms=4)
        ax2.axhline(0, color="k", lw=0.8)
    else:
        ax1.text(0.5, 0.5, "ningún fotograma medido por los dos", ha="center", transform=ax1.transAxes)
    ax1.set_xlabel("Rasgado (mm)")
    ax1.set_ylabel("PerfilNet (mm)")
    ax2.set_xlabel(etiqueta)
    ax2.set_ylabel("PerfilNet - Rasgado (mm)")
    ax2.set_title("Diferencia a lo largo del video (banda gris: ± 2 mm)", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def tiempos(filas, metodos, ruta):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=100)
    datos, etiquetas = [], []
    for m in metodos:
        t = _col(filas, f"{m}_ms")
        t = t[np.isfinite(t)]
        if len(t):
            datos.append(t)
            etiquetas.append(f"{NOMBRE[m]}\nmediana {np.median(t):.0f} ms")
    if datos:
        ax.boxplot(datos, showfliers=False)
        ax.set_xticks(range(1, len(datos) + 1), etiquetas)
    ax.set_ylabel("ms por fotograma")
    ax.set_title("Tiempo de cálculo", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def todas(filas, metodos, objetivo_mm, carpeta: Path):
    """Hace todas las gráficas y el tablero que las junta. Devuelve las rutas creadas."""
    import cv2

    from .visual import mosaico

    carpeta = Path(carpeta)
    rutas = [carpeta / "grafica_ancho_tiempo.png", carpeta / "grafica_histograma.png",
             carpeta / "grafica_rechazos.png"]
    ancho_tiempo(filas, metodos, objetivo_mm, rutas[0])
    histograma(filas, metodos, objetivo_mm, rutas[1])
    rechazos(filas, metodos, rutas[2])
    if set(metodos) >= {"perfilnet", "rasgado"}:
        rutas.append(carpeta / "grafica_comparacion.png")
        comparacion(filas, rutas[-1])
    rutas.append(carpeta / "grafica_tiempos.png")
    tiempos(filas, metodos, rutas[-1])
    ims = [cv2.imread(str(r)) for r in rutas]
    cv2.imwrite(str(carpeta / "00_tablero.png"), mosaico([i for i in ims if i is not None], columnas=2, ancho_celda=900))
    return rutas
