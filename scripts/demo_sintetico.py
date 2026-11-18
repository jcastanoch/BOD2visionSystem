#!/usr/bin/env python3
"""Demostración de extremo a extremo con imágenes sintéticas de verdad conocida.

    python scripts/demo_sintetico.py            # completa (unos 3 minutos)
    python scripts/demo_sintetico.py --rapido   # menos fotogramas

Hace cinco cosas y deja los resultados en ``ejemplos/``:

1. Calibra una cámara simulada con 12 fotos de un tablero (método de Zhang,
   problema P1) y compara con los valores verdaderos, con OpenCV y con el
   problema P1 literal resuelto por SLSQP.
2. Estima dónde está la cama de impresión con una foto del tablero apoyado en ella.
3. Simula una impresión con sobreextrusión, ancho correcto, subextrusión y
   rasgado, vista por una cámara cenital, con sombras, salpicaduras y luz
   desigual, y la mide con razón fija, como los artículos, con los algoritmos de
   Kazemian y de Barjuei en modo fiel y en modo robusto.
4. Repite la impresión con una cámara oblicua, que es la de la guía del Reto 4, y
   la mide con la cámara calibrada y la vista rectificada.
5. Repite la impresión en las condiciones del artículo de Barjuei: cordón claro
   sobre fondo oscuro y luz uniforme.

Cada fotograma se genera una sola vez y lo miden todos los algoritmos de la sección.
"""
import argparse
import csv
import os
import sys
import time

import _ruta  # noqa: F401
import numpy as np
import cv2

from argos_vision import (Camara, calibrar_imagenes, estimar_pose, puntos_tablero, detectar_esquinas, PlanoCordon,
                          Rectificador, ParametrosKazemian, ParametrosBarjuei, PreparadorRazonFija, PreparadorCalibrado,
                          MonitorExtrusion, dibujar_reporte, calibrar_razon_fija)
from argos_vision.calibracion import inicializar, calibrar
from argos_vision.sintetico import (imagen_tablero, poses_aleatorias, camara_sobre_plano, PerfilCordon, EscenaCordon)

AQUI = os.path.dirname(os.path.abspath(__file__))
SALIDA = os.path.join(os.path.dirname(AQUI), "ejemplos")
OBJETIVO = 38.1          # mm (1.5 in, el ancho objetivo del artículo)
ALTURA_CAPA = 25.4       # mm (1 in)


def titulo(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


def perfil_ancho(y):
    """Ancho nominal a lo largo de la impresión (mm): sobre, correcto, sub y, tras un hueco, correcto."""
    return np.interp(y, [0, 400, 500, 900, 1000, 1300, 1600, 2400], [46, 46, OBJETIVO, OBJETIVO, 32, 32, OBJETIVO, OBJETIVO])


HUECO = (1300.0, 1600.0)


def parte_calibracion(cam_real, rng):
    titulo("1. Calibración de la cámara (Zhang, problema P1)")
    patron, lado = (9, 6), 20.0
    M = puntos_tablero(*patron, lado)
    poses = poses_aleatorias(cam_real, M, 12, rng, distancia=(280.0, 480.0))
    imagenes = [imagen_tablero(cam_real, R, t, *patron, lado, rng) for R, t in poses]
    cv2.imwrite(os.path.join(SALIDA, "tablero_ejemplo.jpg"), imagenes[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
    t0 = time.time()
    res, idx = calibrar_imagenes(imagenes, patron, lado)
    dt_total = time.time() - t0
    esquinas = [detectar_esquinas(imagenes[i], patron) for i in idx]
    t0 = time.time()
    calibrar([M] * len(idx), esquinas, cam_real.ancho, cam_real.alto)
    dt = time.time() - t0
    print(f"Tablero detectado en {len(idx)} de {len(imagenes)} imágenes; {dt_total:.2f} s en total, "
          f"de los que la optimización (pasos 4 a 6) ocupa {dt:.2f} s.")
    print(res.resumen())
    print("\nConvergencia del paso 6 (Levenberg-Marquardt):")
    print("  iter        F (px^2)     lambda   gradiente")
    print(f"  {0:4d}  {res.costo_inicial:14.6f}        --          --   (punto inicial: pasos 4 y 5)")
    for h in res.historial:
        print(f"  {h['iteracion']:4d}  {h['costo']:14.6f}  {h['lambda_']:.1e}  {h['norma_gradiente']:.1e}")
    r = res.restricciones
    print(f"Restricciones en la solución: max|R^T R - I| = {r['R1_ortogonalidad_max']:.1e}, det mín. = {r['R2_det_min']:.9f}, "
          f"profundidad mín. = {r['R3_profundidad_min_mm']:.0f} mm, cotas activas: {r['R4_R5_cotas_activas'] or 'ninguna'}")

    # comparación con OpenCV y con (P1) literal
    Ml = [M] * len(idx)
    ml = esquinas
    obj = [np.c_[M, np.zeros(len(M))].astype(np.float32)] * len(idx)
    rms_cv, K, d, _, _ = cv2.calibrateCamera(obj, [m.astype(np.float32) for m in ml], (cam_real.ancho, cam_real.alto),
                                             None, None, flags=cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    cv_vec = np.array([K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2], d.ravel()[0], d.ravel()[1]])
    lit = None
    try:
        from argos_vision.p1_literal import resolver_p1_literal
        a0, p0, _ = inicializar(Ml, ml, cam_real.ancho, cam_real.alto)
        t0 = time.time()
        lit = resolver_p1_literal(Ml, ml, cam_real.ancho, cam_real.alto, a0, p0)
        dt_lit = time.time() - t0
    except ImportError:
        print("(SciPy no está instalado: se omite la comprobación con el problema P1 literal)")
    nombres = ["alpha", "beta", "gamma", "u0", "v0", "k1", "k2"]
    print("\n  parámetro    verdadero     estimado   ± error est.      OpenCV" + ("    P1 literal" if lit else ""))
    for i, nmb in enumerate(nombres):
        fila = (f"  {nmb:9s} {cam_real.vector[i]:12.4f} {res.camara.vector[i]:12.4f}   ± {res.error_estandar[nmb]:9.4f} "
                f"{cv_vec[i]:12.4f}")
        if lit:
            fila += f" {lit['camara'].vector[i]:12.4f}"
        print(fila)
    print(f"  RMS (px)                 {res.rms:12.4f}                {rms_cv:12.4f}" + (f" {lit['rms']:12.4f}" if lit else ""))
    if lit:
        print(f"\n(P1) literal con SLSQP: {lit['n_variables']} variables, {lit['n_igualdades']} igualdades, "
              f"{lit['n_desigualdades']} desigualdades; {lit['iteraciones']} iteraciones en {dt_lit:.1f} s; "
              f"F = {lit['costo']:.6f} frente a F = {res.costo:.6f} de Levenberg-Marquardt ({res.iteraciones} iteraciones, {dt:.2f} s).")
    res.guardar(os.path.join(SALIDA, "calibracion_demo.json"))
    return res, patron, lado


def parte_plano(cam_real, cam_est, patron, lado, R, t, rng):
    titulo("2. Plano de la cama de impresión")
    M = puntos_tablero(*patron, lado)
    # tablero apoyado en la cama, con su origen desplazado para que quepa en la imagen
    desplaz = np.array([-80.0, -10.0])
    img = imagen_tablero(cam_real, R, t + R[:, :2] @ desplaz, *patron, lado, rng)
    esq = detectar_esquinas(img, patron)
    if esq is None:
        sys.exit("no se detectó el tablero sobre la cama")
    # el tablero se detecta con una de dos orientaciones; se elige la que coincide con la convención de la escena
    mejor = None
    for e in (esq, esq[::-1]):
        Re, te, rms = estimar_pose(cam_est, M, e)
        if mejor is None or np.trace(Re.T @ R) > np.trace(mejor[0].T @ R):
            mejor = (Re, te, rms)
    Re, te, rms = mejor
    te = te - Re[:, :2] @ desplaz            # se devuelve el origen al de la escena
    ang = np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))
    plano = PlanoCordon(Re, te, ALTURA_CAPA)
    print(f"Pose del plano: RMS = {rms:.3f} px; error de orientación = {ang:.3f} grados; "
          f"error de posición = {np.linalg.norm(te - t):.2f} mm; cámara a {plano.altura_camara_mm:.1f} mm de la cara superior del cordón.")
    plano.guardar(os.path.join(SALIDA, "plano_demo.json"))
    return plano


def simular(escena, casos, avances, ventana_y, guardar=()):
    """Genera cada fotograma una vez y lo pasa por el monitor de cada caso.

    ``casos`` es una lista de ``(nombre, preparador, parametros)``. ``ventana_y(avance)``
    da el tramo ``(y0, y1)`` del cordón que ve la ROI. Devuelve, por caso,
    ``(filas, resumen, vistas)``.
    """
    monitores = [MonitorExtrusion(prep, params) for _, prep, params in casos]
    filas = [[] for _ in casos]
    vistas = [[] for _ in casos]
    for k, a in enumerate(avances):
        img = escena.fotograma(a)
        y0, y1 = ventana_y(a)
        verdad = escena.perfil.ancho_verdadero(y0, y1)
        presente = escena.perfil.fraccion_presente(y0, y1)
        for i, ((_, prep, _), mon) in enumerate(zip(casos, monitores)):
            rep = mon.procesar(img, tiempo=k / 3.0)     # 3 fotogramas procesados por segundo, como en Kazemian
            filas[i].append(dict(k=k, avance=a, verdad=verdad, presente=presente,
                                 valido=rep.medida.valido, motivo=rep.medida.motivo, ancho=rep.medida.ancho_mm,
                                 informado=rep.ancho_mm, estado=rep.estado, estable=rep.estable,
                                 ms=rep.tiempo_proceso_ms))
            if k in guardar:
                vistas[i].append(dibujar_reporte(img, rep, prep))
    salida = []
    for (nombre, _, _), f_caso, v_caso in zip(casos, filas, vistas):
        # completos: hay cordón en toda la ROI; vacíos: falta material en más de la cuarta parte
        ok = [f for f in f_caso if f["valido"] and np.isfinite(f["verdad"])]
        err = np.array([f["ancho"] - f["verdad"] for f in ok])
        falsos = sum(f["valido"] for f in f_caso if f["presente"] < 0.75)
        perdidos = sum((not f["valido"]) for f in f_caso if np.isfinite(f["verdad"]))
        resumen = dict(nombre=nombre, n=len(f_caso), validos=len(ok),
                       sesgo=float(err.mean()) if len(err) else np.nan,
                       desv=float(err.std()) if len(err) else np.nan,
                       maximo=float(np.abs(err).max()) if len(err) else np.nan,
                       falsos_en_hueco=falsos, perdidos=perdidos, ms=float(np.median([f["ms"] for f in f_caso])),
                       rasgado=any(f["estado"] == "RASGADO_O_SIN_DEPOSITO" for f in f_caso),
                       estados=[f["estado"] for f in f_caso])
        salida.append((f_caso, resumen, v_caso))
    return salida


def imprimir_resumen(resumenes):
    print("\n  caso                                             medidos   sesgo    desv.   máx.|e|  perdidos  falsos  rasgado    ms por")
    print("                                                              (mm)     (mm)     (mm)                       detectado  fotograma")
    for r in resumenes:
        print(f"  {r['nombre']:48s} {r['validos']:3d}/{r['n']:<3d} {r['sesgo']:+7.2f}  {r['desv']:7.2f}  {r['maximo']:7.2f}  "
              f"{r['perdidos']:6d}  {r['falsos_en_hueco']:6d}   {'sí' if r['rasgado'] else 'no':9s} {r['ms']:6.1f}")
    print("  medidos: fotogramas con cordón completo y medida válida, sobre el total. El error se calcula sobre ellos.")
    print("  perdidos: fotogramas con cordón completo que el algoritmo descartó.")
    print("  falsos: fotogramas a los que les falta más de la cuarta parte del cordón y que el algoritmo dio por válidos.")


def guardar_mosaico(nombre, vistas):
    """Une los fotogramas anotados en una fila, a media resolución."""
    fila = np.hstack([cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for v in vistas])
    cv2.imwrite(os.path.join(SALIDA, nombre), fila, [cv2.IMWRITE_JPEG_QUALITY, 88])


def guardar_csv(nombre, filas):
    with open(os.path.join(SALIDA, nombre), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fotograma", "avance_mm", "ancho_verdadero_mm", "valido", "motivo", "ancho_fotograma_mm",
                    "ancho_informado_mm", "estado", "estable"])
        for r in filas:
            w.writerow([r["k"], r["avance"], f"{r['verdad']:.3f}" if np.isfinite(r["verdad"]) else "", int(r["valido"]),
                        r["motivo"], f"{r['ancho']:.3f}" if r["valido"] else "",
                        f"{r['informado']:.3f}" if r["informado"] is not None else "", r["estado"], int(r["estable"])])


def figura(casos, ruta):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib no está instalado: no se genera la figura)")
        return
    fig, ejes = plt.subplots(len(casos), 1, figsize=(9, 2.8 * len(casos)), sharex=True)
    ejes = np.atleast_1d(ejes)
    for ax, (tit, filas) in zip(ejes, casos):
        x = np.array([f["avance"] for f in filas]) / 10.0
        verdad = np.array([f["verdad"] for f in filas])
        med = np.array([f["ancho"] if f["valido"] else np.nan for f in filas])
        inf = np.array([f["informado"] if f["informado"] is not None else np.nan for f in filas])
        ax.axhspan(OBJETIVO * 0.9, OBJETIVO * 1.1, color="#2a9d8f", alpha=0.12, lw=0)
        ax.axvspan(HUECO[0] / 10, HUECO[1] / 10, color="#888888", alpha=0.18, lw=0)
        ax.plot(x, verdad, color="#222222", lw=1.6, label="ancho verdadero en la ROI")
        ax.plot(x, med, "o", ms=3.5, color="#e76f51", label="medida de cada fotograma")
        ax.plot(x, inf, color="#264653", lw=1.3, ls="--", label="medida informada (promedio de las últimas válidas)")
        inval = np.array([not f["valido"] for f in filas])
        if inval.any():
            ax.plot(x[inval], np.full(inval.sum(), 27.0), "x", color="#9b2226", ms=5, label="fotograma descartado")
        fuera = np.isfinite(med) & (med > 51.0)
        if fuera.any():      # medidas falsas muy por encima del intervalo: se marcan en el borde superior
            ax.plot(x[fuera], np.full(fuera.sum(), 51.0), "^", color="#e76f51", ms=5, label="medida falsa (fuera de escala)")
        ax.set_ylabel("ancho (mm)")
        ax.set_ylim(25, 52)
        ax.set_title(tit, fontsize=10, loc="left")
        ax.grid(alpha=0.25)
    for ax in ejes:
        ax.legend(fontsize=7.5, ncol=2, loc="upper right", frameon=False)
    ejes[-1].set_xlabel("avance del cabezal (cm). Banda verde: objetivo ± 10 %. Banda gris: tramo sin material (rasgado)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"Figura: {ruta}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rapido", action="store_true", help="menos fotogramas (para una comprobación rápida)")
    a = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)
    rng = np.random.default_rng(2026)
    cam_real = Camara(992.0, 989.0, 0.0, 487.0, 352.0, -0.12, 0.05, 960, 720)

    res, patron, lado = parte_calibracion(cam_real, rng)
    cam_est = res.camara

    Ro, to = camara_sobre_plano(350.0, 40.0, acimut_grados=90.0, mira=(0.0, 60.0))   # cámara oblicua del cabezal
    plano = parte_plano(cam_real, cam_est, patron, lado, Ro, to, rng)

    paso = 40.0 if a.rapido else 20.0     # mm de avance entre fotogramas procesados (6 cm/s a 3 por segundo: 20 mm)
    avances = np.arange(60.0, 2000.0, paso)
    guardar = {int(140 / paso), int(640 / paso), int(1100 / paso), int(1400 / paso)}
    perfil = PerfilCordon.crear(2400.0, perfil_ancho, np.random.default_rng(7), rugosidad_mm=0.6, huecos=[HUECO], y0=-100.0)
    aspecto = dict(gradiente_luz=0.25, foco_luz=0.25, sombra=0.3, salpicaduras=2.0, brillos=0.02, ruido=3.0)
    base = dict(ancho_objetivo_mm=OBJETIVO, descartar_iniciales=0, paso_fotogramas=1)   # solo se simulan los fotogramas procesados

    # ---- 3. cámara cenital, razón fija (condiciones de los artículos) ----
    titulo("3. Cámara cenital y razón fija: Kazemian y Barjuei en la misma secuencia")
    Rc, tc = camara_sobre_plano(400.0, 0.0)
    escena_c = EscenaCordon(cam_real, Rc, tc, perfil, altura_mm=ALTURA_CAPA, semilla=1, **aspecto)
    roi = (200, 140, 240, 200)
    pieza = PerfilCordon.crear(400.0, OBJETIVO, rng, rugosidad_mm=0.0, y0=-200.0)
    ref = EscenaCordon(cam_real, Rc, tc, pieza, altura_mm=ALTURA_CAPA, textura=4.0, brillos=0.0)
    imgs_ref = [ref.fotograma(x) for x in (0.0, 7.0, 13.0)]
    casos = []
    for nombre, p in (("Kazemian, modo fiel", ParametrosKazemian(modo="fiel", **base)),
                      ("Kazemian, modo robusto", ParametrosKazemian(modo="robusto", **base)),
                      ("Barjuei, modo fiel", ParametrosBarjuei(modo="fiel", polaridad="oscuro", **base)),
                      ("Barjuei, modo robusto", ParametrosBarjuei(modo="robusto", **base))):
        mmpx = calibrar_razon_fija(imgs_ref, OBJETIVO, roi=roi, parametros=p)
        print(f"{nombre}: razón fija = {mmpx:.4f} mm/px ({25.4 / mmpx:.1f} px por pulgada)")
        casos.append((f"cenital, razón fija, {nombre}", PreparadorRazonFija(mmpx, roi), p))
    medio = 0.5 * roi[3] * casos[0][1].mm_por_px
    res_c = simular(escena_c, casos, avances, lambda av: (av - 0.9 * medio, av + 0.9 * medio), guardar)
    for clave, (filas, _, _) in zip(("kazemian_fiel", "kazemian_robusto", "barjuei_fiel", "barjuei_robusto"), res_c):
        guardar_csv(f"secuencia_cenital_{clave}.csv", filas)
    guardar_mosaico("fotogramas_cenital.jpg", res_c[1][2])
    guardar_mosaico("fotogramas_cenital_barjuei.jpg", res_c[3][2])
    imprimir_resumen([r for _, r, _ in res_c])

    # ---- 4. cámara oblicua, calibrada (condiciones del Reto 4) ----
    titulo("4. Cámara oblicua en el cabezal, calibrada y rectificada (condiciones del Reto 4)")
    escena_o = EscenaCordon(cam_real, Ro, to, perfil, altura_mm=ALTURA_CAPA, semilla=1, **aspecto)
    ventana = (-60.0, 5.0, 120.0, 110.0)     # X0, Y0, ancho, largo (mm) en el plano
    rect = Rectificador(cam_est, plano, ventana[:2], ventana[2:])
    prep_o = PreparadorCalibrado(rect)
    print(f"Vista rectificada: {rect.ancho_px} x {rect.alto_px} px a {rect.mm_por_px:.3f} mm/px; "
          f"{100 * rect.fraccion_visible:.0f} % de la ventana dentro de la imagen.")
    ven_y = lambda av: (av + ventana[1] + 0.05 * ventana[3], av + ventana[1] + 0.95 * ventana[3])
    # el mismo video oblicuo medido con razón fija: lo que pasa si se ignora la perspectiva
    escala = 640.0 / cam_real.ancho
    uv = plano.plano_a_imagen(cam_est, np.array([[0.0, ventana[1] + ventana[3] / 2]]))[0] * escala
    roi_o = (int(uv[0] - 110), int(uv[1] - 70), 220, 140)
    pieza_o = EscenaCordon(cam_real, Ro, to, pieza, altura_mm=ALTURA_CAPA, textura=4.0, brillos=0.0)
    pk = ParametrosKazemian(modo="robusto", **base)
    mmpx_o = calibrar_razon_fija([pieza_o.fotograma(x) for x in (0.0, 7.0)], OBJETIVO, roi=roi_o, parametros=pk)
    casos_o = [("oblicua 40°, calibrada, Kazemian robusto", prep_o, pk),
               ("oblicua 40°, calibrada, Barjuei robusto", prep_o, ParametrosBarjuei(modo="robusto", **base)),
               ("oblicua 40°, razón fija, Kazemian robusto", PreparadorRazonFija(mmpx_o, roi_o),
                ParametrosKazemian(modo="robusto", **base))]
    res_o = simular(escena_o, casos_o, avances, ven_y, guardar)
    guardar_mosaico("fotogramas_oblicua.jpg", res_o[0][2])
    cv2.imwrite(os.path.join(SALIDA, "vista_rectificada.png"), prep_o.preparar(escena_o.fotograma(700.0)))
    guardar_csv("secuencia_oblicua_calibrada.csv", res_o[0][0])
    guardar_csv("secuencia_oblicua_calibrada_barjuei.csv", res_o[1][0])
    imprimir_resumen([r for _, r, _ in res_o])

    # ---- 5. condiciones del artículo de Barjuei: cordón claro, fondo oscuro, luz uniforme ----
    titulo("5. Cámara cenital, cordón claro sobre fondo oscuro limpio y luz uniforme (condiciones de Barjuei)")
    # fondo negro y limpio, luz uniforme (figura 3 del artículo)
    claro = dict(gris_cama=35.0, gris_cordon=190.0, gris_pared=160.0, textura=10.0, brillos=0.01,
                 salpicaduras=0.0, gradiente_luz=0.05, ruido=3.0)
    escena_b = EscenaCordon(cam_real, Rc, tc, perfil, altura_mm=ALTURA_CAPA, semilla=2, **claro)
    ref_b = EscenaCordon(cam_real, Rc, tc, pieza, altura_mm=ALTURA_CAPA, **{**claro, "textura": 4.0, "brillos": 0.0,
                                                                          "salpicaduras": 0.0})
    imgs_ref_b = [ref_b.fotograma(x) for x in (0.0, 7.0, 13.0)]
    casos_b = []
    for nombre, p in (("Barjuei, modo fiel", ParametrosBarjuei(modo="fiel", **base)),
                      ("Barjuei, modo robusto", ParametrosBarjuei(modo="robusto", **base)),
                      ("Kazemian, modo robusto", ParametrosKazemian(modo="robusto", polaridad="claro", **base))):
        mmpx = calibrar_razon_fija(imgs_ref_b, OBJETIVO, roi=roi, parametros=p)
        casos_b.append((f"cordón claro, razón fija, {nombre}", PreparadorRazonFija(mmpx, roi), p))
    res_b = simular(escena_b, casos_b, avances, lambda av: (av - 0.9 * medio, av + 0.9 * medio), guardar)
    guardar_mosaico("fotogramas_cordon_claro_barjuei.jpg", res_b[1][2])
    guardar_csv("secuencia_cordon_claro_barjuei_fiel.csv", res_b[0][0])
    guardar_csv("secuencia_cordon_claro_barjuei_robusto.csv", res_b[1][0])
    imprimir_resumen([r for _, r, _ in res_b])

    titulo("Resumen")
    todos = [r for _, r, _ in res_c + res_o + res_b]
    imprimir_resumen(todos)
    for etiqueta, r in (("oblicua calibrada, Kazemian", res_o[0][1]), ("oblicua calibrada, Barjuei", res_o[1][1])):
        orden = [e for i, e in enumerate(r["estados"]) if i == 0 or e != r["estados"][i - 1]]
        print(f"\nSecuencia de estados ({etiqueta}): " + " -> ".join(orden))
    figura([("Cámara cenital, razón fija, Kazemian en modo fiel", res_c[0][0]),
            ("Cámara cenital, razón fija, Kazemian en modo robusto", res_c[1][0]),
            ("Cámara oblicua (40°), calibrada y rectificada, Kazemian en modo robusto", res_o[0][0]),
            ("Cordón claro (condiciones de Barjuei), razón fija, Barjuei en modo fiel", res_b[0][0]),
            ("Cordón claro (condiciones de Barjuei), razón fija, Barjuei en modo robusto", res_b[1][0])],
           os.path.join(SALIDA, "secuencia_demo.png"))
    print(f"Archivos en {SALIDA}/")


if __name__ == "__main__":
    main()
