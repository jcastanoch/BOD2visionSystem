"""Entrena la U-Net ligera con las etiquetas automáticas de ia/etiquetar.py.

    python ia/entrenar.py datos_ia modelo_cordon.pt --corte f15000

Los fotogramas con nombre menor que --corte entrenan y el resto valida
(separación temporal, para no validar con fotogramas casi iguales a los de
entrenamiento).
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from modelo import UNetLigera


def cargar(carpeta):
    datos = []
    for r in sorted(glob.glob(os.path.join(carpeta, "*_img.png"))):
        n = os.path.basename(r)[:-8]
        datos.append((n, cv2.imread(r, 0), cv2.imread(r.replace("_img", "_et"), 0)))
    return datos


def aumentar(g, e, rng):
    H, W = g.shape
    # escala y giro pequeños: el paso de las ranuras cambia con la distancia y la dirección
    esc = rng.uniform(0.8, 1.25)
    ang = rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((W / 2 + rng.uniform(-40, 40), H / 2 + rng.uniform(-30, 30)), ang, esc)
    g = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    e = cv2.warpAffine(e, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=255)
    if rng.random() < 0.5:
        g, e = g[:, ::-1], e[:, ::-1]
    g = g.astype(np.float32)
    g = (g - g.mean()) * rng.uniform(0.6, 1.4) + g.mean() + rng.uniform(-30, 30)
    g = 255 * (np.clip(g, 0, 255) / 255) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.4:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.3, 1.2))
    g = g + rng.normal(0, rng.uniform(0, 6), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, b = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(40, 95))])
        g = cv2.imdecode(b, 0)
    return np.ascontiguousarray(g), np.ascontiguousarray(e)


def tensores(lote):
    x = torch.from_numpy(np.stack([(g.astype(np.float32) / 255 - 0.5) / 0.25 for g, _ in lote])[:, None])
    y = torch.from_numpy(np.stack([e for _, e in lote]).astype(np.int64))
    return x, y


def perdida(logit, y, peso_pos):
    lg = logit[:, 0]
    val = y != 255
    t = (y == 1).float()
    bce = F.binary_cross_entropy_with_logits(lg[val], t[val], pos_weight=torch.tensor(peso_pos))
    p = torch.sigmoid(lg)[val]
    dice = 1 - (2 * (p * t[val]).sum() + 1) / (p.sum() + t[val].sum() + 1)
    return bce + dice


@torch.no_grad()
def evaluar(modelo, datos):
    modelo.eval()
    tp = fp = fn = 0
    for _, g, e in datos:
        x, _ = tensores([(g, e)])
        p = torch.sigmoid(modelo(x))[0, 0].numpy() > 0.5
        tp += np.sum(p & (e == 1)); fp += np.sum(p & (e == 0)); fn += np.sum(~p & (e == 1))
    modelo.train()
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), tp / max(tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datos")
    ap.add_argument("salida")
    ap.add_argument("--corte", default="f15000")
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.semilla)
    rng = np.random.default_rng(a.semilla)
    datos = cargar(a.datos)
    tr = [d for d in datos if d[0] < a.corte]
    va = [d for d in datos if d[0] >= a.corte]
    print(f"entrenamiento {len(tr)} fotogramas, validación {len(va)}")
    pos = sum((e == 1).sum() for _, _, e in tr); neg = sum((e == 0).sum() for _, _, e in tr)
    peso_pos = float(np.clip(neg / max(pos, 1), 1, 4))
    modelo = UNetLigera()
    opt = torch.optim.AdamW(modelo.parameters(), 3e-3, weight_decay=1e-4)
    pasos = a.epocas * max(1, len(tr) // a.lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=pasos)
    t0 = time.time(); k = 0; mejor = -1
    for ep in range(a.epocas):
        orden = rng.permutation(len(tr))
        for i in range(0, len(orden) - a.lote + 1, a.lote):
            lote = [aumentar(tr[j][1], tr[j][2], rng) for j in orden[i:i + a.lote]]
            x, y = tensores(lote)
            l = perdida(modelo(x), y, peso_pos)
            opt.zero_grad(); l.backward(); opt.step(); sched.step(); k += 1
        if (ep + 1) % 10 == 0 or ep == a.epocas - 1:
            pr, rc, iou = evaluar(modelo, va)
            print(f"época {ep + 1:4d}  pérdida {l.item():.3f}  val: precisión {pr:.3f} exhaustividad {rc:.3f} IoU {iou:.3f}  ({time.time() - t0:.0f} s)", flush=True)
            if iou > mejor:
                mejor = iou
                torch.save(modelo.state_dict(), a.salida)
    print("mejor IoU de validación", round(mejor, 3))


if __name__ == "__main__":
    main()
