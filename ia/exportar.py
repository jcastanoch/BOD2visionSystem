"""Exporta el modelo entrenado a ONNX (para OpenCV DNN en la Raspberry Pi) y lo verifica.

    python ia/exportar.py modelo_cordon.pt modelo_cordon.onnx
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import torch

from comun import RECORTE
from modelo import UNetLigera


def main(pt, onnx):
    m = UNetLigera()
    m.load_state_dict(torch.load(pt, map_location="cpu"))
    m.eval()
    _, _, w, h = RECORTE
    x = torch.randn(1, 1, h, w)
    torch.onnx.export(m, x, onnx, input_names=["gris"], output_names=["logit"], opset_version=13, dynamo=False)
    net = cv2.dnn.readNetFromONNX(onnx)
    net.setInput(x.numpy())
    y = net.forward()
    with torch.no_grad():
        yt = m(x).numpy()
    print(f"{onnx}: {os.path.getsize(onnx) / 1024:.0f} kB, diferencia máxima OpenCV vs PyTorch {np.abs(y - yt).max():.2e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
