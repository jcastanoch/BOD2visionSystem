"""U-Net ligera para segmentar la cara superior estriada del cordón.

Bloques separables en profundidad (como MobileNet): cada convolución 3x3 se hace
canal por canal y luego se mezclan canales con una 1x1. Unos 60 mil parámetros
(~0.25 MB en float32); pensada para correr con OpenCV DNN en una Raspberry Pi.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Sep(nn.Module):
    def __init__(self, ci, co, s=1):
        super().__init__()
        self.dw = nn.Conv2d(ci, ci, 3, s, 1, groups=ci, bias=False)
        self.b1 = nn.BatchNorm2d(ci)
        self.pw = nn.Conv2d(ci, co, 1, bias=False)
        self.b2 = nn.BatchNorm2d(co)

    def forward(self, x):
        x = F.relu6(self.b1(self.dw(x)))
        return F.relu6(self.b2(self.pw(x)))


class UNetLigera(nn.Module):
    def __init__(self, c=(16, 24, 32, 48, 64)):
        super().__init__()
        self.e0 = nn.Sequential(nn.Conv2d(1, c[0], 3, 1, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU6(), Sep(c[0], c[0]))
        self.e1 = nn.Sequential(Sep(c[0], c[1], 2), Sep(c[1], c[1]))
        self.e2 = nn.Sequential(Sep(c[1], c[2], 2), Sep(c[2], c[2]))
        self.e3 = nn.Sequential(Sep(c[2], c[3], 2), Sep(c[3], c[3]))
        self.e4 = nn.Sequential(Sep(c[3], c[4], 2), Sep(c[4], c[4]))
        self.d3 = Sep(c[4] + c[3], c[3])
        self.d2 = Sep(c[3] + c[2], c[2])
        self.d1 = Sep(c[2] + c[1], c[1])
        self.d0 = Sep(c[1] + c[0], c[0])
        self.sal = nn.Conv2d(c[0], 1, 1)

    @staticmethod
    def _sube(x, ref):
        # factor fijo 2 (la entrada debe tener alto y ancho múltiplos de 16): así el
        # ONNX no tiene formas dinámicas y lo carga OpenCV DNN
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

    def forward(self, x):
        x0 = self.e0(x)
        x1 = self.e1(x0)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        y = self.d3(torch.cat([self._sube(x4, x3), x3], 1))
        y = self.d2(torch.cat([self._sube(y, x2), x2], 1))
        y = self.d1(torch.cat([self._sube(y, x1), x1], 1))
        y = self.d0(torch.cat([self._sube(y, x0), x0], 1))
        return self.sal(y)  # logit de "cara superior"
