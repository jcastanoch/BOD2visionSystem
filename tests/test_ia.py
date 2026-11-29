import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ia"))
from medir_ia import BOQUILLA, Red, _cruces, _paso, medir  # noqa: E402

MODELO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ia", "modelos", "cordon_v1.onnx")


def test_cruces_subpixel():
    u = np.arange(-40, 41, dtype=float)
    prob = 1 / (1 + np.exp(-(20.3 - np.abs(u + 0.4)) * 2))
    a, b = _cruces(prob, u)
    assert abs(a - (-20.7)) < 0.1 and abs(b - 19.9) < 0.1


def test_paso_por_autocorrelacion():
    x = np.arange(200, dtype=float)
    g = 120 - 30 * np.cos(2 * np.pi * x / 9.3)
    p = _paso(g, 20, 170)
    assert abs(p - 9.3) < 0.3


@pytest.mark.skipif(not os.path.exists(MODELO), reason="sin modelo")
def test_modelo_carga_y_rechaza_ruido():
    red = Red(MODELO)
    rng = np.random.default_rng(0)
    im = rng.normal(140, 12, (540, 960, 3)).clip(0, 255).astype(np.uint8)
    r = medir(im, red)
    assert not r.valido
    assert r.prob.shape == (272, 480)
