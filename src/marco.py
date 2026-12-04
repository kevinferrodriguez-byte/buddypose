"""
Marco marino de la cámara: cielo, lancha de buceo, superficie, peces, buzos,
corales y arena alrededor del video en vivo.

El PNG tiene una "ventana" transparente de 896 x 504 px (16:9) donde se pega
la imagen de la cámara en cada cuadro.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import RAIZ

ASSETS = RAIZ / "assets"
VENTANA = (192, 208, 896, 504)  # x, y, ancho, alto dentro del marco de 1280 x 880


def _leer_rgba(ruta):
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"No se encontró {ruta}")
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return img


def recortar_y_escalar(frame, ancho: int, alto: int):
    """Escala la imagen para cubrir ancho x alto sin deformarla y recorta el sobrante del centro."""
    fh, fw = frame.shape[:2]
    esc = max(ancho / fw, alto / fh)
    nw, nh = int(round(fw * esc)), int(round(fh * esc))
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_LINEAR)
    x0, y0 = (nw - ancho) // 2, (nh - alto) // 2
    return img[y0:y0 + alto, x0:x0 + ancho]


class Marco:
    def __init__(self, ruta=ASSETS / "marco_buceo.png", ventana=VENTANA):
        rgba = _leer_rgba(ruta)
        self.base = np.ascontiguousarray(rgba[..., :3])
        self.v = ventana
        x, y, w, h = ventana
        a = rgba[y:y + h, x:x + w, 3:].astype(np.float32) / 255.0
        self.alfa = a                                            # 0 = se ve la cámara
        self.arte = rgba[y:y + h, x:x + w, :3].astype(np.float32) * a

    def componer(self, frame_bgr):
        """Devuelve el marco completo (BGR) con la cámara dentro de la ventana."""
        x, y, w, h = self.v
        cam = recortar_y_escalar(frame_bgr, w, h).astype(np.float32)
        out = self.base.copy()
        out[y:y + h, x:x + w] = (cam * (1.0 - self.alfa) + self.arte).astype(np.uint8)
        return out


def marco_apagado():
    """Imagen (BGR) del marco con el mensaje de 'enciende la cámara'."""
    return _leer_rgba(ASSETS / "marco_apagado.png")[..., :3]
