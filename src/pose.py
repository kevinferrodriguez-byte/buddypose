"""
Envoltura mínima sobre YOLO Pose (Ultralytics) + dibujo del esqueleto con la paleta del proyecto.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import CONF_KEYPOINT, CONF_PERSONA, ESQUELETO, MODELO_POSE


@dataclass
class Persona:
    kxy: np.ndarray      # (17, 2) en píxeles
    kconf: np.ndarray    # (17,)
    caja: np.ndarray     # (4,) x1, y1, x2, y2
    conf: float


def cargar_modelo(nombre: str = MODELO_POSE):
    """Carga YOLO Pose. Si el nombre no existe en la versión instalada intenta con YOLO11."""
    from ultralytics import YOLO
    try:
        return YOLO(nombre)
    except Exception:
        return YOLO("yolo11n-pose.pt")


def detectar_persona_principal(modelo, frame_bgr, conf: float = CONF_PERSONA, imgsz: int = 640) -> Persona | None:
    """Corre YOLO Pose y devuelve la persona con la caja más grande (la más cercana a la cámara)."""
    res = modelo(frame_bgr, verbose=False, conf=conf, imgsz=imgsz)[0]
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return None
    cajas = res.boxes.xyxy.cpu().numpy()
    areas = (cajas[:, 2] - cajas[:, 0]) * (cajas[:, 3] - cajas[:, 1])
    i = int(np.argmax(areas))
    kxy = res.keypoints.xy.cpu().numpy()[i]
    kc = res.keypoints.conf
    kconf = kc.cpu().numpy()[i] if kc is not None else np.ones(len(kxy), dtype=np.float32)
    return Persona(kxy=kxy, kconf=kconf, caja=cajas[i], conf=float(res.boxes.conf.cpu().numpy()[i]))


def _bgr(hex_color: str):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# Colores del esqueleto (paleta BuddyPose). Se conservan los nombres usados por la captura.
AMARILLO = _bgr("#1FB5C1")   # acento: aguamarina (brazos)
ROJO = _bgr("#E30613")       # rojo UAO (articulaciones)
AZUL = _bgr("#062A43")       # azul profundo (bordes y fondos de texto)
BLANCO = (255, 255, 255)


def dibujar_esqueleto(frame, persona: Persona, grosor: int = 3):
    """Dibuja el esqueleto: brazos en aguamarina, resto en blanco, articulaciones en rojo."""
    k, c = persona.kxy, persona.kconf
    brazos = {(5, 7), (7, 9), (6, 8), (8, 10)}
    for a, b in ESQUELETO:
        if c[a] >= CONF_KEYPOINT and c[b] >= CONF_KEYPOINT:
            pa, pb = tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b])
            color = AMARILLO if (a, b) in brazos else BLANCO
            cv2.line(frame, pa, pb, AZUL, grosor + 3, cv2.LINE_AA)
            cv2.line(frame, pa, pb, color, grosor, cv2.LINE_AA)
    for i, (p, ci) in enumerate(zip(k, c)):
        if ci >= CONF_KEYPOINT:
            radio = 6 if i in (9, 10) else 4
            cv2.circle(frame, (int(p[0]), int(p[1])), radio + 2, AZUL, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(p[0]), int(p[1])), radio, ROJO, -1, cv2.LINE_AA)
    return frame


def texto(frame, msg, org, escala=0.7, color=BLANCO, fondo=AZUL, grosor=2):
    """Texto con caja de fondo para que se lea sobre cualquier imagen (cv2 no soporta tildes: evítenlas)."""
    (w, h), base = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
    x, y = org
    cv2.rectangle(frame, (x - 6, y - h - 8), (x + w + 6, y + base + 4), fondo, -1)
    cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor, cv2.LINE_AA)
    return frame
