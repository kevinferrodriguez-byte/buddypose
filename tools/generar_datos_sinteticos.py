"""
Genera keypoints SINTÉTICOS con el mismo formato del CSV de captura.

Sirve SOLO para probar que el notebook y la app corren de principio a fin antes de
tener el dataset real. NO lo usen como dataset del proyecto (el enunciado exige
datos propios capturados por el grupo).

Uso:
    python tools/generar_datos_sinteticos.py            -> data/sintetico/sintetico.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASES, N_KP, RAIZ  # noqa: E402

rng = np.random.default_rng(7)

# Posición (codo, muñeca) del brazo del lado DERECHO de la pantalla, en anchos de
# hombro, con origen en el centro de los hombros (y hacia abajo). El lado izquierdo
# se obtiene reflejando x.
BRAZOS = {
    "abajo": ((0.60, 0.85), (0.65, 1.60)),
    "horizontal": ((1.35, 0.00), (2.10, -0.02)),
    "arriba": ((0.65, -0.80), (0.75, -1.60)),
    "aro": ((0.85, -0.75), (0.12, -1.30)),
    "cuello": ((0.55, 0.45), (-0.05, -0.30)),
    "pecho": ((0.60, 0.70), (0.02, 0.45)),
    "cruzado": ((0.30, 0.75), (-0.45, 0.25)),
    "cintura": ((0.95, 0.60), (0.55, 1.20)),
    "mejilla": ((0.60, 0.50), (0.28, -0.85)),
    "hablar": ((0.70, 0.80), (0.75, 0.25)),
}


def poses_de_clase(clave):
    """Devuelve (brazo izquierdo de pantalla, brazo derecho de pantalla)."""
    lado = rng.random() < 0.5
    if clave == "ok":
        return "aro", "aro"
    if clave == "auxilio":
        return ("arriba", "abajo") if lado else ("abajo", "arriba")
    if clave == "sin_aire":
        return ("cuello", "abajo") if lado else ("abajo", "cuello")
    if clave == "poco_aire":
        return ("pecho", "abajo") if lado else ("abajo", "pecho")
    if clave == "frio":
        return "cruzado", "cruzado"
    if clave == "direccion":
        return ("horizontal", "abajo") if lado else ("abajo", "horizontal")
    opciones = ["abajo", "abajo", "cintura", "mejilla", "hablar"]
    return rng.choice(opciones), rng.choice(opciones)


def persona(cx, cy, s, pose_a, pose_b, jitter):
    k = np.zeros((N_KP, 2))
    k[0] = [0, -0.9]
    k[1], k[2] = [-0.15, -1.0], [0.15, -1.0]
    k[3], k[4] = [-0.32, -0.95], [0.32, -0.95]
    k[5], k[6] = [-0.5, 0], [0.5, 0]
    (ca, ma), (cb, mb) = BRAZOS[pose_a], BRAZOS[pose_b]
    k[7], k[9] = [-ca[0], ca[1]], [-ma[0], ma[1]]
    k[8], k[10] = list(cb), list(mb)
    k[7:11] += rng.normal(0, jitter, (4, 2))
    k[11], k[12] = [-0.4, 1.7], [0.4, 1.7]
    k[13], k[14] = [-0.4, 2.6], [0.4, 2.6]
    k[15], k[16] = [-0.4, 3.5], [0.4, 3.5]
    return k * s + np.array([cx, cy])


def main(n_por_toma=60, salida=RAIZ / "data" / "sintetico" / "sintetico.csv"):
    personas = {"angie": 0.06, "kevin": 0.07, "invitado": 0.08}   # variabilidad propia de cada persona
    filas = []
    W, H = 1280, 720
    for p, variab in personas.items():
        sesiones = [1, 2, 3] if p != "invitado" else [1]
        for ses in sesiones:
            for c in CLASES:
                for t in range(2):  # dos tomas por clase y sesión
                    toma = f"{p}_s{ses}_t{c['id']}{t}"
                    s0 = rng.uniform(110, 230)
                    cx0, cy0 = rng.uniform(450, 830), rng.uniform(250, 360)
                    pa, pb = poses_de_clase(c["clave"])
                    for n in range(n_por_toma):
                        if c["clave"] == "neutral" and n % 15 == 0:      # el neutral cambia de gesto
                            pa, pb = poses_de_clase("neutral")
                        s = s0 * rng.uniform(0.97, 1.03)
                        k = persona(cx0 + rng.normal(0, 8), cy0 + rng.normal(0, 5), s, pa, pb, variab)
                        k += rng.normal(0, 0.03 * s, k.shape)
                        conf = rng.uniform(0.75, 0.99, N_KP)
                        conf[11:] = rng.uniform(0.05, 0.5, 6)            # piernas casi nunca visibles
                        if rng.random() < 0.5:                            # YOLO a veces invierte izq/der
                            for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
                                k[[a, b]] = k[[b, a]]
                                conf[[a, b]] = conf[[b, a]]
                        fila = {"timestamp": 0, "persona": p, "sesion": ses, "condicion": "sintetico",
                                "distancia_m": 2.0, "toma_id": toma, "clase_id": c["id"], "clase": c["clave"],
                                "img_w": W, "img_h": H, "persona_conf": 0.9, "img_path": ""}
                        for i in range(N_KP):
                            fila[f"kp{i}_x"], fila[f"kp{i}_y"], fila[f"kp{i}_c"] = k[i, 0], k[i, 1], conf[i]
                        filas.append(fila)
    salida.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(salida, index=False)
    print(f"{len(filas)} filas sintéticas en {salida}")


if __name__ == "__main__":
    main()
