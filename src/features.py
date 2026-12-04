"""
Ingeniería de características a partir de los 17 keypoints de YOLO Pose.

Decisiones (explicarlas en la sustentación):
1. Solo se usa el TREN SUPERIOR (keypoints 0-10: cara, hombros, codos, muñecas).
   En una sala la cámara del portátil casi nunca ve caderas ni piernas, y las
   señales de buceo elegidas se hacen con los brazos.
2. CANONIZACIÓN IZQ/DER POR PANTALLA: se reordenan los pares izquierdo/derecho
   para que el índice 5 sea siempre el hombro que está a la izquierda de la
   imagen. Así no dependemos de que YOLO acierte la lateralidad anatómica.
3. NORMALIZACIÓN: se centra en el punto medio de los hombros y se divide por el
   ancho de hombros. Esto hace las variables invariantes a la posición en la
   imagen y a la distancia a la cámara (escala).
4. Se agregan variables geométricas: dirección de cada segmento del brazo
   (vector unitario) y ángulo de cada codo.

Vector final: 22 coords + 11 confianzas + 8 direcciones + 2 ángulos = 43 variables.
"""
from __future__ import annotations

import numpy as np

from .config import CONF_KEYPOINT, N_KP, KEYPOINTS

SUPERIOR = list(range(11))                       # 0..10
PARES_LR = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
SEGMENTOS = [(5, 7), (7, 9), (6, 8), (8, 10)]    # brazo y antebrazo de cada lado
CODOS = [(5, 7, 9), (6, 8, 10)]

_NOMBRES_SUP = [
    "nariz", "ojo_a", "ojo_b", "oreja_a", "oreja_b",
    "hombro_a", "hombro_b", "codo_a", "codo_b", "muneca_a", "muneca_b",
]  # a = lado izquierdo de la pantalla, b = lado derecho de la pantalla

NOMBRES_FEATURES = (
    [f"{n}_{e}" for n in _NOMBRES_SUP for e in ("x", "y")]
    + [f"{n}_conf" for n in _NOMBRES_SUP]
    + [f"dir_{_NOMBRES_SUP[i]}_{_NOMBRES_SUP[j]}_{e}" for i, j in SEGMENTOS for e in ("x", "y")]
    + ["angulo_codo_a", "angulo_codo_b"]
)
N_FEATURES = len(NOMBRES_FEATURES)  # 43


def canonizar(kxy: np.ndarray, kconf: np.ndarray):
    """Reordena pares izq/der para que el índice 5 sea el hombro con menor x (izquierda de pantalla)."""
    kxy = np.asarray(kxy, dtype=np.float32).copy()
    kconf = np.asarray(kconf, dtype=np.float32).copy()
    if kxy[5, 0] > kxy[6, 0]:
        for a, b in PARES_LR + [(11, 12), (13, 14), (15, 16)]:
            kxy[[a, b]] = kxy[[b, a]]
            kconf[[a, b]] = kconf[[b, a]]
    return kxy, kconf


def _angulo(a, b, c) -> float:
    """Ángulo ABC en grados (en el vértice b)."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return 0.0
    cos = np.clip(np.dot(v1, v2) / n, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def normalizar(kxy: np.ndarray, kconf: np.ndarray):
    """Devuelve (coords normalizadas 17x2, conf 17, ancho_hombros) o None si los hombros no son fiables."""
    kxy, kconf = canonizar(kxy, kconf)
    if kconf[5] < CONF_KEYPOINT or kconf[6] < CONF_KEYPOINT:
        return None
    centro = (kxy[5] + kxy[6]) / 2.0
    escala = float(np.linalg.norm(kxy[5] - kxy[6]))
    if escala < 1e-3:
        return None
    norm = (kxy - centro) / escala
    norm = np.clip(norm, -6, 6)
    norm[kconf < CONF_KEYPOINT] = 0.0
    return norm, kconf, escala


def extraer_features(kxy: np.ndarray, kconf: np.ndarray) -> np.ndarray | None:
    """Vector de 43 variables a partir de keypoints en píxeles (17x2) y confianzas (17)."""
    r = normalizar(kxy, kconf)
    if r is None:
        return None
    norm, conf, _ = r
    visible = conf >= CONF_KEYPOINT

    coords = norm[SUPERIOR].reshape(-1)                       # 22
    confs = np.clip(conf[SUPERIOR], 0, 1)                     # 11

    dirs = []
    for i, j in SEGMENTOS:                                    # 8
        if visible[i] and visible[j]:
            v = norm[j] - norm[i]
            n = np.linalg.norm(v)
            dirs.extend((v / n).tolist() if n > 1e-6 else [0.0, 0.0])
        else:
            dirs.extend([0.0, 0.0])

    angs = []
    for a, b, c in CODOS:                                     # 2
        angs.append(_angulo(norm[a], norm[b], norm[c]) / 180.0 if visible[[a, b, c]].all() else 0.0)

    return np.concatenate([coords, confs, np.array(dirs), np.array(angs)]).astype(np.float32)


# ----------------------------------------------------------------------------
# Utilidades para el DataFrame de captura
# ----------------------------------------------------------------------------
def columnas_keypoints() -> list[str]:
    cols = []
    for i in range(N_KP):
        cols += [f"kp{i}_x", f"kp{i}_y", f"kp{i}_c"]
    return cols


def fila_a_keypoints(fila) -> tuple[np.ndarray, np.ndarray]:
    """Convierte una fila del CSV (Series o dict) a (kxy 17x2, kconf 17)."""
    kxy = np.array([[fila[f"kp{i}_x"], fila[f"kp{i}_y"]] for i in range(N_KP)], dtype=np.float32)
    kconf = np.array([fila[f"kp{i}_c"] for i in range(N_KP)], dtype=np.float32)
    return kxy, kconf


def dataframe_a_matriz(df):
    """Aplica extraer_features a todo el DataFrame. Devuelve (X, mascara_validas)."""
    arr = df[columnas_keypoints()].to_numpy(dtype=np.float32).reshape(len(df), N_KP, 3)
    X, ok = [], []
    for k in arr:
        f = extraer_features(k[:, :2], k[:, 2])
        ok.append(f is not None)
        if f is not None:
            X.append(f)
    X = np.vstack(X) if X else np.empty((0, N_FEATURES), dtype=np.float32)
    return X, np.array(ok, dtype=bool)


# ----------------------------------------------------------------------------
# Línea base: reglas heurísticas (ángulos, distancias y posiciones relativas)
# ----------------------------------------------------------------------------
# Todo en unidades de "ancho de hombros" con origen en el centro de los hombros.
# El eje y crece hacia ABAJO: la nariz queda cerca de y = -0.9 y el pecho en y > 0.
UMBRALES = {
    "sobre_cabeza": 0.15,      # la muñeca debe pasar la nariz por al menos esto (OK y Auxilio)
    "aro_ancho_max": 1.10,     # OK: distancia horizontal máxima entre muñecas (manos juntas arriba)
    "aro_codo_x": 0.55,        # OK: cada codo por fuera de su hombro (brazos en arco)
    "cruce_x": 0.15,           # Frío: cada muñeca pasa al lado contrario del cuerpo
    "cruce_y": (-0.5, 1.5),    # Frío: rango vertical de las muñecas cruzadas
    "horizontal_dy": 0.60,     # Por allá: |y_muñeca - y_hombro| máximo
    "horizontal_dx": 1.10,     # Por allá: distancia lateral mínima muñeca-hombro hacia afuera
    "codo_recto": 135.0,       # Por allá: ángulo mínimo del codo (brazo estirado)
    "centro_x": 0.35,          # Sin aire / Poco aire: muñeca cerca de la línea media del cuerpo
    "cuello_y": (-0.65, 0.05), # Sin aire: altura del cuello (entre la nariz y la línea de hombros)
    "pecho_y": (0.10, 1.00),   # Poco aire: altura del pecho
}


def _brazo_horizontal(norm, vis, lado: str, u) -> bool:
    h, c, m = (5, 7, 9) if lado == "a" else (6, 8, 10)
    signo = -1.0 if lado == "a" else 1.0      # hacia afuera: -x para el lado a, +x para el b
    if not (vis[h] and vis[m]):
        return False
    dx = (norm[m, 0] - norm[h, 0]) * signo
    dy = abs(norm[m, 1] - norm[h, 1])
    recto = _angulo(norm[h], norm[c], norm[m]) >= u["codo_recto"] if vis[c] else True
    return dy < u["horizontal_dy"] and dx > u["horizontal_dx"] and recto


def predecir_reglas(kxy: np.ndarray, kconf: np.ndarray, u=UMBRALES) -> int | None:
    """Clasificador por reglas. Devuelve el id de la clase (o None si los hombros no son fiables)."""
    r = normalizar(kxy, kconf)
    if r is None:
        return None
    norm, conf, _ = r
    vis = conf >= CONF_KEYPOINT
    nariz_y = norm[0, 1] if vis[0] else -0.9
    ma, mb = norm[9], norm[10]                 # muñeca del lado izquierdo / derecho de la pantalla
    va, vb = vis[9], vis[10]
    arriba_a = va and ma[1] < nariz_y - u["sobre_cabeza"]
    arriba_b = vb and mb[1] < nariz_y - u["sobre_cabeza"]

    # 1) OK: las dos manos arriba, juntas, con los codos abiertos en arco
    if arriba_a and arriba_b:
        codos_abiertos = ((not vis[7] or norm[7, 0] < -u["aro_codo_x"]) and
                          (not vis[8] or norm[8, 0] > u["aro_codo_x"]))
        if abs(ma[0] - mb[0]) < u["aro_ancho_max"] and codos_abiertos:
            return 1
        return 2                                # dos brazos arriba separados = auxilio
    # 2) Auxilio: una sola mano por encima de la cabeza
    if arriba_a or arriba_b:
        return 2
    # 3) Frío: brazos cruzados sobre el pecho
    y0, y1 = u["cruce_y"]
    if va and vb and ma[0] > u["cruce_x"] and mb[0] < -u["cruce_x"] and y0 < ma[1] < y1 and y0 < mb[1] < y1:
        return 5
    # 4) Por allá: un brazo extendido en horizontal
    if _brazo_horizontal(norm, vis, "a", u) or _brazo_horizontal(norm, vis, "b", u):
        return 6
    # 5) Sin aire / Poco aire: una mano en la línea media (cuello o pecho)
    for v, m in ((va, ma), (vb, mb)):
        if v and abs(m[0]) < u["centro_x"]:
            if u["cuello_y"][0] < m[1] < u["cuello_y"][1]:
                return 3
            if u["pecho_y"][0] < m[1] < u["pecho_y"][1]:
                return 4
    return 0


def predecir_reglas_df(df) -> np.ndarray:
    arr = df[columnas_keypoints()].to_numpy(dtype=np.float32).reshape(len(df), N_KP, 3)
    return np.array([predecir_reglas(k[:, :2], k[:, 2]) for k in arr], dtype=object)


def lado_senalado(kxy: np.ndarray, kconf: np.ndarray) -> str | None:
    """Para la señal 'Por allá': devuelve 'derecha' o 'izquierda' (de la pantalla) según qué brazo está más afuera."""
    r = normalizar(kxy, kconf)
    if r is None:
        return None
    norm, conf, _ = r
    vis = conf >= CONF_KEYPOINT
    afuera_a = -(norm[9, 0] - norm[5, 0]) if vis[9] else -9.0
    afuera_b = (norm[10, 0] - norm[6, 0]) if vis[10] else -9.0
    return "derecha" if afuera_b >= afuera_a else "izquierda"
