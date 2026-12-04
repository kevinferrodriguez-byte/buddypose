"""
Clasificadores de señales de buceo (MLP entrenada o reglas) y la lógica temporal que
convierte predicciones por cuadro en señales confirmadas (cada una dispara su comando).
"""
from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .config import (ENFRIAMIENTO, ID_NEUTRAL, MODELS, N_CLASES, PROB_MINIMA,
                     RATIO_MAYORIA, TIEMPO_SOSTENER, VENTANA_SUAVIZADO)
from .features import extraer_features, predecir_reglas


class ClasificadorMLP:
    """Carga la MLP de Keras exportada por el notebook 02 y su estandarizador."""

    nombre = "MLP (Keras)"

    def __init__(self, carpeta: Path = MODELS):
        import tensorflow as tf  # import tardío: TensorFlow tarda en cargar
        self.modelo = tf.keras.models.load_model(carpeta / "mlp_pose.keras")
        esc = json.loads((carpeta / "escalador.json").read_text(encoding="utf-8"))
        self.media = np.array(esc["media"], dtype=np.float32)
        self.desv = np.array(esc["desviacion"], dtype=np.float32)
        self.desv[self.desv < 1e-6] = 1.0

    def probabilidades(self, kxy, kconf) -> np.ndarray | None:
        f = extraer_features(kxy, kconf)
        if f is None:
            return None
        x = ((f - self.media) / self.desv)[None, :]
        return np.asarray(self.modelo(x, training=False))[0]


class ClasificadorReglas:
    """Reglas heurísticas (ángulos y posiciones relativas). Devuelve una 'probabilidad' one-hot."""

    nombre = "Reglas heurísticas"

    def probabilidades(self, kxy, kconf) -> np.ndarray | None:
        c = predecir_reglas(kxy, kconf)
        if c is None:
            return None
        p = np.zeros(N_CLASES, dtype=np.float32)
        p[c] = 1.0
        return p


def modelo_mlp_disponible(carpeta: Path = MODELS) -> bool:
    return (carpeta / "mlp_pose.keras").exists() and (carpeta / "escalador.json").exists()


class DisparadorComandos:
    """
    Suaviza las predicciones y decide cuándo disparar un comando.

    1. Voto de mayoría sobre los últimos N cuadros (evita parpadeos).
    2. La pose estable debe sostenerse TIEMPO_SOSTENER segundos.
    3. Tras disparar, el comando queda "desarmado" hasta volver a neutral o cambiar
       de pose (evita que una pose sostenida dispare 20 veces).
    4. Enfriamiento mínimo entre comandos.
    """

    def __init__(self, ventana=VENTANA_SUAVIZADO, ratio=RATIO_MAYORIA, prob_min=PROB_MINIMA,
                 sostener=TIEMPO_SOSTENER, enfriamiento=ENFRIAMIENTO):
        self.votos = deque(maxlen=ventana)
        self.ratio, self.prob_min = ratio, prob_min
        self.sostener, self.enfriamiento = sostener, enfriamiento
        self.candidato, self.desde = ID_NEUTRAL, 0.0
        self.armado = True
        self.ultimo_disparo = -1e9

    def actualizar(self, probs: np.ndarray | None, t: float | None = None):
        """Devuelve (clase_estable, confianza, progreso_0a1, comando_disparado_o_None)."""
        t = time.monotonic() if t is None else t
        if probs is None:
            self.votos.append(ID_NEUTRAL)
            conf = 0.0
        else:
            c = int(np.argmax(probs))
            conf = float(probs[c])
            self.votos.append(c if conf >= self.prob_min else ID_NEUTRAL)

        clase, n = Counter(self.votos).most_common(1)[0]
        estable = clase if n / self.votos.maxlen >= self.ratio else ID_NEUTRAL

        if estable == ID_NEUTRAL:
            self.candidato, self.armado = ID_NEUTRAL, True
            return ID_NEUTRAL, conf, 0.0, None

        if estable != self.candidato:
            self.candidato, self.desde, self.armado = estable, t, True

        progreso = min(1.0, (t - self.desde) / max(self.sostener, 1e-6)) if self.armado else 1.0
        disparo = None
        if self.armado and progreso >= 1.0 and (t - self.ultimo_disparo) >= self.enfriamiento:
            disparo = estable
            self.armado = False
            self.ultimo_disparo = t
        return estable, conf, progreso, disparo
