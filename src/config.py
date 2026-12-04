"""
Configuración central del proyecto BuddyPose (señales de buceo con YOLO Pose).

Todo lo que comparten la captura, el entrenamiento y la app vive aquí:
clases/comandos, nombres de keypoints, rutas y parámetros por defecto.
Si cambian una clase, cámbienla SOLO aquí.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"          # CSV de keypoints capturados
DATA_THUMBS = RAIZ / "data" / "thumbs"    # miniaturas de cada muestra (para ejemplos de aciertos/errores)
MODELS = RAIZ / "models"                  # MLP entrenada + escalador + etiquetas
REPORTS = RAIZ / "reports"                # métricas y figuras para la app y la presentación

# ----------------------------------------------------------------------------
# Modelo de pose (el mismo que usó el profesor en clase)
# ----------------------------------------------------------------------------
MODELO_POSE = "yolo26n-pose.pt"           # alternativa si falla: "yolo11n-pose.pt"
CONF_PERSONA = 0.5                        # confianza mínima de la caja de la persona
CONF_KEYPOINT = 0.3                       # por debajo de esto el keypoint se considera no visible

# ----------------------------------------------------------------------------
# Clases: señales de buceo que se hacen con los BRAZOS (0 = sin señal).
# YOLO Pose entrega 17 puntos del cuerpo y ninguno de los dedos, por eso se
# eligieron señales de brazo (OK en superficie, auxilio, sin aire, poco aire,
# frío, dirección) y no las de dedos (OK con los dedos, subir, bajar).
# La imagen se muestra en espejo: tu derecha es la derecha de la pantalla.
# El orden define el id de la clase.
# ----------------------------------------------------------------------------
CLASES = [
    {
        "id": 0, "clave": "neutral", "emoji": "😌", "consejo": "Cuando no quieras dar una orden, muévete con naturalidad: la app aprendió a ignorar esos gestos.", "nombre": "Sin señal", "grupo": "Ninguno",
        "accion": "No hace nada",
        "pose": "Brazos relajados o movimientos naturales: hablar con las manos, tocarse la cara, "
                "acomodarse el pelo, rascarse, caminar.",
    },
    {
        "id": 1, "clave": "ok", "emoji": "👌", "consejo": "Junta las manos sobre la cabeza y abre bien los codos hacia los lados.", "nombre": "OK", "grupo": "Estado",
        "accion": "Confirma que todo está bien",
        "pose": "Ambos brazos forman un aro sobre la cabeza, con las manos tocándose arriba "
                "(es el OK de superficie, visible desde lejos).",
    },
    {
        "id": 2, "clave": "auxilio", "emoji": "🆘", "consejo": "Estira el brazo completo por encima de la cabeza y muévelo de lado a lado.", "nombre": "Auxilio", "grupo": "Emergencia",
        "accion": "Activa la alerta de emergencia",
        "pose": "Un brazo estirado hacia arriba, moviéndolo de lado a lado como un limpiaparabrisas.",
    },
    {
        "id": 3, "clave": "sin_aire", "emoji": "⛔", "consejo": "Mano a la altura del cuello, no del pecho: así no se confunde con Poco aire.", "nombre": "Sin aire", "grupo": "Aire",
        "accion": "Activa el protocolo de sin aire",
        "pose": "Mano plana a la altura del cuello, moviéndola de lado a lado como si cortara.",
    },
    {
        "id": 4, "clave": "poco_aire", "emoji": "🪫", "consejo": "Puño en el centro del pecho, bien por debajo del cuello.", "nombre": "Poco aire", "grupo": "Aire",
        "accion": "Inicia el fin de la inmersión",
        "pose": "Puño cerrado contra el centro del pecho.",
    },
    {
        "id": 5, "clave": "frio", "emoji": "🥶", "consejo": "Cruza los brazos de verdad: cada mano sobre el brazo contrario.", "nombre": "Frío", "grupo": "Sensaciones",
        "accion": "Registra frío en la bitácora",
        "pose": "Brazos cruzados sobre el pecho, frotándose la parte alta de los brazos.",
    },
    {
        "id": 6, "clave": "direccion", "emoji": "🧭", "consejo": "Brazo recto y horizontal, a la altura del hombro. Sirve con cualquier lado.", "nombre": "Por allá", "grupo": "Dirección",
        "accion": "Cambia el rumbo hacia el lado señalado",
        "pose": "Un brazo estirado en horizontal, señalando hacia un lado (sirve izquierda o derecha).",
    },
]
N_CLASES = len(CLASES)
CLAVES = [c["clave"] for c in CLASES]
NOMBRES = [c["nombre"] for c in CLASES]
ID_NEUTRAL = 0

# ----------------------------------------------------------------------------
# Keypoints COCO (17) que entrega YOLO Pose
# ----------------------------------------------------------------------------
KEYPOINTS = [
    "nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der", "muneca_izq", "muneca_der",
    "cadera_izq", "cadera_der", "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der",
]
N_KP = len(KEYPOINTS)

# Conexiones para dibujar el esqueleto
ESQUELETO = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),          # brazos y hombros
    (5, 11), (6, 12), (11, 12),                       # torso
    (11, 13), (13, 15), (12, 14), (14, 16),           # piernas
    (0, 1), (0, 2), (1, 3), (2, 4),                   # cara
]

# ----------------------------------------------------------------------------
# Lógica temporal del disparo de comandos (app)
# ----------------------------------------------------------------------------
VENTANA_SUAVIZADO = 8      # cuadros que se votan
RATIO_MAYORIA = 0.7        # % de la ventana que debe coincidir
PROB_MINIMA = 0.60         # probabilidad mínima de la MLP para aceptar la clase del cuadro
TIEMPO_SOSTENER = 0.5      # segundos que hay que sostener la pose para disparar
ENFRIAMIENTO = 1.2         # segundos mínimos entre dos comandos

# Paleta: rojo UAO + azules del mar
COLORES = {
    "abismo": "#062A43",     # azul profundo (texto y fondos oscuros)
    "oceano": "#0B4F6C",     # azul océano
    "aqua": "#1FB5C1",       # aguamarina
    "espuma": "#EAF5F7",     # fondo claro
    "rojo": "#E30613",       # rojo institucional UAO
    "arena": "#F4B942",      # acento cálido
    "acero": "#7A93A6",
    "blanco": "#FFFFFF",
}
