"""
PASO 3 · BuddyPose: app de Streamlit para practicar señales de buceo en tiempo real.
"""
from __future__ import annotations

import json
import random
import threading
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

try:  # video del navegador (opcional): si la librería falla, la app sigue con las otras fuentes
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    HAY_WEBRTC = True
except Exception:  # noqa: BLE001
    VideoProcessorBase, HAY_WEBRTC = object, False

from src import ui
from src.clasificador import (ClasificadorMLP, ClasificadorReglas, DisparadorComandos,
                              modelo_mlp_disponible)
from src.config import (CLASES, CLAVES, DATA_RAW, ENFRIAMIENTO, MODELO_POSE, NOMBRES, PROB_MINIMA,
                        RAIZ, REPORTS, TIEMPO_SOSTENER)
from src.features import UMBRALES, lado_senalado
from src.marco import Marco, marco_apagado
from src.pose import cargar_modelo, detectar_persona_principal, dibujar_esqueleto

EN_NUBE = str(RAIZ).startswith("/mount/src")   # Streamlit Community Cloud monta el repo en /mount/src

st.set_page_config(page_title="BuddyPose | Señales de buceo", page_icon="🤿", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)
EMOJI = {c["clave"]: c["emoji"] for c in CLASES}


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
_IMG_KW: dict | None = None


def mostrar_imagen(ph, img, **kw):
    """st.image a todo el ancho, compatible con versiones nuevas y viejas de Streamlit."""
    global _IMG_KW
    if _IMG_KW is None:
        try:
            ph.image(img, width="stretch", **kw)
            _IMG_KW = {"width": "stretch"}
            return
        except Exception:
            _IMG_KW = {"use_container_width": True}
    ph.image(img, **_IMG_KW, **kw)


def boton(contenedor, etiqueta, **kw) -> bool:
    try:
        return contenedor.button(etiqueta, width="stretch", **kw)
    except TypeError:
        return contenedor.button(etiqueta, use_container_width=True, **kw)


def tabla(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


@st.cache_resource(show_spinner="Cargando YOLO Pose...")
def modelo_pose(nombre: str):
    if EN_NUBE:  # pocos hilos: el servidor gratis de Streamlit limita (throttle) las apps que gastan mucha CPU
        try:
            import torch
            torch.set_num_threads(2)
        except Exception:  # noqa: BLE001
            pass
    return cargar_modelo(nombre)


@st.cache_resource(show_spinner="Cargando la red neuronal...")
def clasificador_mlp():
    return ClasificadorMLP()


@st.cache_resource
def marco():
    return Marco()


@st.cache_data
def logo_b64():
    return ui.imagen_b64(RAIZ / "assets" / "logo_uao_blanco.png")


def leer_json(ruta):
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def imagen_si_existe(nombre, pie):
    ruta = REPORTS / nombre
    if ruta.exists():
        st.image(str(ruta), caption=pie)
        return True
    return False


def panel_inicial():
    return {"estado": "🟢 Listo para bucear", "chip": "ok", "aire": 200, "rumbo": 0, "sensacion": "Normal",
            "alerta": False, "aviso": None}


def nuevo_objetivo(actual: int | None = None) -> int:
    return random.choice([c["id"] for c in CLASES if c["id"] not in (0, actual)])


def reto_inicial():
    return {"objetivo": nuevo_objetivo(), "puntos": 0, "intentos": 0, "racha": 0, "msg": "", "msg_tipo": ""}


def aplicar_senal(clave: str, p: dict, lado: str | None) -> str:
    """Ejecuta el comando asociado a cada señal sobre el panel de inmersión. Devuelve un resumen."""
    if clave == "ok":
        p.update(estado="✅ Todo bien", chip="ok", alerta=False, aviso=None)
        return "Todo bien, se cancelan las alertas"
    if clave == "auxilio":
        p.update(estado="🚨 Emergencia", chip="mal", alerta=True)
        return "Alerta de emergencia activada"
    if clave == "sin_aire":
        p.update(estado="⛔ Sin aire", chip="mal", aire=0,
                 aviso="<b>⛔ Protocolo sin aire</b><ol><li>Haz la señal a tu compañero (buddy).</li>"
                       "<li>Respira de su fuente de aire alterna.</li><li>Asciendan juntos, despacio.</li></ol>")
        return "Protocolo sin aire"
    if clave == "poco_aire":
        p.update(estado="🪫 Ascenso", chip="aviso", aire=min(p["aire"], 50),
                 aviso="<b>🪫 Fin de la inmersión</b>Asciende despacio con tu compañero y haz una parada "
                       "de seguridad de 3 minutos a 5 metros.")
        return "Inicia el ascenso"
    if clave == "frio":
        p.update(estado="🥶 Frío", chip="aviso", sensacion="Frío 🥶",
                 aviso="<b>🥶 Frío registrado en la bitácora</b>Avísale a tu compañero y consideren terminar la inmersión.")
        return "Frío registrado"
    if clave == "direccion":
        giro = 90 if lado != "izquierda" else -90
        p.update(estado="🧭 Navegando", chip="ok", rumbo=(p["rumbo"] + giro) % 360, aviso=None)
        return f"Rumbo hacia la {lado or 'derecha'}"
    return ""


def calificar_reto(r: dict, senal: int):
    r["intentos"] += 1
    if senal == r["objetivo"]:
        r.update(puntos=r["puntos"] + 1, racha=r["racha"] + 1,
                 msg=f"✅ ¡Bien! Esa es la señal de {NOMBRES[senal]}.", msg_tipo="bien")
        r["objetivo"] = nuevo_objetivo(senal)
    else:
        r.update(racha=0, msg=f"❌ Hiciste {NOMBRES[senal]}; se pedía {NOMBRES[r['objetivo']]}. ¡Otra vez!",
                 msg_tipo="mal")


# ----------------------------------------------------------------------------
# Estado de la sesión
# ----------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("panel", panel_inicial())
ss.setdefault("reto", reto_inicial())
ss.setdefault("historial", [])

# ----------------------------------------------------------------------------
# Barra lateral: ajustes explicados
# ----------------------------------------------------------------------------
with st.sidebar:
    st.subheader("⚙️ Ajustes")
    st.caption("No necesitas tocar nada para usar BuddyPose. Usa estos ajustes solo si la app reconoce "
               "de más, de menos, o si la cámara no abre.")

    st.subheader("🧠 ¿Quién reconoce las señales?")
    hay_mlp = modelo_mlp_disponible()
    opciones_motor = ["Red neuronal (MLP)", "Reglas a mano"]
    motor = st.radio("Motor de reconocimiento", opciones_motor, index=0 if hay_mlp else 1,
                     captions=["Entrenada con nuestro dataset. Es el modelo final.",
                               "Umbrales escritos a mano. Es la línea base para comparar."],
                     label_visibility="collapsed")
    if motor == opciones_motor[0] and not hay_mlp:
        st.warning("Todavía no hay red entrenada en la carpeta models/. Ejecuta el notebook 02; "
                   "mientras tanto se usan las reglas.")
        motor = opciones_motor[1]

    st.subheader("🎚️ Sensibilidad")
    prob_min = st.slider("🎯 Seguridad mínima de la red", 0.30, 0.95, PROB_MINIMA, 0.05,
                         help="Qué tan segura debe estar la red neuronal para aceptar una señal. "
                              "Súbela si dispara sola; bájala si no reconoce.")
    sostener = st.slider("⏳ Segundos sosteniendo la señal", 0.1, 1.5, TIEMPO_SOSTENER, 0.1,
                         help="Cuánto tiempo debes mantener la señal para que cuente. "
                              "Más tiempo evita activaciones por accidente.")
    enfriamiento = st.slider("🫧 Pausa entre señales (s)", 0.3, 3.0, ENFRIAMIENTO, 0.1,
                             help="Tiempo mínimo entre una señal y la siguiente.")

    with st.expander("📷 Cámara y video"):
        fuentes = ["💻 Cámara del computador (OpenCV)", "🌐 Video del navegador (WebRTC)", "📸 Foto del navegador"]
        fuente = st.radio("Fuente de la cámara", fuentes, index=2 if EN_NUBE else 0,
                          help="En tu computador usa OpenCV: es lo más fluido. En la página publicada el servidor no "
                               "tiene cámara: usa la foto (liviana) o el video del navegador (experimental).")
        indice_cam = 0
        if fuente == fuentes[0]:
            indice_cam = st.number_input("Número de cámara", 0, 5, 0,
                                         help="0 es la cámara del portátil. Prueba 1 si tienes una cámara externa.")
        espejo = st.checkbox("Imagen en espejo", True,
                             help="Tu derecha se ve a la derecha, como en un espejo. Debe quedar igual que en la captura.")
        ver_esqueleto = st.checkbox("Dibujar el esqueleto", True,
                                    help="Muestra los puntos que detecta YOLO Pose sobre tu cuerpo.")
        nombre_pose = st.text_input("Modelo de pose", MODELO_POSE,
                                    help="No lo cambies salvo que yolo26n-pose.pt no cargue (alternativa: yolo11n-pose.pt).")

    if boton(st, "🔄 Reiniciar panel, reto y bitácora"):
        ss.panel, ss.reto, ss.historial = panel_inicial(), reto_inicial(), []

    st.markdown(ui.consejo("<b>¿Dispara sola?</b> Sube la seguridad mínima o los segundos. "
                           "<b>¿No reconoce?</b> Aléjate a 2 m y que se vean tus brazos completos."), unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Cabecera y pestañas
# ----------------------------------------------------------------------------
st.markdown(ui.cabecera(logo_b64()), unsafe_allow_html=True)
tab_vivo, tab_sen, tab_como, tab_res, tab_data = st.tabs(
    ["🎥 En vivo", "🤿 Señales", "⚙️ Cómo funciona", "📊 Resultados", "🗂️ Dataset"])

with tab_vivo:
    st.markdown(ui.pasos_uso(), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.5, 2.2])
    with c1:
        encendida = st.toggle("🎥 Encender cámara", key="camara_on")
    with c2:
        modo = st.radio("🎮 ¿Qué quieres hacer?", ["🫧 Práctica libre", "🏆 Reto"], horizontal=True, key="modo")
    with c3:
        st.markdown(ui.consejo("<b>Práctica libre:</b> cada señal ejecuta su comando en el panel. "
                               "<b>Reto:</b> la app te pide señales al azar y te califica."), unsafe_allow_html=True)
    es_reto = modo.endswith("Reto")
    izq, der = st.columns([1.75, 1], gap="large")
    with izq:
        ph_cam = st.empty()
        ph_cmd = st.empty()
        ph_datos = st.empty()
    with der:
        ph_panel = st.empty()
        st.markdown('<div class="subt">🧠 ¿Qué está viendo la red neuronal?</div>', unsafe_allow_html=True)
        ph_probs = st.empty()
        st.markdown('<div class="subt">📜 Bitácora de la inmersión</div>', unsafe_allow_html=True)
        ph_hist = st.empty()

with tab_sen:
    st.markdown(ui.consejo("Seis señales de buceo de cinco grupos, más «Sin señal». Todas se hacen con los "
                           "<b>brazos</b>: YOLO Pose detecta 17 puntos del cuerpo y ninguno en los dedos, por eso "
                           "señales como el OK con los dedos, subir o bajar con el pulgar quedan por fuera.", "🤿"),
                unsafe_allow_html=True)
    st.markdown(ui.guia_senales(), unsafe_allow_html=True)

with tab_como:
    st.markdown(ui.consejo("Así viaja una señal desde la cámara hasta el panel de inmersión. "
                           "Abre cada sección de abajo para ver la explicación técnica.", "🗺️"), unsafe_allow_html=True)
    st.markdown(ui.flujo_sistema(), unsafe_allow_html=True)
    with st.expander("🎯 El problema y el objetivo", expanded=True):
        st.markdown("""
- **Problema:** bajo el agua no se puede hablar. Los buzos se comunican con señales y en el curso **Open Water** hay que
  aprenderlas y ejecutarlas bien. Una señal mal hecha o mal entendida (sin aire, frío, auxilio) es un riesgo de seguridad.
- **Objetivo:** reconocer en tiempo real 6 señales de buceo hechas con los brazos, cada una asociada a un comando,
  con una cámara web y un modelo entrenado con datos propios.
- **Línea del proyecto:** C, estimación de pose y reconocimiento de comandos.
""")
    with st.expander("🤿 ¿Por qué se llama BuddyPose?"):
        st.markdown("""
- **Buddy:** en buceo nunca se baja solo. El *buddy* es tu compañero: vigila tus señales y responde.
- **Pose:** la estimación de pose de YOLO, que ubica los puntos del cuerpo.
- **BuddyPose:** un compañero artificial que lee la pose de tus brazos y entiende tus señales.
- **Inspiración real:** el proyecto europeo CADDY (*Cognitive Autonomous Diving Buddy*) creó un robot submarino
  que actúa como compañero de buceo y reconoce las señales de los buzos.
""")
    with st.expander("🦴 YOLO26n-pose: arquitectura y parámetros"):
        tabla(pd.DataFrame([
            ["Variante", "YOLO26n-pose (nano, la más liviana), el mismo modelo del notebook de clase"],
            ["Entrenamiento previo", "COCO Keypoints: 17 puntos del cuerpo (cara, hombros, codos, muñecas, caderas, rodillas, tobillos)"],
            ["Épocas de ajuste", "0: se usa preentrenado; el enunciado lo permite en la línea C"],
            ["Tamaño de imagen", "640 px"],
            ["Confianza mínima", "0,5 para la persona y 0,3 para que un punto cuente como visible"],
            ["Varias personas", "Se toma la de caja más grande (la más cercana a la cámara)"],
        ], columns=["Parámetro", "Valor"]), hide_index=True)
    with st.expander("📐 De 17 keypoints a 43 variables"):
        st.markdown("""
1. **Solo el tren superior** (puntos 0 a 10): la cámara de un portátil rara vez ve las piernas.
2. **Izquierda y derecha por pantalla:** se reordenan los pares para no depender de que YOLO acierte el lado anatómico.
3. **Normalización por los hombros:** origen en el centro de los hombros y escala igual a su ancho. La misma señal da
   los mismos números estés cerca o lejos, a la izquierda o a la derecha del cuadro.
4. **Variables:** 22 coordenadas + 11 confianzas + 8 direcciones de brazo y antebrazo + 2 ángulos de codo = **43**.
""")
    with st.expander("📏 Reglas heurísticas: umbrales y justificación"):
        u = UMBRALES
        tabla(pd.DataFrame([
            ["👌 OK", f"Dos muñecas {u['sobre_cabeza']} sobre la nariz, separadas < {u['aro_ancho_max']}; codos a > {u['aro_codo_x']} del centro",
             "El aro junta las manos arriba y abre los codos"],
            ["🆘 Auxilio", f"Una sola muñeca {u['sobre_cabeza']} sobre la nariz", "Un brazo estirado arriba supera la cara"],
            ["🥶 Frío", f"Cada muñeca cruza al otro lado (|x| > {u['cruce_x']})", "Al abrazarse, cada mano queda sobre el brazo opuesto"],
            ["🧭 Por allá", f"|Δy| < {u['horizontal_dy']}, Δx > {u['horizontal_dx']}, codo > {u['codo_recto']:.0f}°",
             "Brazo + antebrazo ≈ 1,6 anchos de hombro; 1,1 tolera un codo algo doblado"],
            ["⛔ Sin aire", f"Muñeca al centro (|x| < {u['centro_x']}) entre y = {u['cuello_y'][0]} y {u['cuello_y'][1]}",
             "El cuello está entre la nariz (−0,9) y los hombros (0)"],
            ["🪫 Poco aire", f"Muñeca al centro entre y = {u['pecho_y'][0]} y {u['pecho_y'][1]}", "El puño en el pecho queda bajo los hombros"],
        ], columns=["Señal", "Regla (en anchos de hombro)", "Justificación"]), hide_index=True)
        st.caption("Las reglas se evalúan en este orden y, si ninguna aplica, la respuesta es «Sin señal».")
    with st.expander("🧠 La red neuronal (MLP)"):
        st.markdown("""
- **Arquitectura:** 43 → 64 → 32 → 16 → 7, activación ReLU, Dropout 0,2 y salida softmax (la misma estructura que vimos con MNIST).
- **Entrenamiento:** Adam (tasa 0,001), entropía cruzada categórica, lotes de 32, hasta 200 épocas con EarlyStopping
  (paciencia 15 sobre la pérdida de validación) y ModelCheckpoint del mejor modelo.
- **Estandarización:** con la media y la desviación del entrenamiento únicamente.
- **Comparación:** contra reglas, Árbol de decisión, Random Forest y XGBoost en la pestaña 📊 Resultados.
""")
    with st.expander("🧪 Partición sin fuga de información"):
        st.markdown("""
Cuadros seguidos de una misma toma son casi idénticos. Si se parte al azar, la prueba se llena de «gemelos» del
entrenamiento y el accuracy sale inflado. Por eso:
- **Prueba:** la sesión 3 de cada uno (otro cuarto, otro fondo) + la persona invitada completa. El modelo nunca las ve al entrenar.
- **Validación:** cerca de 1/6 de las tomas restantes de cada señal, para EarlyStopping.
- **Entrenamiento:** el resto. Una verificación en el notebook asegura que ninguna toma quede a ambos lados.
""")
    with st.expander("⏱️ Del cuadro a la señal: suavizado temporal"):
        st.markdown("""
La red da una respuesta por cada cuadro de video. Para no disparar por accidente:
1. Se vota entre los **últimos 8 cuadros**: gana la señal que aparezca al menos en el 70 %.
2. La red debe tener una **seguridad mínima** (por defecto 0,6).
3. La señal se debe **sostener** medio segundo (la barra de la tarjeta).
4. Después de disparar, la señal no se repite hasta **bajar los brazos** o cambiar de señal.
""")

with tab_res:
    met = leer_json(REPORTS / "metricas.json")
    if not met:
        st.markdown(ui.vacio("📊 Todavía no hay resultados", "Ejecuta el notebook <code>02_entrenamiento_y_evaluacion.ipynb</code> "
                             "y vuelve a esta pestaña."), unsafe_allow_html=True)
    else:
        mlp = met["mlp"]
        reglas = next((m for m in met["modelos"] if m["modelo"].startswith("Reglas")), None)
        st.markdown(ui.kpis([
            ("🧠", f"{mlp['accuracy']:.1%}", "Accuracy de la red", "Señales bien reconocidas en sesiones nunca vistas", True),
            ("📏", f"{reglas['accuracy']:.1%}" if reglas else "—", "Accuracy de las reglas", "La línea base sin entrenamiento", False),
            ("⚖️", f"{mlp['f1_macro']:.3f}", "F1 macro de la red", "Promedio por señal: castiga si alguna falla", False),
            ("⚡", f"{mlp['latencia_ms']:.1f} ms", "Tiempo de la red por cuadro", "Muy por debajo de lo que tarda YOLO", False),
        ]), unsafe_allow_html=True)
        st.markdown(ui.consejo(f"<b>Cómo leer estos resultados:</b> se midieron sobre {met['n_prueba']:,} muestras de "
                               "prueba (la sesión 3 de cada uno y la persona invitada), que el modelo nunca vio al entrenar. "
                               f"La red tiene {mlp['arquitectura']} y entrenó {mlp['epocas']} épocas.", "🧭"),
                    unsafe_allow_html=True)
        r1, r2 = st.columns([1.35, 1], gap="large")
        with r1:
            st.markdown('<div class="subt">🔲 Matriz de confusión</div>', unsafe_allow_html=True)
            imagen_si_existe("matriz_confusion_mlp.png", "Filas: señal real. Columnas: lo que predijo la red. La diagonal son los aciertos.")
        with r2:
            st.markdown('<div class="subt">🏁 Comparación de modelos</div>', unsafe_allow_html=True)
            dfm = pd.DataFrame(met["modelos"]).set_index("modelo")
            tabla(dfm.apply(lambda col: col.map(lambda v: f"{v:.1%}")))
            f = met.get("fuga")
            if f:
                st.markdown(ui.consejo(f"<b>Fuga de información:</b> partiendo los datos al azar, el Random Forest marcaría "
                                       f"<b>{f['aleatoria']:.1%}</b>; separando por sesión y persona marca <b>{f['por_grupos']:.1%}</b>. "
                                       "Reportamos el segundo, que es el honesto.", "🧪"), unsafe_allow_html=True)
            rep = mlp.get("reporte", {})
            filas = [[f"{EMOJI[CLAVES[i]]} {n}", rep[n]["precision"], rep[n]["recall"], rep[n]["f1-score"]]
                     for i, n in enumerate(NOMBRES) if n in rep]
            if filas:
                st.markdown('<div class="subt">🎯 Desempeño por señal</div>', unsafe_allow_html=True)
                dfr = pd.DataFrame(filas, columns=["Señal", "Precisión", "Recall", "F1"])
                for c in ["Precisión", "Recall", "F1"]:
                    dfr[c] = dfr[c].map(lambda v: f"{v:.1%}")
                tabla(dfr, hide_index=True)
        with st.expander("✅❌ Ejemplos de aciertos y errores", expanded=True):
            imagen_si_existe("aciertos_errores.png", "Arriba: aciertos con alta confianza. Abajo: errores (real → predicha).")
        with st.expander("📈 Curvas de entrenamiento"):
            imagen_si_existe("curvas_mlp.png", "Si las curvas de entrenamiento y validación van juntas, no hay sobreajuste fuerte.")
        with st.expander("📊 Accuracy por modelo"):
            imagen_si_existe("comparacion_modelos.png", "Todos los modelos con la misma partición sin fuga.")

with tab_data:
    csvs = sorted(DATA_RAW.glob("*.csv"))
    if not csvs:
        st.markdown(ui.vacio("🗂️ Aún no hay datos capturados", "Graben con <code>python 01_captura_dataset.py --persona angie --sesion 1</code>."),
                    unsafe_allow_html=True)
    else:
        meta = pd.concat([pd.read_csv(a, usecols=["persona", "sesion", "condicion", "distancia_m", "toma_id", "clase"])
                          for a in csvs], ignore_index=True)
        st.markdown(ui.kpis([
            ("🧩", f"{len(meta):,}", "Muestras", "Cada una: 17 puntos de un cuadro de video", True),
            ("🧑‍🤝‍🧑", meta["persona"].nunique(), "Personas", "Angie, Kevin y una invitada", False),
            ("🎬", meta.groupby(["persona", "sesion"]).ngroups, "Sesiones", "Cada una con otra luz, ropa o fondo", False),
            ("🎞️", meta["toma_id"].nunique(), "Tomas", "Grabaciones de 120 muestras de una sola señal", False),
        ]), unsafe_allow_html=True)
        st.markdown(ui.consejo("<b>Cómo lo construimos:</b> con nuestro script <code>01_captura_dataset.py</code> (OpenCV + "
                               "Ultralytics). Se elige la señal con una tecla, hay 3 segundos de cuenta regresiva y se graban "
                               "120 muestras (1 de cada 2 cuadros). <b>El etiquetado es automático:</b> toda la toma pertenece a "
                               "la señal elegida, por eso no se necesitó Roboflow ni CVAT.", "📸"), unsafe_allow_html=True)
        d1, d2 = st.columns([1.2, 1], gap="large")
        with d1:
            st.markdown('<div class="subt">📋 Muestras por señal, persona y sesión</div>', unsafe_allow_html=True)
            t = pd.crosstab(meta["clase"], [meta["persona"], meta["sesion"]]).reindex(CLAVES).fillna(0).astype(int)
            t.index = [f"{EMOJI[c]} {NOMBRES[CLAVES.index(c)]}" for c in t.index]
            tabla(t)
        with d2:
            st.markdown('<div class="subt">🌤️ Condiciones de captura</div>', unsafe_allow_html=True)
            cond = meta.groupby(["persona", "sesion", "condicion", "distancia_m"]).size().rename("muestras").reset_index()
            cond["uso"] = cond.apply(lambda r: "🧪 Prueba" if r["persona"] == "invitado" or r["sesion"] == 3 else "📚 Entrenamiento", axis=1)
            tabla(cond, hide_index=True)
        with st.expander("🖼️ Ejemplos de cada señal", expanded=True):
            imagen_si_existe("ejemplos_clases.png", "Dos muestras al azar por señal, con el esqueleto que dibujó YOLO Pose.")
        with st.expander("📊 Distribución por señal y persona"):
            imagen_si_existe("dataset_clases.png", "El dataset está balanceado: el mismo número de muestras por señal.")


# ----------------------------------------------------------------------------
# Bucle en vivo
# ----------------------------------------------------------------------------
def pintar_panel():
    if es_reto:
        ph_panel.markdown(ui.tarjeta_reto(ss.reto), unsafe_allow_html=True)
    else:
        ph_panel.markdown(ui.panel_inmersion(ss.panel), unsafe_allow_html=True)


pintar_panel()
ph_hist.markdown(ui.lista_historial(ss.historial), unsafe_allow_html=True)
ph_probs.markdown(ui.barras_probabilidad(None), unsafe_allow_html=True)

def servidores_ice():
    """STUN público por defecto. Si la conexión se queda cargando, se pueden poner servidores TURN
    en los Secrets de Streamlit Cloud como:  ice_servers = [{urls = "...", username = "...", credential = "..."}]"""
    try:
        extra = st.secrets.get("ice_servers")
        if extra:
            return {"iceServers": [dict(s) for s in extra]}
    except Exception:  # noqa: BLE001  (no hay secrets.toml)
        pass
    return {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}


class ProcesadorBuddy(VideoProcessorBase):
    """Recibe cada cuadro de la cámara del navegador, corre YOLO + clasificador y devuelve el marco compuesto.
    Corre en otro hilo: los comandos disparados se dejan en una cola que el hilo principal lee."""

    def __init__(self, yolo, clf, disparador, mar):
        self.yolo, self.clf, self.disparador, self.mar = yolo, clf, disparador, mar
        self.espejo, self.ver_esqueleto = True, True
        self.cada = 2            # YOLO corre en 1 de cada `cada` cuadros (ahorra CPU); los demás reusan el resultado
        self.imgsz = 320         # tamaño de entrada de YOLO: 320 es ~4 veces más liviano que 640
        self._i, self._persona, self._probs = 0, None, None
        self.lock = threading.Lock()
        self.eventos: list[tuple[int, str | None]] = []
        self.estado = {"clase": None, "progreso": 0.0, "probs": None, "t_disparo": 0.0, "fps": 0.0}
        self._n, self._t_fps = 0, time.time()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        if self.espejo:
            img = cv2.flip(img, 1)
        self._i += 1
        disparo = None
        if self._i % self.cada == 0 or self._i == 1:
            persona = detectar_persona_principal(self.yolo, img, imgsz=self.imgsz)
            probs = self.clf.probabilidades(persona.kxy, persona.kconf) if persona is not None else None
            clase, _conf, progreso, disparo = self.disparador.actualizar(probs)
            self._persona, self._probs = persona, probs
            self._ultimo = (clase, progreso)
        else:
            persona, probs = self._persona, self._probs
            clase, progreso = self._ultimo
        if persona is not None and self.ver_esqueleto:
            dibujar_esqueleto(img, persona)
        compuesto = cv2.resize(self.mar.componer(img), (800, 550), interpolation=cv2.INTER_AREA)

        self._n += 1
        ahora = time.time()
        with self.lock:
            if disparo is not None:
                lado = lado_senalado(persona.kxy, persona.kconf) if persona is not None else None
                self.eventos.append((disparo, lado))
                self.estado["t_disparo"] = ahora
            self.estado.update(clase=None if probs is None else clase, progreso=progreso, probs=probs)
            if ahora - self._t_fps >= 1.0:
                self.estado["fps"] = self._n / (ahora - self._t_fps)
                self._n, self._t_fps = 0, ahora
        return av.VideoFrame.from_ndarray(compuesto, format="bgr24")


def registrar_disparo(disparo: int, lado: str | None):
    """Ejecuta una señal confirmada (práctica o reto) y la anota en la bitácora."""
    if es_reto:
        calificar_reto(ss.reto, disparo)
        msg = ss.reto["msg"]
    else:
        msg = aplicar_senal(CLAVES[disparo], ss.panel, lado)
    ss.historial.insert(0, (time.strftime("%H:%M:%S"), disparo, msg))
    del ss.historial[20:]


def bucle_opencv(yolo, clf, mar):
    """Cámara conectada al computador donde corre la app (la versión original, la más fluida)."""
    disparador = DisparadorComandos(prob_min=prob_min, sostener=sostener, enfriamiento=enfriamiento)
    cap = cv2.VideoCapture(int(indice_cam))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        msg = ("📷 Esta página corre en un servidor sin cámara. En «📷 Cámara y video» de la barra lateral elige "
               "«📸 Foto del navegador»." if EN_NUBE else
               f"📷 No se pudo abrir la cámara {indice_cam}. Cierra Teams, Zoom o Meet, o prueba otro número de cámara "
               "en la barra lateral (📷 Cámara y video).")
        ph_cam.error(msg)
        return
    try:
        n, t_fps, t_disparo = 0, time.time(), 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                ph_cam.error("📷 La cámara dejó de enviar imágenes.")
                break
            if espejo:
                frame = cv2.flip(frame, 1)

            persona = detectar_persona_principal(yolo, frame)
            probs = clf.probabilidades(persona.kxy, persona.kconf) if persona is not None else None
            clase, conf, progreso, disparo = disparador.actualizar(probs)

            if disparo is not None:
                lado = lado_senalado(persona.kxy, persona.kconf) if persona is not None else None
                registrar_disparo(disparo, lado)
                t_disparo = time.time()
                pintar_panel()
                ph_hist.markdown(ui.lista_historial(ss.historial), unsafe_allow_html=True)

            if persona is not None and ver_esqueleto:
                dibujar_esqueleto(frame, persona)
            compuesto = cv2.resize(mar.componer(frame), (1120, 770), interpolation=cv2.INTER_AREA)
            mostrar_imagen(ph_cam, compuesto, channels="BGR", output_format="JPEG")

            clase_tarjeta = None if probs is None else clase
            ph_cmd.markdown(ui.tarjeta_comando(clase_tarjeta, progreso, time.time() - t_disparo < 0.7),
                            unsafe_allow_html=True)
            n += 1
            if n % 3 == 0:
                ph_probs.markdown(ui.barras_probabilidad(probs), unsafe_allow_html=True)
            if time.time() - t_fps >= 1.0:
                fps = n / (time.time() - t_fps)
                n, t_fps = 0, time.time()
                ph_datos.markdown(ui.datos_vivo(fps, clf.nombre, "Reto" if es_reto else "Práctica libre"),
                                  unsafe_allow_html=True)
    finally:
        cap.release()


def modo_foto(yolo, clf, mar):
    """Foto tomada con la cámara del navegador: liviana, sirve en la página publicada."""
    with ph_cam.container():
        st.markdown(ui.consejo("Párate a 2 m, haz la señal y toma la foto. La red reconoce la señal de esa imagen "
                               "y la ejecuta en el panel. Para otra señal, toma una foto nueva.", "📸"),
                    unsafe_allow_html=True)
        foto = st.camera_input("Toma la foto con la señal", label_visibility="collapsed", key="foto_senal")
        ph_resultado = st.empty()
    if foto is None:
        ph_cmd.markdown(ui.tarjeta_comando(0, 0, False), unsafe_allow_html=True)
        return
    datos = foto.getvalue()
    frame = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        ph_resultado.error("No se pudo leer la foto. Toma otra.")
        return
    if espejo:
        frame = cv2.flip(frame, 1)
    persona = detectar_persona_principal(yolo, frame)
    probs = clf.probabilidades(persona.kxy, persona.kconf) if persona is not None else None
    clase = int(np.argmax(probs)) if probs is not None and float(np.max(probs)) >= prob_min else 0

    firma = hash(datos)
    nueva = ss.get("ultima_foto") != firma
    if nueva:  # cada foto se ejecuta una sola vez, aunque la página se recargue
        ss.ultima_foto = firma
        if clase != 0:
            lado = lado_senalado(persona.kxy, persona.kconf) if persona is not None else None
            registrar_disparo(clase, lado)
            pintar_panel()
            ph_hist.markdown(ui.lista_historial(ss.historial), unsafe_allow_html=True)

    if persona is not None and ver_esqueleto:
        dibujar_esqueleto(frame, persona)
    mostrar_imagen(ph_resultado, cv2.resize(mar.componer(frame), (800, 550), interpolation=cv2.INTER_AREA),
                   channels="BGR")
    if persona is None:
        st.toast("No se ve a ninguna persona en la foto. Aléjate a unos 2 m y que se vean tus brazos.", icon="🤿")
    ph_cmd.markdown(ui.tarjeta_comando(None if probs is None else clase, 1.0, nueva and clase != 0),
                    unsafe_allow_html=True)
    ph_probs.markdown(ui.barras_probabilidad(probs), unsafe_allow_html=True)


def modo_webrtc(yolo, clf, mar):
    """Video en vivo desde el navegador (experimental en el servidor gratis de Streamlit)."""
    if not HAY_WEBRTC:
        ph_cam.warning("La librería streamlit-webrtc no está instalada o no carga con esta versión de Streamlit. "
                       "Elige otra fuente de cámara en la barra lateral.")
        return

    def fabrica():
        disp = DisparadorComandos(prob_min=prob_min, sostener=sostener, enfriamiento=enfriamiento)
        return ProcesadorBuddy(yolo, clf, disp, mar)

    ice = servidores_ice()
    hay_turn = any(str(srv.get("urls", "")).startswith("turn") for srv in ice["iceServers"])
    opciones_webrtc = dict(
        key="buddypose-camara",
        mode=WebRtcMode.SENDRECV,
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 360},
                                            "frameRate": {"ideal": 15, "max": 15}}, "audio": False},
        video_processor_factory=fabrica,
        async_processing=True,
        translations={"start": "▶️ Iniciar video", "stop": "⏹️ Detener", "select_device": "Elegir cámara"},
    )
    with ph_cam.container():
        try:  # versiones nuevas: el TURN se usa tanto en el navegador como en el servidor
            ctx = webrtc_streamer(frontend_rtc_configuration=ice, server_rtc_configuration=ice, **opciones_webrtc)
        except TypeError:  # versiones viejas de streamlit-webrtc
            ctx = webrtc_streamer(rtc_configuration=ice, **opciones_webrtc)
        st.caption("🌐 Conexión de video: " + ("servidor TURN configurado" if hay_turn else
                   "solo STUN (si el video no carga, configura TURN en los Secrets)"))
    ph_cmd.markdown(ui.tarjeta_comando(0, 0, False), unsafe_allow_html=True)

    vp = ctx.video_processor
    if vp is not None:
        # Los ajustes de la barra lateral se aplican en caliente al procesador que ya está corriendo.
        vp.clf, vp.espejo, vp.ver_esqueleto = clf, espejo, ver_esqueleto
        vp.disparador.prob_min, vp.disparador.sostener, vp.disparador.enfriamiento = prob_min, sostener, enfriamiento

    n = 0
    while ctx.state.playing and vp is not None:
        with vp.lock:
            eventos, vp.eventos = vp.eventos, []
            est = dict(vp.estado)
        for disparo, lado in eventos:
            registrar_disparo(disparo, lado)
        if eventos:
            pintar_panel()
            ph_hist.markdown(ui.lista_historial(ss.historial), unsafe_allow_html=True)
        ph_cmd.markdown(ui.tarjeta_comando(est["clase"], est["progreso"], time.time() - est["t_disparo"] < 0.7),
                        unsafe_allow_html=True)
        if n % 3 == 0:
            ph_probs.markdown(ui.barras_probabilidad(est["probs"]), unsafe_allow_html=True)
        if n % 10 == 0:
            ph_datos.markdown(ui.datos_vivo(est["fps"], vp.clf.nombre, "Reto" if es_reto else "Práctica libre"),
                              unsafe_allow_html=True)
        n += 1
        time.sleep(0.1)


if not encendida:
    mostrar_imagen(ph_cam, marco_apagado(), channels="BGR")
    ph_cmd.markdown(ui.tarjeta_comando(0, 0, False), unsafe_allow_html=True)
else:
    try:
        yolo = modelo_pose(nombre_pose)
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo cargar {nombre_pose}: {e}")
        st.stop()
    clf = ClasificadorReglas()
    if motor == opciones_motor[0]:
        try:
            clf = clasificador_mlp()
        except Exception as e:  # noqa: BLE001  (p. ej. TensorFlow no instalado)
            st.warning(f"No se pudo cargar la red neuronal ({e}). Se usan las reglas.")
    mar = marco()

    if fuente == fuentes[0]:
        bucle_opencv(yolo, clf, mar)
    elif fuente == fuentes[1]:
        modo_webrtc(yolo, clf, mar)
    else:
        modo_foto(yolo, clf, mar)
