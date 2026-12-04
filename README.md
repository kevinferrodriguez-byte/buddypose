# BuddyPose: el compañero de buceo que entiende tus señales

**¿Por qué BuddyPose?** En buceo nunca se baja solo: rige el *sistema de compañeros* (*buddy system*), y tu *buddy* es quien vigila tus señales y responde. *Pose* viene de la estimación de pose de YOLO Pose. BuddyPose es un compañero artificial que lee la pose de tus brazos y entiende tus señales, en la línea del proyecto europeo CADDY (*Cognitive Autonomous Diving Buddy*), que construyó robots submarinos capaces de reconocer señales de buzos.

Reconocimiento de señales de buceo con YOLO Pose y una red neuronal.

Proyecto final de **Aprendizaje Automático**, Maestría en Inteligencia Artificial y Ciencia de Datos (UAO).
Angie Tatiana Rodríguez Duque · Kevin Fernando Rodríguez Duque

**Línea C: estimación de pose y reconocimiento de comandos.** YOLO26n-pose (preentrenado) extrae 17 keypoints de la persona;
una **MLP en Keras**, entrenada con un **dataset propio de keypoints**, reconoce 6 señales de buceo hechas con los brazos más
una clase «sin señal». Una app de **Streamlit** usa la cámara en tiempo real como entrenador de señales.

| Grupo | Señal | Cómo se hace | Comando en la app |
|---|---|---|---|
| — | Sin señal | Brazos relajados o gestos naturales | Nada |
| Estado | OK | Brazos en aro sobre la cabeza, manos juntas arriba | Confirma que todo está bien |
| Emergencia | Auxilio | Un brazo estirado arriba, agitándolo | Activa la alerta de emergencia |
| Aire | Sin aire | Mano plana cortando a la altura del cuello | Activa el protocolo de sin aire |
| Aire | Poco aire | Puño cerrado contra el centro del pecho | Inicia el fin de la inmersión |
| Sensaciones | Frío | Brazos cruzados frotando la parte alta de los brazos | Registra frío en la bitácora |
| Dirección | Por allá | Un brazo estirado en horizontal señalando | Cambia el rumbo hacia ese lado |

Las señales que dependen de los dedos (OK con la mano, subir, bajar) no se usan: YOLO Pose no tiene keypoints de dedos.

## Estructura

```
buddypose/
├── 01_captura_dataset.py              PASO 1: captura de keypoints con la cámara (OpenCV + YOLO Pose)
├── 02_entrenamiento_y_evaluacion.ipynb PASO 2: EDA, partición sin fuga, reglas, árbol, RF, XGBoost, MLP, métricas
├── app.py                             PASO 3: app de Streamlit en tiempo real (práctica libre y modo reto)
├── src/
│   ├── config.py                      señales, comandos, rutas y parámetros (cambiar aquí)
│   ├── features.py                    43 variables geométricas + reglas heurísticas (compartido por todo)
│   ├── pose.py                        YOLO Pose: persona principal y dibujo del esqueleto
│   ├── clasificador.py                MLP / reglas + lógica temporal de disparo
│   └── ui.py                          estilos, pictogramas y componentes visuales
├── tools/generar_datos_sinteticos.py  datos falsos SOLO para probar que todo corre
├── data/raw/                          CSV del dataset propio (uno por corrida de captura)
├── data/thumbs/                       miniaturas de cada muestra
├── models/                            mlp_pose.keras, escalador.json, etiquetas.json
└── reports/                           métricas y figuras (las lee la app)
```

## Instalación (una sola vez)

```bash
# Python 3.11 o 3.12
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

La primera vez que se usa `yolo26n-pose.pt`, Ultralytics lo descarga a la carpeta del proyecto.
