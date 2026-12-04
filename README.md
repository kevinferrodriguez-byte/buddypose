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

La primera vez que se usa `yolo26n-pose.pt`, Ultralytics lo descarga a la carpeta del proyecto. Háganlo con internet **antes** de la sustentación.

## Paso 0 (opcional): prueba de humo sin cámara

```bash
python tools/generar_datos_sinteticos.py
```
En el notebook cambien `CARPETA_DATOS = DATA_RAW` por `CARPETA_DATOS = Path('data/sintetico')`, ejecútenlo completo y abran la app.
Después **vuelvan a `DATA_RAW` y borren `models/` y `reports/`**: los datos sintéticos no son el dataset del proyecto.

## Paso 1: capturar el dataset propio

```bash
python 01_captura_dataset.py --persona angie --sesion 1 --condicion "dia_sala_camiseta_blanca" --distancia 2.0
```

En la ventana: `0`–`6` elige la señal, `ESPACIO` inicia una toma (cuenta regresiva de 3 s y graba 120 muestras), `d` deshace la última toma, `q` guarda y sale.

| Quién | Sesión | Condición sugerida | Uso |
|---|---|---|---|
| Angie | 1 | día, sala, 2 m | entrenamiento |
| Angie | 2 | noche, luz artificial, 1,5 m, otra ropa | entrenamiento / validación |
| Angie | 3 | otro cuarto o fondo, 2,5 m | **prueba** |
| Kevin | 1, 2, 3 | igual que Angie | igual que Angie |
| Invitado (familiar) | 1 | cualquiera | **prueba**: persona nunca vista |

Por sesión: 2 tomas × 7 clases × 120 muestras = 1.680 muestras (unos 6 minutos). Total aproximado: 10.900 muestras.

Consejos: en las señales con movimiento (Auxilio, Sin aire, Frío) **háganlo moviéndose** durante la toma. En «Por allá» hagan
una toma con cada brazo. En **Sin señal** hagan gestos naturales: hablar con las manos, tocarse la cara o la barbilla,
acomodarse el pelo, rascarse, brazos a medio subir. Esa variedad evita falsas alarmas en la demo.

## Paso 2: entrenar y evaluar

Abran `02_entrenamiento_y_evaluacion.ipynb` desde la raíz del proyecto y ejecuten todas las celdas. Genera:
- `models/mlp_pose.keras`, `models/escalador.json`, `models/etiquetas.json`
- `reports/metricas.json` y figuras: matriz de confusión, curvas, aciertos y errores, comparación de modelos.

## Paso 3: la app

```bash
streamlit run app.py
```
- **Práctica libre:** cada señal ejecuta su comando en el panel de inmersión (estado, aire, rumbo, alertas).
- **Reto:** la app pide señales al azar y cuenta aciertos, intentos y racha. Ideal para que el profesor pruebe.
- Las pestañas **Resultados del modelo** y **Dataset** muestran las métricas para la sustentación.

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| No abre la cámara | Cierren Zoom/Teams/Meet; prueben índice 1 en la barra lateral. En macOS den permiso de cámara a la Terminal o a VS Code. |
| Va lento (< 8 cuadros/s) | Cierren otras apps; usen `yolo26n-pose.pt` (la versión *n*); conecten el portátil a la corriente. |
| Dispara señales sin querer | Suban *Confianza mínima* o *Segundos sosteniendo la señal*; capturen más ejemplos de *Sin señal*. |
| Confunde Sin aire y Poco aire | Mano bien arriba (cuello) o bien abajo (pecho); capturen una toma extra de cada una. |
| `yolo26n-pose.pt` no existe | Actualicen: `pip install -U ultralytics`, o escriban `yolo11n-pose.pt` en la barra lateral. |

## Acceso al dataset

El dataset completo (`data/raw/*.csv` + `data/thumbs/`) se entrega en: **[pegar aquí el enlace de Google Drive o GitHub]**.
Cada CSV documenta persona, sesión, condición de captura, distancia, toma, señal y los 17 keypoints (x, y, confianza).
