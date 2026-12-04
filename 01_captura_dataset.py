"""
PASO 1 · Captura del dataset propio de keypoints (señales de buceo).

Abre la cámara, corre YOLO Pose en vivo y guarda los 17 keypoints de la persona
principal (más una miniatura con el esqueleto) cada vez que graban una "toma".

Uso (desde la carpeta del proyecto):
    python 01_captura_dataset.py --persona angie --sesion 1 --condicion "dia_sala" --distancia 2.0

Teclas dentro de la ventana:
    0-6      elegir la clase a grabar (0 sin señal, 1 ok, 2 auxilio, 3 sin aire, 4 poco aire, 5 frío, 6 por allá)
    ESPACIO  iniciar una toma: cuenta regresiva de 3 s y graba --muestras muestras
    x        cancelar la toma en curso
    d        borrar la última toma guardada (deshacer)
    q / ESC  guardar y salir

Cada ejecución crea un CSV en data/raw/ y miniaturas en data/thumbs/.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import time
from datetime import datetime

import cv2

from src.config import CLASES, DATA_RAW, DATA_THUMBS, MODELO_POSE, N_KP
from src.features import columnas_keypoints, predecir_reglas
from src.pose import (AMARILLO, AZUL, BLANCO, ROJO, cargar_modelo, detectar_persona_principal,
                      dibujar_esqueleto, texto)

COLUMNAS = ["timestamp", "persona", "sesion", "condicion", "distancia_m", "toma_id",
            "clase_id", "clase", "img_w", "img_h", "persona_conf"] + columnas_keypoints() + ["img_path"]

# Texto sin tildes para OpenCV
POSES_ASCII = {
    0: "Sin senal: brazos relajados / gestos naturales",
    1: "OK: brazos en aro sobre la cabeza",
    2: "Auxilio: un brazo arriba, agitandolo",
    3: "Sin aire: mano plana cortando a la altura del cuello",
    4: "Poco aire: puno cerrado contra el pecho",
    5: "Frio: brazos cruzados frotando los brazos",
    6: "Por alla: un brazo horizontal senalando (alternar lados)",
}


def argumentos():
    p = argparse.ArgumentParser(description="Captura de keypoints para el dataset propio")
    p.add_argument("--persona", required=True, help="identificador de quien posa, ej. angie, kevin")
    p.add_argument("--sesion", required=True, type=int, help="número de sesión (1, 2, 3...)")
    p.add_argument("--condicion", default="sin_especificar", help="luz/fondo/ropa, ej. noche_cuarto_saco_rojo")
    p.add_argument("--distancia", default=2.0, type=float, help="distancia aproximada a la cámara en metros")
    p.add_argument("--camara", default=0, type=int, help="índice de la cámara (0 = integrada)")
    p.add_argument("--muestras", default=120, type=int, help="muestras por toma")
    p.add_argument("--cada", default=2, type=int, help="guardar 1 de cada N cuadros (reduce duplicados)")
    p.add_argument("--modelo", default=MODELO_POSE)
    p.add_argument("--sin-espejo", action="store_true", help="no voltear la imagen (NO recomendado)")
    return p.parse_args()


def guardar_csv(ruta, filas):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)


def main():
    a = argumentos()
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_corrida = f"{a.persona}_s{a.sesion}_{marca}"
    ruta_csv = DATA_RAW / f"{nombre_corrida}.csv"
    carpeta_thumbs = DATA_THUMBS / nombre_corrida
    carpeta_thumbs.mkdir(parents=True, exist_ok=True)

    print(f"Cargando {a.modelo}...")
    modelo = cargar_modelo(a.modelo)
    cap = cv2.VideoCapture(a.camara)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {a.camara}. Prueba con --camara 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    filas: list[dict] = []
    tomas: list[tuple[str, int]] = []          # (toma_id, n_filas) para deshacer
    conteo = {c["id"]: 0 for c in CLASES}
    clase = 0
    estado = "listo"                           # listo | cuenta | grabando
    t_inicio = 0.0
    n_toma = 0
    toma_actual = None
    filas_toma: list[dict] = []
    cuadro = 0
    n_fps, fps_t, fps = 0, time.time(), 0.0

    ventana = "Captura dataset - BuddyPose"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No llegan imágenes de la cámara.")
            break
        if not a.sin_espejo:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        cuadro += 1
        n_fps += 1

        persona = detectar_persona_principal(modelo, frame)
        vista = frame.copy()
        if persona is not None:
            dibujar_esqueleto(vista, persona)

        # --- máquina de estados de la toma ---
        if estado == "cuenta":
            restante = 3 - (time.time() - t_inicio)
            if restante <= 0:
                estado = "grabando"
            else:
                texto(vista, f"Pose: {POSES_ASCII[clase]}", (30, h // 2 - 60), 0.9)
                texto(vista, f"{int(restante) + 1}", (w // 2 - 30, h // 2 + 40), 3.0, AMARILLO, AZUL, 6)

        if estado == "grabando" and persona is not None and cuadro % a.cada == 0:
            n = len(filas_toma)
            thumb_rel = f"{nombre_corrida}/{toma_actual}_{n:04d}.jpg"
            mini = cv2.resize(vista, (320, int(320 * h / w)))
            cv2.imwrite(str(DATA_THUMBS / thumb_rel), mini, [cv2.IMWRITE_JPEG_QUALITY, 80])
            fila = {
                "timestamp": time.time(), "persona": a.persona, "sesion": a.sesion,
                "condicion": a.condicion, "distancia_m": a.distancia, "toma_id": toma_actual,
                "clase_id": clase, "clase": CLASES[clase]["clave"], "img_w": w, "img_h": h,
                "persona_conf": round(persona.conf, 4), "img_path": thumb_rel,
            }
            for i in range(N_KP):
                fila[f"kp{i}_x"] = round(float(persona.kxy[i, 0]), 2)
                fila[f"kp{i}_y"] = round(float(persona.kxy[i, 1]), 2)
                fila[f"kp{i}_c"] = round(float(persona.kconf[i]), 4)
            filas_toma.append(fila)
            if len(filas_toma) >= a.muestras:
                filas.extend(filas_toma)
                tomas.append((toma_actual, len(filas_toma)))
                conteo[clase] += len(filas_toma)
                guardar_csv(ruta_csv, filas)          # autoguardado después de cada toma
                print(f"Toma {toma_actual} guardada: {len(filas_toma)} muestras de '{CLASES[clase]['clave']}'")
                filas_toma, estado = [], "listo"

        # --- HUD ---
        if time.time() - fps_t >= 1.0:
            fps, fps_t = n_fps / (time.time() - fps_t + 1e-9), time.time()
            n_fps = 0
        texto(vista, f"Clase [{clase}] {CLASES[clase]['clave'].upper()}", (20, 40), 0.9, BLANCO, ROJO)
        texto(vista, POSES_ASCII[clase], (20, 80), 0.6)
        y = 120
        for c in CLASES:
            marca_c = ">" if c["id"] == clase else " "
            texto(vista, f"{marca_c}{c['id']} {c['clave']:<10} {conteo[c['id']]:>4}", (20, y), 0.55)
            y += 30
        if estado == "grabando":
            texto(vista, f"GRABANDO {len(filas_toma)}/{a.muestras}", (w - 330, 40), 0.9, BLANCO, ROJO)
        elif estado == "listo":
            texto(vista, "ESPACIO = grabar | 0-6 clase | d deshacer | q salir", (20, h - 20), 0.6)
        if persona is None:
            texto(vista, "No se detecta persona", (w - 330, 80), 0.7, BLANCO, ROJO)
        else:
            # pista: lo que dirían las reglas (sirve para revisar que la pose es la correcta)
            r = predecir_reglas(persona.kxy, persona.kconf)
            if r is not None:
                texto(vista, f"reglas: {CLASES[r]['clave']}", (w - 260, h - 20), 0.6)
        texto(vista, f"{fps:.0f} FPS", (w - 120, 80 if persona is not None else 120), 0.6)

        cv2.imshow(ventana, vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if estado == "listo" and ord("0") <= tecla <= ord(str(len(CLASES) - 1)):
            clase = tecla - ord("0")
        elif tecla == ord(" ") and estado == "listo":
            n_toma += 1
            toma_actual = f"{a.persona}_s{a.sesion}_{marca}_t{n_toma:03d}"
            estado, t_inicio, filas_toma = "cuenta", time.time(), []
        elif tecla == ord("x") and estado != "listo":
            for f in filas_toma:
                (DATA_THUMBS / f["img_path"]).unlink(missing_ok=True)
            filas_toma, estado = [], "listo"
            print("Toma cancelada")
        elif tecla == ord("d") and estado == "listo" and tomas:
            toma_id, n = tomas.pop()
            borradas = filas[-n:]
            del filas[-n:]
            conteo[borradas[0]["clase_id"]] -= n
            for f in borradas:
                (DATA_THUMBS / f["img_path"]).unlink(missing_ok=True)
            guardar_csv(ruta_csv, filas)
            print(f"Toma {toma_id} eliminada")

    cap.release()
    cv2.destroyAllWindows()
    if filas:
        guardar_csv(ruta_csv, filas)
        print(f"\nListo: {len(filas)} muestras en {ruta_csv}")
        for c in CLASES:
            print(f"  {c['id']} {c['clave']:<10} {conteo[c['id']]}")
    else:
        ruta_csv.unlink(missing_ok=True)
        shutil.rmtree(carpeta_thumbs, ignore_errors=True)
        print("No se guardaron muestras.")


if __name__ == "__main__":
    main()
