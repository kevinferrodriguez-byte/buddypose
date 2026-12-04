"""
Piezas visuales de la app BuddyPose: CSS, pictogramas SVG de cada señal de buceo
y componentes HTML. Identidad: azules del mar + rojo institucional UAO,
tipografía redondeada y amigable (Fredoka para títulos, Nunito para el texto).

Nota: no se usan títulos de markdown (#, <h1>) dentro de st.markdown porque
Streamlit les agrega elementos internos que rompen el diseño.
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from .config import CLASES, COLORES, NOMBRES

ABISMO, OCEANO, AQUA = COLORES["abismo"], COLORES["oceano"], COLORES["aqua"]
ESPUMA, ROJO, ARENA, ACERO = COLORES["espuma"], COLORES["rojo"], COLORES["arena"], COLORES["acero"]
VERDE = "#3FA796"
EMOJI = [c["emoji"] for c in CLASES]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@400;500;600;700&family=Nunito:wght@400;600;700;800&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
.stTabs [data-baseweb="tab"] p, .stButton button p, .stExpander summary p {{
  font-family: 'Nunito', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1560px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.fredoka {{ font-family: 'Fredoka', 'Nunito', system-ui, sans-serif; }}

/* ---------- Cabecera ---------- */
.cabecera {{ position: relative; overflow: hidden; border-radius: 20px; padding: 18px 26px;
  background: linear-gradient(120deg, {ABISMO} 0%, {OCEANO} 60%, #137A9C 100%); color: #fff;
  display: grid; grid-template-columns: auto 1fr auto; gap: 26px; align-items: center; margin-bottom: 14px; }}
.cabecera .logo img {{ height: 54px; display: block; }}
.cabecera .titulo {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 700; font-size: 2.5rem; line-height: 1; }}
.cabecera .titulo .punto {{ color: {ROJO}; }}
.cabecera .lema {{ font-family: 'Fredoka', system-ui, sans-serif; font-size: 1.15rem; color: #BFF1F4; margin-top: 4px; }}
.cabecera .desc {{ color: #DDEFF3; font-size: .98rem; margin-top: 6px; max-width: 70ch; line-height: 1.45; }}
.cabecera .creditos {{ text-align: right; font-size: .9rem; color: #CFE8EE; line-height: 1.5;
  border-left: 1px solid rgba(255,255,255,.2); padding-left: 22px; }}
.cabecera .creditos b {{ color: #fff; font-size: 1rem; }}
.cabecera .burbuja {{ position: absolute; border-radius: 50%; border: 2px solid rgba(255,255,255,.25); }}
@media (max-width: 1000px) {{ .cabecera {{ grid-template-columns: 1fr; }} .cabecera .creditos {{ text-align: left; border: 0; padding: 0; }} }}

/* ---------- Pasos de uso ---------- */
.pasos {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 2px 0 10px; }}
.pasos span {{ background: #fff; border: 1px solid #CFE3E9; border-radius: 999px; padding: 6px 14px; font-size: .95rem; color: {ABISMO}; }}

/* ---------- Tarjeta de la señal reconocida ---------- */
.cmd {{ display: flex; align-items: center; gap: 18px; background: {ABISMO}; color: #fff; border-radius: 18px;
  padding: 14px 22px; margin-top: 10px; min-height: 120px; border: 3px solid transparent; }}
.cmd.activo {{ border-color: {AQUA}; }}
.cmd.alerta {{ border-color: {ROJO}; background: #4A0B12; }}
.cmd .emo {{ font-size: 3.2rem; line-height: 1; }}
.cmd .pictograma svg {{ width: 92px; height: 92px; }}
.cmd .texto {{ flex: 1; min-width: 0; }}
.cmd .etiqueta {{ font-size: .9rem; color: #A9CBD6; }}
.cmd .palabra {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 700; font-size: clamp(2rem, 3.2vw, 3rem); line-height: 1.05; }}
.cmd.neutral .palabra, .cmd.ausente .palabra {{ color: #86A9B8; font-weight: 600; }}
.cmd .accion {{ font-size: 1rem; color: #DDEFF3; }}
.cmd .grupo {{ display: inline-block; margin-top: 6px; font-size: .8rem; padding: 2px 10px; border-radius: 999px;
  background: rgba(31,181,193,.2); color: #BFF1F4; }}
.cmd .sostener {{ height: 7px; background: rgba(255,255,255,.14); border-radius: 4px; margin-top: 10px; }}
.cmd .sostener span {{ display: block; height: 100%; background: {AQUA}; border-radius: 4px; }}
.cmd.disparo {{ animation: disparo .7s ease-out; }}
@keyframes disparo {{ 0% {{ box-shadow: 0 0 0 0 rgba(31,181,193,.9); }} 100% {{ box-shadow: 0 0 0 20px rgba(31,181,193,0); }} }}
@media (prefers-reduced-motion: reduce) {{ .cmd.disparo {{ animation: none; }} }}

.datos {{ display: flex; gap: 18px; color: #3D5A6C; font-size: .92rem; margin: 8px 0 0; flex-wrap: wrap; }}
.datos b {{ color: {ABISMO}; font-variant-numeric: tabular-nums; }}

/* ---------- Panel de inmersión ---------- */
.panel {{ background: #fff; border-radius: 18px; padding: 16px 18px; border: 1px solid #CFE3E9; }}
.panel .cab {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px; }}
.panel .cab .t {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 600; font-size: 1.35rem; color: {ABISMO}; }}
.chip {{ padding: 4px 12px; border-radius: 999px; font-weight: 800; font-size: .92rem; background: {ESPUMA}; color: {ABISMO}; }}
.chip.ok {{ background: #DDF3EA; color: #1E6B50; }}
.chip.mal {{ background: {ROJO}; color: #fff; }}
.chip.aviso {{ background: #FFF1D0; color: #7A5300; }}
.medidores {{ display: grid; grid-template-columns: 1.2fr 1fr 1fr; gap: 10px; }}
.med {{ background: {ESPUMA}; border-radius: 14px; padding: 10px 12px; }}
.med .lbl {{ font-size: .85rem; color: #4E6B7C; }}
.med .val {{ font-family: 'Fredoka', system-ui, sans-serif; font-size: 1.4rem; font-weight: 600; color: {ABISMO}; }}
.med .tanque {{ height: 10px; background: #D3E4EA; border-radius: 5px; overflow: hidden; margin-top: 6px; }}
.med .tanque span {{ display: block; height: 100%; border-radius: 5px; }}
.med.rumbo {{ display: flex; gap: 10px; align-items: center; }}
.brujula {{ width: 50px; height: 50px; flex: none; }}
.alerta-caja {{ margin-top: 12px; border-radius: 14px; padding: 12px 14px; background: {ROJO}; color: #fff; }}
.alerta-caja b {{ display: block; font-size: 1.1rem; margin-bottom: 2px; }}
.aviso-caja {{ margin-top: 12px; border-radius: 14px; padding: 12px 14px; background: #FFF4DA; color: #4E3500; }}
.aviso-caja.info {{ background: {ESPUMA}; color: {ABISMO}; }}
.aviso-caja b {{ display: block; margin-bottom: 2px; }}
.aviso-caja ol {{ margin: 4px 0 0 18px; padding: 0; }}
.nota-seguridad {{ font-size: .8rem; color: #5F7B8A; margin-top: 10px; }}

/* ---------- Reto ---------- */
.reto {{ background: linear-gradient(160deg, {OCEANO}, {ABISMO}); color: #fff; border-radius: 18px; padding: 16px 18px; }}
.reto small {{ color: #A9CBD6; font-size: .9rem; }}
.reto .meta {{ display: flex; align-items: center; gap: 16px; margin: 6px 0 12px; }}
.reto .meta svg {{ width: 110px; height: 110px; background: rgba(255,255,255,.07); border-radius: 16px; }}
.reto .meta .nom {{ font-family: 'Fredoka', system-ui, sans-serif; font-size: 2.3rem; font-weight: 700; line-height: 1.05; }}
.reto .marcador {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}
.reto .marcador div {{ background: rgba(255,255,255,.08); border-radius: 12px; padding: 8px 10px; font-size: .88rem; color: #DDEFF3; }}
.reto .marcador b {{ font-family: 'Fredoka', system-ui, sans-serif; font-size: 1.6rem; color: #fff; display: block; }}
.reto .msg {{ margin-top: 10px; padding: 8px 12px; border-radius: 10px; background: rgba(255,255,255,.1); }}
.reto .msg.bien {{ background: rgba(63,167,150,.55); }}
.reto .msg.mal {{ background: rgba(227,6,19,.6); }}

/* ---------- Probabilidades y bitácora ---------- */
.subt {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 600; color: {ABISMO}; font-size: 1.05rem; margin: 14px 0 4px; }}
.probs .fila {{ display: grid; grid-template-columns: 118px 1fr 40px; gap: 8px; align-items: center; font-size: .9rem; color: {ABISMO}; margin: 4px 0; }}
.probs .barra {{ height: 10px; background: #D6E7EC; border-radius: 5px; overflow: hidden; }}
.probs .barra span {{ display: block; height: 100%; background: {ACERO}; }}
.probs .fila.top .barra span {{ background: {AQUA}; }}
.probs .fila.top {{ font-weight: 800; }}
.probs .pct {{ text-align: right; font-variant-numeric: tabular-nums; }}
.historial {{ list-style: none; padding: 0; margin: 0; }}
.historial li {{ display: grid; grid-template-columns: 64px 26px 1fr; gap: 6px; padding: 5px 0; border-bottom: 1px solid #D6E7EC; font-size: .9rem; color: #2B4555; }}
.historial .hora {{ color: {ACERO}; font-variant-numeric: tabular-nums; }}

/* ---------- Consejos ---------- */
.consejo {{ background: #fff; border: 1px solid #CFE3E9; border-radius: 14px; padding: 10px 14px; color: #2B4555; font-size: .95rem; margin: 6px 0; }}
.consejo b {{ color: {ABISMO}; }}

/* ---------- Guía de señales ---------- */
.guia {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; }}
@media (max-width: 1200px) {{ .guia {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
@media (max-width: 640px) {{ .guia {{ grid-template-columns: 1fr; }} }}
.pose {{ background: #fff; border-radius: 18px; padding: 14px 16px; border: 1px solid #CFE3E9; }}
.pose.neutral {{ background: transparent; border-style: dashed; }}
.pose .top {{ display: flex; justify-content: space-between; align-items: center; }}
.pose .grupo {{ color: {OCEANO}; font-size: .82rem; font-weight: 800; background: {ESPUMA}; padding: 2px 10px; border-radius: 999px; }}
.pose .emo {{ font-size: 1.8rem; }}
.pose svg {{ width: 130px; height: 130px; display: block; margin: 4px auto; }}
.pose .nom {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 600; font-size: 1.45rem; color: {ABISMO}; }}
.pose .accion {{ color: {ROJO}; font-weight: 800; margin: 2px 0 6px; }}
.pose p {{ margin: 0 0 6px; color: #3D5A6C; font-size: .93rem; line-height: 1.45; }}
.pose .tip {{ background: {ESPUMA}; border-radius: 10px; padding: 6px 10px; font-size: .88rem; color: {ABISMO}; }}

/* ---------- Flujo y tarjetas de datos ---------- */
.flujo {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 6px 0 14px; }}
@media (max-width: 1100px) {{ .flujo {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
.paso {{ background: #fff; border: 1px solid #CFE3E9; border-radius: 16px; padding: 12px 14px; position: relative; }}
.paso .n {{ position: absolute; top: 10px; right: 12px; font-family: 'Fredoka', system-ui, sans-serif; font-weight: 700; color: {ROJO}; }}
.paso .emo {{ font-size: 1.8rem; }}
.paso b {{ display: block; color: {ABISMO}; margin: 4px 0 2px; font-size: 1rem; }}
.paso span {{ color: #3D5A6C; font-size: .88rem; line-height: 1.35; display: block; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 6px 0 12px; }}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.kpi {{ background: #fff; border: 1px solid #CFE3E9; border-radius: 16px; padding: 12px 14px; }}
.kpi.fuerte {{ background: {ABISMO}; border-color: {ABISMO}; }}
.kpi .l {{ font-size: .88rem; color: #4E6B7C; }}
.kpi.fuerte .l, .kpi.fuerte .a {{ color: #BFE3EA; }}
.kpi .v {{ font-family: 'Fredoka', system-ui, sans-serif; font-weight: 700; font-size: 2rem; color: {ABISMO}; line-height: 1.1; }}
.kpi.fuerte .v {{ color: #fff; }}
.kpi .a {{ font-size: .82rem; color: #5F7B8A; margin-top: 2px; }}
.vacio {{ border: 2px dashed #B9D3DC; border-radius: 18px; padding: 40px 28px; text-align: center; color: #3D5A6C; background: #fff; }}
.vacio b {{ color: {ABISMO}; font-size: 1.15rem; display: block; margin-bottom: 6px; }}
</style>
"""


# ----------------------------------------------------------------------------
# Pictogramas: buzo de palitos con máscara, aletas y burbujas
# (codo, muñeca) del brazo del lado DERECHO de la pantalla en anchos de hombro.
# ----------------------------------------------------------------------------
_ESC, _CX, _CY = 40, 80, 86
_BRAZOS = {
    "abajo": ((0.60, 0.85), (0.65, 1.55)),
    "horizontal": ((1.15, 0.00), (1.85, -0.02)),
    "arriba": ((0.60, -0.80), (0.72, -1.55)),
    "aro": ((0.95, -0.70), (0.12, -1.35)),
    "cuello": ((0.60, 0.55), (-0.05, -0.30)),
    "pecho": ((0.65, 0.75), (0.05, 0.40)),
    "cruzado": ((0.30, 0.80), (-0.45, 0.20)),
}
_POSE_BRAZOS = {
    "neutral": ("abajo", "abajo"), "ok": ("aro", "aro"), "auxilio": ("abajo", "arriba"),
    "sin_aire": ("abajo", "cuello"), "poco_aire": ("abajo", "pecho"), "frio": ("cruzado", "cruzado"),
    "direccion": ("abajo", "horizontal"),
}


def _p(x, y):
    return round(_CX + x * _ESC, 1), round(_CY + y * _ESC, 1)


def pictograma(clave: str, claro: bool = False) -> str:
    trazo = "#FFFFFF" if claro else ABISMO
    a, b = _POSE_BRAZOS[clave]
    hx, hy = _p(0, -0.95)
    partes = [
        f'<svg viewBox="0 0 160 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Señal {html.escape(clave)}">',
        f'<g fill="none" stroke="{AQUA}" stroke-width="2"><circle cx="{hx + 22}" cy="{hy - 14}" r="4"/>'
        f'<circle cx="{hx + 30}" cy="{hy - 28}" r="6"/><circle cx="{hx + 24}" cy="{hy - 44}" r="3"/></g>',
        f'<g stroke="{trazo}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" fill="none">',
        f'<circle cx="{hx}" cy="{hy}" r="13" fill="{trazo}" stroke="none"/>',
        f'<polyline points="{_p(-0.5, 0)[0]},{_CY} {_p(0.5, 0)[0]},{_CY}"/>',
        f'<polyline points="{_CX},{_CY} {_CX},{_CY + 56}"/>',
        f'<polyline points="{_CX},{_CY + 56} {_CX - 16},{_CY + 92}"/><polyline points="{_CX},{_CY + 56} {_CX + 16},{_CY + 92}"/>',
    ]
    for signo, clave_brazo in ((-1, a), (1, b)):
        (ex, ey), (wx, wy) = _BRAZOS[clave_brazo]
        h, e, w = _p(0.5 * signo, 0), _p(ex * signo, ey), _p(wx * signo, wy)
        partes.append(f'<polyline points="{h[0]},{h[1]} {e[0]},{e[1]} {w[0]},{w[1]}"/>')
    partes.append("</g>")
    partes.append(f'<rect x="{hx - 11}" y="{hy - 6}" width="22" height="9" rx="4" fill="{AQUA}"/>')
    partes.append(f'<path d="M{_CX - 16} {_CY + 92} l-10 6 l14 0 z M{_CX + 16} {_CY + 92} l10 6 l-14 0 z" fill="{ROJO}"/>')
    partes.append("</svg>")
    return "".join(partes)


# ----------------------------------------------------------------------------
# Cabecera y ayudas de uso
# ----------------------------------------------------------------------------
def imagen_b64(ruta: Path) -> str:
    try:
        return base64.b64encode(Path(ruta).read_bytes()).decode()
    except OSError:
        return ""


def cabecera(logo_b64: str) -> str:
    logo = f'<div class="logo"><img src="data:image/png;base64,{logo_b64}" alt="Universidad Autónoma de Occidente"></div>' if logo_b64 else "<div></div>"
    burbujas = "".join(
        f'<span class="burbuja" style="right:{r}px;top:{t}px;width:{d}px;height:{d}px"></span>'
        for r, t, d in [(300, 14, 22), (340, 50, 12), (380, 22, 8), (270, 86, 16)])
    return (f'<div class="cabecera">{burbujas}{logo}'
            '<div><div class="titulo">BuddyPose <span class="punto">●</span> 🤿</div>'
            '<div class="lema">El compañero de buceo que entiende tus señales</div>'
            '<div class="desc">Haz una señal de buceo frente a la cámara: YOLO Pose ubica tus brazos, una red neuronal '
            'reconoce la señal y BuddyPose reacciona como tu compañero bajo el agua: da la alerta, guía el ascenso '
            'o cambia el rumbo.</div></div>'
            '<div class="creditos"><b>Aprendizaje Automático</b><br>Maestría en Inteligencia Artificial<br>y Ciencia de Datos, UAO'
            '<br><br>Presentado por<br><b>Angie y Kevin Rodríguez Duque</b></div></div>')


def pasos_uso() -> str:
    return ('<div class="pasos"><span>1️⃣ Enciende la cámara</span><span>2️⃣ Párate a unos 2 metros, de frente</span>'
            '<span>3️⃣ Haz una señal y sostenla medio segundo</span><span>4️⃣ Baja los brazos antes de la siguiente</span></div>')


def consejo(texto: str, emoji: str = "💡") -> str:
    return f'<div class="consejo">{emoji} {texto}</div>'


# ----------------------------------------------------------------------------
# En vivo
# ----------------------------------------------------------------------------
def tarjeta_comando(clase: int | None, progreso: float, disparo_reciente: bool) -> str:
    if clase is None:
        c = {"clave": "ausente", "nombre": "No te veo", "grupo": "", "emoji": "👀",
             "accion": "Ubícate de frente, con hombros y brazos dentro del cuadro."}
        estado = "ausente"
    else:
        c = CLASES[clase]
        estado = "neutral" if clase == 0 else ("alerta" if c["clave"] in ("auxilio", "sin_aire") else "activo")
    picto = f'<div class="pictograma">{pictograma(c["clave"], claro=True)}</div>' if clase not in (None, 0) else ""
    barra = (f'<div class="sostener"><span style="width:{progreso * 100:.0f}%"></span></div>'
             if clase not in (None, 0) else "")
    grupo = f'<span class="grupo">{html.escape(c["grupo"])}</span>' if clase not in (None, 0) else ""
    extra = " disparo" if disparo_reciente else ""
    etiqueta = "Señal reconocida · sostenla hasta llenar la barra" if clase not in (None, 0) else "Esperando una señal"
    accion = c["accion"] if clase != 0 else "Haz una de las señales de la pestaña 🤿 Señales"
    return (f'<div class="cmd {estado}{extra}"><div class="emo">{c["emoji"]}</div>{picto}'
            f'<div class="texto"><div class="etiqueta">{etiqueta}</div>'
            f'<div class="palabra">{html.escape(c["nombre"])}</div>'
            f'<div class="accion">{html.escape(accion)}</div>{grupo}{barra}</div></div>')


def barras_probabilidad(probs) -> str:
    if probs is None:
        probs = np.zeros(len(NOMBRES))
    top = int(np.argmax(probs)) if np.max(probs) > 0 else -1
    filas = []
    for i, (n, p) in enumerate(zip(NOMBRES, probs)):
        filas.append(f'<div class="fila{" top" if i == top else ""}"><span>{EMOJI[i]} {html.escape(n)}</span>'
                     f'<div class="barra"><span style="width:{p * 100:.0f}%"></span></div>'
                     f'<span class="pct">{p * 100:.0f}%</span></div>')
    return '<div class="probs">' + "".join(filas) + "</div>"


def lista_historial(hist) -> str:
    if not hist:
        return consejo("Aún no hay señales. Haz una y sostenla medio segundo: aquí queda el registro.", "📜")
    items = [f'<li><span class="hora">{h}</span><span>{EMOJI[c]}</span><span><b>{html.escape(NOMBRES[c])}</b> · {html.escape(m)}</span></li>'
             for h, c, m in hist[:6]]
    return '<ul class="historial">' + "".join(items) + "</ul>"


def datos_vivo(fps: float, motor: str, modo: str) -> str:
    return (f'<div class="datos"><span>⚡ <b>{fps:4.1f}</b> cuadros/s</span>'
            f'<span>🧠 Motor: <b>{html.escape(motor)}</b></span>'
            f'<span>🎮 Modo: <b>{html.escape(modo)}</b></span></div>')


def _brujula(rumbo: int) -> str:
    return (f'<svg class="brujula" viewBox="0 0 56 56"><circle cx="28" cy="28" r="25" fill="#fff" stroke="{OCEANO}" stroke-width="2"/>'
            f'<text x="28" y="12" text-anchor="middle" font-size="8" fill="{OCEANO}">N</text>'
            f'<g transform="rotate({rumbo} 28 28)"><polygon points="28,9 33,28 23,28" fill="{ROJO}"/>'
            f'<polygon points="28,47 33,28 23,28" fill="{ACERO}"/></g></svg>')


def panel_inmersion(p: dict) -> str:
    """p: estado, chip ('ok'|'mal'|'aviso'|''), aire (bar), rumbo (grados), sensacion, alerta (bool), aviso (html|None)."""
    rumbos = {0: "Norte", 90: "Este", 180: "Sur", 270: "Oeste"}
    aire = int(p["aire"])
    color = VERDE if aire >= 100 else (ARENA if aire >= 50 else ROJO)
    partes = [
        f'<div class="panel"><div class="cab"><span class="t">🛟 Panel de inmersión</span>'
        f'<span class="chip {p.get("chip", "")}">{html.escape(p["estado"])}</span></div>',
        '<div class="medidores">',
        f'<div class="med"><div class="lbl">🫧 Aire en el tanque</div><div class="val">{aire} bar</div>'
        f'<div class="tanque"><span style="width:{min(aire, 200) / 2:.0f}%;background:{color}"></span></div></div>',
        f'<div class="med rumbo">{_brujula(p["rumbo"])}<div><div class="lbl">🧭 Rumbo</div>'
        f'<div class="val">{rumbos.get(p["rumbo"] % 360, "")}</div></div></div>',
        f'<div class="med"><div class="lbl">🌡️ Sensación</div><div class="val">{html.escape(p["sensacion"])}</div></div>',
        "</div>",
    ]
    if p["alerta"]:
        partes.append('<div class="alerta-caja"><b>🚨 Alerta de emergencia activa</b>'
                      'La embarcación fue avisada y el compañero debe acercarse. Cuando todo esté bajo control, haz la señal 👌 OK.</div>')
    if p.get("aviso"):
        partes.append(f'<div class="aviso-caja">{p["aviso"]}</div>')
    if not p["alerta"] and not p.get("aviso"):
        partes.append('<div class="aviso-caja info"><b>💡 Prueba esto</b>Haz 🆘 Auxilio y mira cómo se activa la alerta; '
                      'luego 👌 OK para cancelarla. Con 🧭 Por allá la brújula gira hacia el brazo que señalas.</div>')
    partes.append('<div class="nota-seguridad">BuddyPose es un prototipo académico para practicar señales. '
                  'No reemplaza la formación de un instructor ni el equipo de seguridad.</div></div>')
    return "".join(partes)


def tarjeta_reto(r: dict) -> str:
    """r: objetivo (id), puntos, intentos, racha, msg, msg_tipo."""
    c = CLASES[r["objetivo"]]
    msg = (f'<div class="msg {r.get("msg_tipo", "")}">{html.escape(r["msg"])}</div>' if r.get("msg") else
           '<div class="msg">💡 Haz la señal que aparece arriba y sostenla medio segundo.</div>')
    return (f'<div class="reto"><small>🏆 Modo reto · haz esta señal</small><div class="meta">{pictograma(c["clave"], claro=True)}'
            f'<div><div class="nom">{c["emoji"]} {html.escape(c["nombre"])}</div><small>{html.escape(c["pose"])}</small></div></div>'
            f'<div class="marcador"><div><b>{r["puntos"]}</b>✅ aciertos</div><div><b>{r["intentos"]}</b>🎯 intentos</div>'
            f'<div><b>{r["racha"]}</b>🔥 racha</div></div>{msg}</div>')


# ----------------------------------------------------------------------------
# Pestañas de teoría
# ----------------------------------------------------------------------------
def guia_senales() -> str:
    tarjetas = []
    for c in CLASES:
        cls = "pose neutral" if c["id"] == 0 else "pose"
        tarjetas.append(
            f'<div class="{cls}"><div class="top"><span class="grupo">{html.escape(c["grupo"])}</span><span class="emo">{c["emoji"]}</span></div>'
            f'{pictograma(c["clave"])}<div class="nom">{html.escape(c["nombre"])}</div>'
            f'<div class="accion">▶ {html.escape(c["accion"])}</div><p>{html.escape(c["pose"])}</p>'
            f'<div class="tip">💡 {html.escape(c["consejo"])}</div></div>')
    return '<div class="guia">' + "".join(tarjetas) + "</div>"


def flujo_sistema() -> str:
    pasos = [
        ("📷", "Cámara", "Video en vivo, en espejo: tu derecha es la derecha de la pantalla."),
        ("🦴", "YOLO26n-pose", "Encuentra a la persona más cercana y sus 17 puntos clave."),
        ("📐", "43 variables", "Tren superior centrado en los hombros y escalado por su ancho, más ángulos."),
        ("🧠", "Red neuronal MLP", "43 → 64 → 32 → 16 → 7 con softmax: probabilidad de cada señal."),
        ("⏱️", "Suavizado", "Voto de 8 cuadros y señal sostenida 0,5 s para evitar falsas alarmas."),
        ("🛟", "Acción", "Alerta, protocolo de aire, ascenso, frío o rumbo en el panel de inmersión."),
    ]
    return '<div class="flujo">' + "".join(
        f'<div class="paso"><span class="n">{i}</span><div class="emo">{e}</div><b>{html.escape(t)}</b><span>{html.escape(d)}</span></div>'
        for i, (e, t, d) in enumerate(pasos, 1)) + "</div>"


def kpis(items) -> str:
    """items: lista de (emoji, valor, etiqueta, ayuda, fuerte)."""
    return '<div class="kpis">' + "".join(
        f'<div class="kpi{" fuerte" if f else ""}"><div class="l">{e} {html.escape(l)}</div>'
        f'<div class="v">{html.escape(str(v))}</div><div class="a">{html.escape(a)}</div></div>'
        for e, v, l, a, f in items) + "</div>"


def vacio(titulo: str, texto: str) -> str:
    return f'<div class="vacio"><b>{titulo}</b>{texto}</div>'
