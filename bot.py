import asyncio
import base64
import json
import logging
import math
import os
import re
import time
from typing import Any

import aiohttp
from aiohttp import web
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ============================================================
# CONFIGURACION - VARIABLES EN RENDER
# TELEGRAM_BOT_TOKEN, GEMINI_API_KEY, RENDER_EXTERNAL_URL
# Opcionales: GEMINI_MODEL, TELEGRAM_WEBHOOK_SECRET
# ============================================================

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
BASE_URL = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")
PORT = int(os.getenv("PORT", "10000"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
WEBHOOK_PATH = "/telegram"
ANALYSIS_BUDGET_SECONDS = 15
GEMINI_TIMEOUT_SECONDS = 12
MAX_IMAGE_BYTES = 8 * 1024 * 1024

if not TELEGRAM_TOKEN or not GEMINI_API_KEY or not BASE_URL:
    raise RuntimeError("Falta TELEGRAM_BOT_TOKEN, GEMINI_API_KEY o RENDER_EXTERNAL_URL")
if WEBHOOK_SECRET and not (1 <= len(WEBHOOK_SECRET) <= 256):
    raise RuntimeError("TELEGRAM_WEBHOOK_SECRET debe tener entre 1 y 256 caracteres")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("otc_signals")

PAIRS = [
    "EUR/USD OTC", "GBP/USD OTC", "USD/JPY OTC", "AUD/USD OTC",
    "USD/CAD OTC", "EUR/GBP OTC", "EUR/JPY OTC", "GBP/JPY OTC",
    "NZD/USD OTC", "USD/CHF OTC",
]
TIMEFRAMES = ("M1", "M5", "M10")
sessions: dict[int, dict[str, Any]] = {}
http_session: aiohttp.ClientSession | None = None
telegram_app: Application | None = None


# ============================================================
# INDICADORES
# Los OHLC se estiman de la imagen y se normalizan 0-100.
# No son cotizaciones reales ni tienen unidades de precio.
# ============================================================

def avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def ema(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def rsi(values: list[float], period: int = 14) -> float:
    if len(values) < period + 1:
        return 50.0
    changes = [values[i] - values[i - 1] for i in range(1, len(values))]
    gains = [max(v, 0.0) for v in changes[-period:]]
    losses = [max(-v, 0.0) for v in changes[-period:]]
    ag, al = avg(gains), avg(losses)
    if al <= 1e-12:
        return 100.0 if ag > 1e-12 else 50.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def true_ranges(bars: list[dict[str, float]]) -> list[float]:
    out = []
    for i, b in enumerate(bars):
        prev = bars[i - 1]["c"] if i else b["c"]
        out.append(max(b["h"] - b["l"], abs(b["h"] - prev), abs(b["l"] - prev)))
    return out


def bollinger(values: list[float], period: int = 20) -> tuple[float, float, float]:
    window = values[-period:]
    if not window:
        return 0.0, 0.0, 0.0
    middle = avg(window)
    sd = math.sqrt(avg([(v - middle) ** 2 for v in window]))
    return middle + 2 * sd, middle, middle - 2 * sd


def stochastic(bars: list[dict[str, float]], period: int = 14) -> float:
    w = bars[-period:]
    hi, lo = max(b["h"] for b in w), min(b["l"] for b in w)
    return 50.0 if hi == lo else 100.0 * (bars[-1]["c"] - lo) / (hi - lo)


def cci(bars: list[dict[str, float]], period: int = 20) -> float:
    w = bars[-period:]
    typical = [(b["h"] + b["l"] + b["c"]) / 3 for b in w]
    m = avg(typical)
    md = avg([abs(v - m) for v in typical])
    return 0.0 if md < 1e-12 else (typical[-1] - m) / (0.015 * md)


def williams_r(bars: list[dict[str, float]], period: int = 14) -> float:
    w = bars[-period:]
    hi, lo = max(b["h"] for b in w), min(b["l"] for b in w)
    return -50.0 if hi == lo else -100.0 * (hi - bars[-1]["c"]) / (hi - lo)


def calculate_indicators(bars: list[dict[str, float]]) -> dict[str, float]:
    closes = [b["c"] for b in bars]
    highs = [b["h"] for b in bars]
    lows = [b["l"] for b in bars]
    e9, e20, e50 = ema(closes, 9), ema(closes, 20), ema(closes, 50)
    macd = [a - b for a, b in zip(ema(closes, 12), ema(closes, 26))]
    macd_sig = ema(macd, 9)
    bb_u, bb_m, bb_l = bollinger(closes, 20)
    tr = true_ranges(bars)
    atr = avg(tr[-14:])
    plus_dm, minus_dm = [], []
    for i in range(1, len(bars)):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm.append(max(up, 0.0) if up > down else 0.0)
        minus_dm.append(max(down, 0.0) if down > up else 0.0)
    atr_sum = max(sum(tr[-14:]), 1e-9)
    plus_di = 100.0 * sum(plus_dm[-14:]) / atr_sum
    minus_di = 100.0 * sum(minus_dm[-14:]) / atr_sum
    dx = 100.0 * abs(plus_di - minus_di) / max(plus_di + minus_di, 1e-9)
    tenkan = (max(highs[-9:]) + min(lows[-9:])) / 2
    kijun = (max(highs[-26:]) + min(lows[-26:])) / 2
    momentum = closes[-1] - closes[-5] if len(closes) >= 5 else 0.0
    roc = 100.0 * (closes[-1] - closes[-10]) / max(abs(closes[-10]), 1e-9) if len(closes) >= 10 else 0.0
    avg_range = avg([b["h"] - b["l"] for b in bars[-14:]])
    return {
        "close": closes[-1],
        "ema9": e9[-1], "ema20": e20[-1], "ema50": e50[-1],
        "ema9_slope": e9[-1] - e9[-2] if len(e9) > 1 else 0.0,
        "ema20_slope": e20[-1] - e20[-2] if len(e20) > 1 else 0.0,
        "rsi14": rsi(closes),
        "macd": macd[-1] if macd else 0.0,
        "macd_signal": macd_sig[-1] if macd_sig else 0.0,
        "macd_hist": macd[-1] - macd_sig[-1] if macd and macd_sig else 0.0,
        "bb_upper": bb_u, "bb_middle": bb_m, "bb_lower": bb_l,
        "atr14": atr, "stoch14": stochastic(bars),
        "cci20": cci(bars), "williams14": williams_r(bars),
        "adx_proxy": dx, "plus_di": plus_di, "minus_di": minus_di,
        "ichimoku_tenkan": tenkan, "ichimoku_kijun": kijun,
        "momentum5": momentum, "roc10": roc,
        "avg_range14": avg_range,
    }


# ============================================================
# GEMINI: EXTRAER VELAS VISIBLES, SIN INVENTAR DATOS
# ============================================================

def parse_json_object(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    a, b = raw.find("{"), raw.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("Gemini no devolviÃ³ un objeto JSON")
    obj = json.loads(raw[a:b + 1])
    if not isinstance(obj, dict):
        raise ValueError("Respuesta JSON inesperada")
    return obj


async def extract_bars(image_bytes: bytes, mime_type: str) -> tuple[list[dict[str, float]], dict[str, Any]]:
    if http_session is None:
        raise RuntimeError("Cliente HTTP no inicializado")

    prompt = """
Eres un lector visual de grÃ¡ficos, no un asesor. Devuelve SOLO JSON vÃ¡lido:
{
 "visual_quality":"good|medium|poor",
 "chart_type":"candles|other|unknown",
 "notes":"breve",
 "bars":[{"o":50.0,"h":55.0,"l":47.0,"c":53.0}]
}
Lee cronolÃ³gicamente de izquierda (antigua) a derecha (reciente) hasta 80 velas COMPLETAS visibles.
Normaliza la coordenada vertical: 0 = parte inferior del Ã¡rea de precio; 100 = parte superior.
En cada vela o=apertura, h=mÃ¡ximo, l=mÃ­nimo, c=cierre.
No inventes velas ocultas, parciales, fuera de pantalla o valores que no puedas distinguir.
No confundas mechas con lÃ­neas de indicadores. Respeta h >= o,c y l <= o,c.
Si no puedes distinguir una vela, omÃ­tela. No devuelvas explicaciÃ³n fuera del JSON.
Las coordenadas son aproximaciones visuales, NO precios reales.
"""

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent"
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inlineData": {"mimeType": mime_type, "data": base64.b64encode(image_bytes).decode("ascii")}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "maxOutputTokens": 5000,
        },
    }
    timeout = aiohttp.ClientTimeout(total=GEMINI_TIMEOUT_SECONDS, connect=5)
    async with http_session.post(
        endpoint,
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json=payload,
        timeout=timeout,
    ) as resp:
        response_text = await resp.text()
        if resp.status != 200:
            # No imprimir ni devolver la API key (estÃ¡ solo en query interna).
            raise RuntimeError(f"Gemini respondiÃ³ HTTP {resp.status}: {response_text[:350]}")
        data = json.loads(response_text)

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini no devolviÃ³ candidatos; revisa el modelo y la clave API")
    parts = candidates[0].get("content", {}).get("parts", [])
    raw = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text"))
    parsed = parse_json_object(raw)

    bars: list[dict[str, float]] = []
    for item in parsed.get("bars", []):
        if not isinstance(item, dict):
            continue
        try:
            bar = {k: float(item[k]) for k in ("o", "h", "l", "c")}
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) and 0.0 <= v <= 100.0 for v in bar.values()):
            continue
        if bar["h"] < max(bar["o"], bar["c"]) or bar["l"] > min(bar["o"], bar["c"]) or bar["h"] < bar["l"]:
            continue
        bars.append(bar)
    return bars[-80:], parsed


# ============================================================
# EVALUACION EN DOS PASADAS: COMPETENCIA Y CONTRAANALISIS
# ============================================================

def evaluate_market(bars: list[dict[str, float]], timeframe: str) -> dict[str, Any]:
    if not bars:
        raise ValueError("No se distinguiÃ³ ninguna vela")
    if len(bars) < 5:
        # Siempre elegir direcciÃ³n cuando existe al menos una vela interpretable.
        last = bars[-1]
        side = "CALL" if last["c"] >= last["o"] else "PUT"
        return {
            "signal": side, "confidence": 30.0,
            "call_score": 0.1 if side == "CALL" else 0.0,
            "put_score": 0.1 if side == "PUT" else 0.0,
            "regime": "datos visuales insuficientes",
            "reasons": ["DirecciÃ³n provisional segÃºn la Ãºltima vela visible"],
            "ind": {}, "bars": len(bars), "warning": "Muy pocas velas; confianza mÃ­nima",
        }

    ind = calculate_indicators(bars)
    last, prev = bars[-1], bars[-2]
    body = last["c"] - last["o"]
    rng = max(last["h"] - last["l"], 1e-9)
    body_ratio = abs(body) / rng
    upper_wick = last["h"] - max(last["o"], last["c"])
    lower_wick = min(last["o"], last["c"]) - last["l"]

    trend_measure = abs(ind["ema9"] - ind["ema20"]) + abs(ind["ema20"] - ind["ema50"])
    trending = ind["adx_proxy"] >= 22 or trend_measure > ind["atr14"] * 0.35
    vol_ratio = ind["atr14"] / max(ind["avg_range14"], 1e-9)
    if trending:
        regime = "tendencia"
    else:
        regime = "rango/lateral"
    if vol_ratio > 1.5:
        regime += " y volatilidad alta"
    elif vol_ratio < 0.8:
        regime += " y volatilidad comprimida"

    scores = {"CALL": 0.0, "PUT": 0.0}
    reasons = {"CALL": [], "PUT": []}

    def award(side: str, points: float, why: str):
        scores[side] += points
        reasons[side].append(why)

    # Primera pasada: tendencia, momentum, osciladores, acciÃ³n del precio.
    if ind["ema9"] > ind["ema20"] > ind["ema50"]:
        award("CALL", 2.0, "EMA 9/20/50 alineadas al alza")
    elif ind["ema9"] < ind["ema20"] < ind["ema50"]:
        award("PUT", 2.0, "EMA 9/20/50 alineadas a la baja")
    if ind["ema9_slope"] > 0 and ind["ema20_slope"] > 0:
        award("CALL", 0.7, "pendiente positiva de EMA")
    elif ind["ema9_slope"] < 0 and ind["ema20_slope"] < 0:
        award("PUT", 0.7, "pendiente negativa de EMA")
    if ind["ichimoku_tenkan"] > ind["ichimoku_kijun"]:
        award("CALL", 0.6, "Tenkan por encima de Kijun")
    elif ind["ichimoku_tenkan"] < ind["ichimoku_kijun"]:
        award("PUT", 0.6, "Tenkan por debajo de Kijun")
    if ind["macd_hist"] > 0:
        award("CALL", 1.0, "MACD histograma positivo")
    elif ind["macd_hist"] < 0:
        award("PUT", 1.0, "MACD histograma negativo")
    if ind["momentum5"] > 0 and ind["roc10"] > 0:
        award("CALL", 0.9, "Momentum y ROC positivos")
    elif ind["momentum5"] < 0 and ind["roc10"] < 0:
        award("PUT", 0.9, "Momentum y ROC negativos")
    if ind["plus_di"] > ind["minus_di"]:
        award("CALL", 0.6, "DMI aproximado favorece compradores")
    elif ind["minus_di"] > ind["plus_di"]:
        award("PUT", 0.6, "DMI aproximado favorece vendedores")
    if ind["rsi14"] > 55:
        award("CALL", 0.7, "RSI muestra impulso alcista")
    elif ind["rsi14"] < 45:
        award("PUT", 0.7, "RSI muestra impulso bajista")
    if ind["stoch14"] > 60:
        award("CALL", 0.35, "EstocÃ¡stico acompaÃ±a al alza")
    elif ind["stoch14"] < 40:
        award("PUT", 0.35, "EstocÃ¡stico acompaÃ±a a la baja")
    if ind["cci20"] > 50:
        award("CALL", 0.35, "CCI positivo")
    elif ind["cci20"] < -50:
        award("PUT", 0.35, "CCI negativo")
    if body > 0 and body_ratio >= 0.6:
        award("CALL", 0.9, "vela alcista con cuerpo dominante")
    elif body < 0 and body_ratio >= 0.6:
        award("PUT", 0.9, "vela bajista con cuerpo dominante")
    if lower_wick > abs(body) * 1.4 and lower_wick > upper_wick:
        award("CALL", 0.6, "rechazo de mÃ­nimos")
    if upper_wick > abs(body) * 1.4 and upper_wick > lower_wick:
        award("PUT", 0.6, "rechazo de mÃ¡ximos")
    if last["c"] > prev["h"]:
        award("CALL", 0.8, "cierre sobre el mÃ¡ximo previo")
    elif last["c"] < prev["l"]:
        award("PUT", 0.8, "cierre bajo el mÃ­nimo previo")

    # Segunda pasada: contraanÃ¡lisis; puede invertir la direcciÃ³n.
    # En tendencia se pondera continuidad; en rango, reversiÃ³n moderada.
    close = ind["close"]
    if trending:
        if close > ind["bb_upper"] and ind["rsi14"] > 78:
            award("PUT", 0.45, "contraanÃ¡lisis: posible sobreextensiÃ³n alcista")
        elif close < ind["bb_lower"] and ind["rsi14"] < 22:
            award("CALL", 0.45, "contraanÃ¡lisis: posible sobreextensiÃ³n bajista")
    else:
        if close >= ind["bb_upper"]:
            award("PUT", 0.75, "contraanÃ¡lisis de rango: banda superior")
        elif close <= ind["bb_lower"]:
            award("CALL", 0.75, "contraanÃ¡lisis de rango: banda inferior")
        if ind["rsi14"] >= 72:
            award("PUT", 0.55, "contraanÃ¡lisis: RSI sobrecomprado")
        elif ind["rsi14"] <= 28:
            award("CALL", 0.55, "contraanÃ¡lisis: RSI sobrevendido")

    # PenalizaciÃ³n prudente de seÃ±ales contrarias al rÃ©gimen fuerte.
    if trending and ind["adx_proxy"] >= 30:
        trend_side = "CALL" if ind["ema9"] > ind["ema50"] else "PUT"
        opposite = "PUT" if trend_side == "CALL" else "CALL"
        scores[opposite] *= 0.90

    # Si ambas puntuaciones son cero, se usa la Ãºltima vela como desempate.
    if scores["CALL"] == scores["PUT"]:
        winner = "CALL" if body >= 0 else "PUT"
    else:
        winner = max(scores, key=scores.get)
    loser = "PUT" if winner == "CALL" else "CALL"
    total = scores["CALL"] + scores["PUT"]
    gap = abs(scores["CALL"] - scores["PUT"])
    # Esto es Ã­ndice heurÃ­stico, NO probabilidad estadÃ­stica.
    confidence = 35.0 if total <= 0 else 35.0 + min(45.0, 60.0 * gap / max(total, 1e-9))
    if len(bars) < 35:
        confidence = min(confidence, 48.0)
    if len(bars) < 50:
        confidence = min(confidence, 58.0)
    if not trending and vol_ratio > 1.5:
        confidence = min(confidence, 60.0)
    if abs(scores["CALL"] - scores["PUT"]) < 0.5:
        confidence = min(confidence, 50.0)

    return {
        "signal": winner,
        "confidence": round(confidence, 1),
        "call_score": round(scores["CALL"], 2),
        "put_score": round(scores["PUT"], 2),
        "regime": regime,
        "reasons": reasons[winner][:7],
        "counter_reasons": reasons[loser][:5],
        "ind": ind,
        "bars": len(bars),
        "warning": "OHLC aproximados desde imagen; confianza no validada histÃ³ricamente",
    }


def make_report(result: dict[str, Any], pair: str, timeframe: str, visual: dict[str, Any], elapsed: float) -> str:
    lines = [
        "ð ANÃLISIS OTC",
        "",
        f"Par: {pair}",
        f"Temporalidad: {timeframe}",
        f"ð¯ DIRECCIÃN ELEGIDA: {result['signal']}",
        f"Ãndice tÃ©cnico interno: {result['confidence']}/80",
        "",
        "âï¸ COMPETENCIA CALL vs PUT",
        f"CALL: {result['call_score']} puntos",
        f"PUT: {result['put_score']} puntos",
        f"RÃ©gimen: {result['regime']}",
        "",
        "ð CONTRASTE DE LA DIRECCIÃN GANADORA",
    ]
    if result.get("reasons"):
        lines.extend(f"â¢ {x}" for x in result["reasons"])
    else:
        lines.append("â¢ Datos limitados; direcciÃ³n provisional.")
    if result.get("counter_reasons"):
        lines.extend(["", "Argumentos de la direcciÃ³n contraria:"])
        lines.extend(f"â¢ {x}" for x in result["counter_reasons"][:3])
    ind = result.get("ind", {})
    if ind:
        lines.extend([
            "",
            "ð INDICADORES CALCULADOS (escala normalizada)",
            f"RSI 14: {ind['rsi14']:.1f} | EstocÃ¡stico: {ind['stoch14']:.1f}",
            f"MACD hist.: {ind['macd_hist']:.3f}",
            f"EMA 9/20/50: {ind['ema9']:.1f} / {ind['ema20']:.1f} / {ind['ema50']:.1f}",
            f"ADX proxy: {ind['adx_proxy']:.1f} | ATR: {ind['atr14']:.2f}",
            f"CCI: {ind['cci20']:.1f} | Williams %R: {ind['williams14']:.1f}",
        ])
    lines.extend([
        "",
        f"Velas interpretadas: {result['bars']}",
        f"Calidad visual Gemini: {visual.get('visual_quality', 'no indicada')}",
        f"Tiempo total: {elapsed:.1f} s",
        "",
        "â ï¸ La seÃ±al siempre elige CALL o PUT si se detecta al menos una vela. "
        "Con pocas velas la confianza se reduce mucho. Los datos se estiman de la imagen, "
        "no son precios reales. El Ã­ndice no es una probabilidad de ganar ni garantiza resultados.",
    ])
    return "\n".join(lines)


# ============================================================
# TELEGRAM HANDLERS
# ============================================================

def pair_keyboard() -> InlineKeyboardMarkup:
    rows = []
    for i in range(0, len(PAIRS), 2):
        row = [InlineKeyboardButton(PAIRS[i], callback_data=f"pair:{i}")]
        if i + 1 < len(PAIRS):
            row.append(InlineKeyboardButton(PAIRS[i + 1], callback_data=f"pair:{i+1}"))
        rows.append(row)
    return InlineKeyboardMarkup(rows)


def timeframe_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton(tf, callback_data=f"tf:{tf}") for tf in TIMEFRAMES
    ]])


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "ð¤ Bot de anÃ¡lisis OTC activo.\nEscribe /analizar para comenzar."
    )


async def analizar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    sessions[update.effective_chat.id] = {"stage": "pair"}
    await update.effective_message.reply_text(
        "Selecciona el par OTC que estÃ¡s viendo en Quotex:",
        reply_markup=pair_keyboard(),
    )


async def callbacks(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    chat_id = query.message.chat_id
    state = sessions.setdefault(chat_id, {})
    data = query.data or ""

    if data.startswith("pair:"):
        try:
            idx = int(data.split(":", 1)[1])
            pair = PAIRS[idx]
        except (ValueError, IndexError):
            await query.edit_message_text("SelecciÃ³n invÃ¡lida. Escribe /analizar otra vez.")
            return
        state.update({"pair": pair, "stage": "timeframe"})
        await query.edit_message_text(
            f"Par: {pair}\nSelecciona temporalidad:",
            reply_markup=timeframe_keyboard(),
        )
    elif data.startswith("tf:"):
        tf = data.split(":", 1)[1]
        if tf not in TIMEFRAMES or not state.get("pair"):
            await query.edit_message_text("SelecciÃ³n vencida. Escribe /analizar otra vez.")
            return
        state.update({"timeframe": tf, "stage": "photo"})
        await query.edit_message_text(
            f"Par: {state['pair']}\nTemporalidad: {tf}\n\n"
            "EnvÃ­ame la captura de Quotex. Procura mostrar el Ã¡rea de velas completa y nÃ­tida."
        )


async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    state = sessions.get(chat_id, {})
    if state.get("stage") != "photo":
        await update.effective_message.reply_text(
            "Primero escribe /analizar y selecciona el par y la temporalidad."
        )
        return

    msg = update.effective_message
    photo = msg.photo[-1] if msg.photo else None
    doc = msg.document if photo is None else None
    if doc and (not doc.mime_type or not doc.mime_type.startswith("image/")):
        await msg.reply_text("El archivo debe ser una imagen JPG o PNG.")
        return

    status = await msg.reply_text("ð Leyendo la captura y calculando indicadores...")
    started = time.monotonic()
    try:
        file_obj = await (photo.get_file() if photo else doc.get_file())
        image_bytes = bytes(await file_obj.download_as_bytearray())
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("La imagen estÃ¡ vacÃ­a o supera 8 MB. EnvÃ­ala como foto normal.")
        mime = "image/jpeg" if photo else (doc.mime_type or "image/png")
        if mime not in ("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"):
            mime = "image/jpeg"

        remaining = max(1.0, ANALYSIS_BUDGET_SECONDS - (time.monotonic() - started))
        bars, visual = await asyncio.wait_for(
            extract_bars(image_bytes, mime),
            timeout=min(GEMINI_TIMEOUT_SECONDS + 1, remaining),
        )
        if not bars:
            raise ValueError(
                "No se distinguiÃ³ ninguna vela. EnvÃ­a una captura con las velas grandes, "
                "sin menÃºs encima y con el Ã¡rea del grÃ¡fico visible."
            )
        result = evaluate_market(bars, state["timeframe"])
        elapsed = time.monotonic() - started
        await status.edit_text(
            make_report(result, state["pair"], state["timeframe"], visual, elapsed)
        )
        state["stage"] = "photo"
    except asyncio.TimeoutError:
        await status.edit_text(
            "â±ï¸ Gemini tardÃ³ mÃ¡s del tiempo disponible. No pude terminar el anÃ¡lisis. "
            "Vuelve a enviar la captura."
        )
    except Exception as exc:
        log.exception("Error al analizar imagen")
        await status.edit_text(f"â ï¸ No pude analizar esta captura: {str(exc)[:400]}")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("Error de Telegram: %s", context.error)


# ============================================================
# WEBHOOK AIOHTTP + CICLO DE VIDA
# ============================================================

async def health(_: web.Request) -> web.Response:
    return web.Response(text="OK - OTC Telegram bot running")


async def telegram_webhook(request: web.Request) -> web.Response:
    if WEBHOOK_SECRET:
        supplied = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not __import__("hmac").compare_digest(supplied, WEBHOOK_SECRET):
            raise web.HTTPUnauthorized(text="Unauthorized")
    try:
        payload = await request.json()
        update = Update.de_json(payload, telegram_app.bot)
        await telegram_app.process_update(update)
    except Exception:
        log.exception("Error procesando actualizaciÃ³n del webhook")
    return web.Response(text="OK")


async def on_web_startup(_: web.Application) -> None:
    global http_session
    http_session = aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=20, connect=8)
    )
    await telegram_app.bot.set_webhook(
        url=f"{BASE_URL}{WEBHOOK_PATH}",
        secret_token=WEBHOOK_SECRET or None,
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )
    log.info("Webhook configurado correctamente")


async def on_web_cleanup(_: web.Application) -> None:
    global http_session
    if http_session is not None:
        await http_session.close()
        http_session = None
    # No borrar webhook al reiniciar: evita dejar el bot sin endpoint durante
    # reinicios breves del proceso en Render.


async def main() -> None:
    global telegram_app

    telegram_app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .updater(None)  # aiohttp recibe los webhooks; no se inicia polling
        .build()
    )
    telegram_app.add_handler(CommandHandler("start", start))
    telegram_app.add_handler(CommandHandler("analizar", analizar))
    telegram_app.add_handler(CallbackQueryHandler(callbacks))
    telegram_app.add_handler(
        MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_image)
    )
    telegram_app.add_error_handler(error_handler)

    await telegram_app.initialize()
    await telegram_app.start()

    web_app = web.Application(client_max_size=MAX_IMAGE_BYTES + 1024 * 1024)
    web_app.router.add_get("/", health)  # GET tambiÃ©n admite HEAD automÃ¡ticamente
    web_app.router.add_post(WEBHOOK_PATH, telegram_webhook)
    web_app.on_startup.append(on_web_startup)
    web_app.on_cleanup.append(on_web_cleanup)

    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    log.info("Servicio web activo en puerto %s", PORT)

    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
        await telegram_app.stop()
        await telegram_app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
