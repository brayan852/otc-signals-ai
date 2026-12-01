
import asyncio
import base64
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from aiohttp import web
from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# ============================================================
# CONFIGURACION
# ============================================================

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

PORT = int(os.environ.get("PORT", "10000"))
BASE_URL = os.environ.get("RENDER_EXTERNAL_URL", "").rstrip("/")
WEBHOOK_SECRET = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()

GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)

# Identificador no adivinable para la ruta del webhook.
WEBHOOK_PATH = base64.urlsafe_b64encode(
    TELEGRAM_TOKEN.encode()
).decode().rstrip("=")[:32]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("quotex_bot")

# ============================================================
# PARES OTC
# ============================================================

OTC_PAIRS = [
    "EUR/USD OTC",
    "GBP/USD OTC",
    "USD/JPY OTC",
    "AUD/USD OTC",
    "USD/CAD OTC",
    "USD/CHF OTC",
    "NZD/USD OTC",
    "EUR/GBP OTC",
    "EUR/JPY OTC",
    "GBP/JPY OTC",
    "AUD/JPY OTC",
    "EUR/AUD OTC",
    "GBP/AUD OTC",
    "AUD/CAD OTC",
    "CAD/JPY OTC",
    "CHF/JPY OTC",
    "EUR/CHF OTC",
    "GBP/CHF OTC",
]

TIMEFRAMES = ["M1", "M5", "M10"]

# Ajustes por temporalidad.
# Los periodos se aplican a las velas de la captura.
PROFILES = {
    "M1": {
        "ema_fast": 8,
        "ema_slow": 21,
        "rsi": 9,
        "atr": 9,
        "stoch": 9,
    },
    "M5": {
        "ema_fast": 9,
        "ema_slow": 21,
        "rsi": 14,
        "atr": 14,
        "stoch": 14,
    },
    "M10": {
        "ema_fast": 12,
        "ema_slow": 26,
        "rsi": 14,
        "atr": 14,
        "stoch": 14,
    },
}

ANALYSIS_TIMEOUT = 14
MAX_IMAGE_BYTES = 8 * 1024 * 1024

# ============================================================
# MENSAJES Y TECLADOS
# ============================================================

def pair_keyboard():
    rows = []
    for i in range(0, len(OTC_PAIRS), 2):
        row = [
            InlineKeyboardButton(
                OTC_PAIRS[i],
                callback_data=f"PAIR|{OTC_PAIRS[i]}",
            )
        ]
        if i + 1 < len(OTC_PAIRS):
            row.append(
                InlineKeyboardButton(
                    OTC_PAIRS[i + 1],
                    callback_data=f"PAIR|{OTC_PAIRS[i + 1]}",
                )
            )
        rows.append(row)

    rows.append([
        InlineKeyboardButton("Cancelar", callback_data="CANCEL")
    ])
    return InlineKeyboardMarkup(rows)


def timeframe_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("M1", callback_data="TF|M1"),
            InlineKeyboardButton("M5", callback_data="TF|M5"),
            InlineKeyboardButton("M10", callback_data="TF|M10"),
        ],
        [
            InlineKeyboardButton("Cancelar", callback_data="CANCEL")
        ],
    ])


# ============================================================
# FUNCIONES MATEMATICAS
# ============================================================

def ema(values, period):
    if len(values) < period:
        return None

    alpha = 2.0 / (period + 1.0)
    result = sum(values[:period]) / period

    for value in values[period:]:
        result = alpha * value + (1.0 - alpha) * result

    return result


def rsi(values, period):
    if len(values) <= period:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(x, 0.0) for x in changes]
    losses = [max(-x, 0.0) for x in changes]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(changes)):
        avg_gain = (
            avg_gain * (period - 1) + gains[i]
        ) / period
        avg_loss = (
            avg_loss * (period - 1) + losses[i]
        ) / period

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def bollinger(values, period=20, deviations=2.0):
    if len(values) < period:
        return None

    sample = values[-period:]
    mean = sum(sample) / period
    variance = sum((x - mean) ** 2 for x in sample) / period
    std = variance ** 0.5

    return {
        "middle": mean,
        "upper": mean + deviations * std,
        "lower": mean - deviations * std,
        "std": std,
    }


def atr(bars, period):
    if len(bars) <= period:
        return None

    ranges = []
    for i in range(1, len(bars)):
        current = bars[i]
        previous_close = bars[i - 1]["close"]

        tr = max(
            current["high"] - current["low"],
            abs(current["high"] - previous_close),
            abs(current["low"] - previous_close),
        )
        ranges.append(tr)

    if len(ranges) < period:
        return None

    value = sum(ranges[:period]) / period
    for item in ranges[period:]:
        value = (value * (period - 1) + item) / period

    return value


def stochastic(bars, period):
    if len(bars) < period:
        return None

    sample = bars[-period:]
    highest = max(x["high"] for x in sample)
    lowest = min(x["low"] for x in sample)
    close = bars[-1]["close"]

    if highest == lowest:
        return 50.0

    return 100.0 * (close - lowest) / (highest - lowest)


def linear_slope(values, period=10):
    if len(values) < period:
        return None

    sample = values[-period:]
    n = len(sample)
    x_mean = (n - 1) / 2
    y_mean = sum(sample) / n

    numerator = sum(
        (i - x_mean) * (value - y_mean)
        for i, value in enumerate(sample)
    )
    denominator = sum(
        (i - x_mean) ** 2 for i in range(n)
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator


def calculate_indicators(bars, timeframe):
    profile = PROFILES[timeframe]
    closes = [x["close"] for x in bars]

    fast = ema(closes, profile["ema_fast"])
    slow = ema(closes, profile["ema_slow"])
    rsi_value = rsi(closes, profile["rsi"])
    atr_value = atr(bars, profile["atr"])
    stoch_value = stochastic(bars, profile["stoch"])
    bands = bollinger(closes, 20, 2.0)

    macd_fast = ema(closes, 12)
    macd_slow = ema(closes, 26)

    macd_line = None
    macd_signal = None
    macd_hist = None

    if macd_fast is not None and macd_slow is not None:
        macd_line = macd_fast - macd_slow

        # Serie MACD aproximada para la señal.
        macd_series = []
        for i in range(26, len(closes) + 1):
            f = ema(closes[:i], 12)
            s = ema(closes[:i], 26)
            if f is not None and s is not None:
                macd_series.append(f - s)

        if len(macd_series) >= 9:
            macd_signal = ema(macd_series, 9)
            macd_hist = macd_line - macd_signal

    slope = linear_slope(closes, 10)

    last = bars[-1]
    candle_range = max(last["high"] - last["low"], 0.000001)
    body = last["close"] - last["open"]
    upper_wick = last["high"] - max(last["open"], last["close"])
    lower_wick = min(last["open"], last["close"]) - last["low"]

    return {
        "ema_fast": fast,
        "ema_slow": slow,
        "rsi": rsi_value,
        "atr": atr_value,
        "stochastic": stoch_value,
        "bollinger": bands,
        "macd": macd_line,
        "macd_signal": macd_signal,
        "macd_histogram": macd_hist,
        "slope": slope,
        "last_body": body,
        "last_range": candle_range,
        "upper_wick": upper_wick,
        "lower_wick": lower_wick,
        "close": closes[-1],
    }


# ============================================================
# ESTRATEGIAS Y BUSQUEDA ADAPTATIVA
# ============================================================

def evaluate_strategies(bars, indicators):
    closes = [x["close"] for x in bars]
    last = bars[-1]

    votes = []
    details = []

    def add(name, direction, strength):
        if direction in (-1, 1) and strength > 0:
            votes.append((direction, strength))
            details.append(name)

    fast = indicators["ema_fast"]
    slow = indicators["ema_slow"]
    rv = indicators["rsi"]
    stoch = indicators["stochastic"]
    bands = indicators["bollinger"]
    macd_hist = indicators["macd_histogram"]
    slope = indicators["slope"]

    # 1. Tendencia EMA.
    if fast is not None and slow is not None:
        if fast > slow:
            add("Cruce/tendencia EMA", 1, 1.0)
        elif fast < slow:
            add("Cruce/tendencia EMA", -1, 1.0)

    # 2. RSI: reversión solo en extremos.
    if rv is not None:
        if rv <= 30:
            add("RSI sobreventa", 1, 1.0)
        elif rv >= 70:
            add("RSI sobrecompra", -1, 1.0)

    # 3. MACD.
    if macd_hist is not None:
        if macd_hist > 0:
            add("Momentum MACD", 1, 0.9)
        elif macd_hist < 0:
            add("Momentum MACD", -1, 0.9)

    # 4. Bandas de Bollinger.
    if bands is not None:
        if last["close"] < bands["lower"]:
            add("Bollinger inferior", 1, 0.8)
        elif last["close"] > bands["upper"]:
            add("Bollinger superior", -1, 0.8)

    # 5. Estocástico.
    if stoch is not None:
        if stoch < 20:
            add("Estocástico bajo", 1, 0.8)
        elif stoch > 80:
            add("Estocástico alto", -1, 0.8)

    # 6. Regresión lineal / momentum.
    if slope is not None:
        if slope > 0:
            add("Pendiente matemática", 1, 0.8)
        elif slope < 0:
            add("Pendiente matemática", -1, 0.8)

    # 7. Ruptura del rango previo.
    if len(bars) >= 12:
        previous = bars[-11:-1]
        previous_high = max(x["high"] for x in previous)
        previous_low = min(x["low"] for x in previous)

        if last["close"] > previous_high:
            add("Ruptura de máximo", 1, 1.0)
        elif last["close"] < previous_low:
            add("Ruptura de mínimo", -1, 1.0)

    # 8. Vela y mechas.
    candle_range = indicators["last_range"]
    body_ratio = abs(indicators["last_body"]) / candle_range

    if body_ratio > 0.65:
        direction = 1 if indicators["last_body"] > 0 else -1
        add("Vela de impulso", direction, 0.7)

    if indicators["lower_wick"] / candle_range > 0.55:
        add("Rechazo de mínimos", 1, 0.7)

    if indicators["upper_wick"] / candle_range > 0.55:
        add("Rechazo de máximos", -1, 0.7)

    # Búsqueda adaptativa: prueba umbrales alternativos
    # de RSI y distintas combinaciones EMA.
    adaptive_tests = []

    for low, high in [(25, 75), (30, 70), (35, 65)]:
        if rv is not None:
            if rv <= low:
                adaptive_tests.append((1, 0.65))
            elif rv >= high:
                adaptive_tests.append((-1, 0.65))

    for fast_period, slow_period in [
        (5, 13), (8, 21), (9, 26), (12, 30)
    ]:
        ef = ema(closes, fast_period)
        es = ema(closes, slow_period)
        if ef is not None and es is not None:
            if ef > es:
                adaptive_tests.append((1, 0.55))
            elif ef < es:
                adaptive_tests.append((-1, 0.55))

    for direction, strength in adaptive_tests:
        votes.append((direction, strength))

    total_weight = sum(weight for _, weight in votes)

    if total_weight <= 0:
        return {
            "direction": 0,
            "consensus": 0,
            "strategies": details,
            "buy_weight": 0,
            "sell_weight": 0,
        }

    buy_weight = sum(
        weight for direction, weight in votes if direction == 1
    )
    sell_weight = sum(
        weight for direction, weight in votes if direction == -1
    )

    if buy_weight > sell_weight:
        direction = 1
        consensus = 100 * buy_weight / total_weight
    elif sell_weight > buy_weight:
        direction = -1
        consensus = 100 * sell_weight / total_weight
    else:
        direction = 0
        consensus = 50

    return {
        "direction": direction,
        "consensus": round(consensus),
        "strategies": details,
        "buy_weight": round(buy_weight, 2),
        "sell_weight": round(sell_weight, 2),
    }


# ============================================================
# GEMINI: LECTURA VISUAL DE LA CAPTURA
# ============================================================

ANALYSIS_PROMPT = """
Eres un analista visual de gráficos financieros. Analiza la captura
de Quotex que recibes.

Par seleccionado: {pair}
Temporalidad seleccionada: {timeframe}

La captura se envía aproximadamente 20 segundos antes del cierre
de la vela actual. El objetivo es evaluar la posible dirección de
la SIGUIENTE vela, no la vela que ya está abierta.

Extrae las últimas velas que se vean completas, preferiblemente
30 o más. Devuelve sus valores OHLC ESTIMADOS en una escala visual
relativa de 0 a 100, donde 100 es la zona más alta del gráfico y
0 la más baja. No inventes velas que no se vean. Ordena las velas
de la más antigua a la más reciente.

IMPORTANTE:
- Los OHLC extraídos de una imagen son aproximaciones visuales,
  no precios históricos exactos.
- Si no puedes leer al menos 20 velas con claridad, devuelve
  visual_quality como "insufficient".
- No inventes indicadores que no sean visibles.
- Examina tendencia, soportes, resistencias, acción del precio,
  patrones, mechas, impulso, consolidación, rupturas, retesteos,
  posibles falsas rupturas, divergencias visibles y volatilidad.
- Identifica si el gráfico está borroso, cortado o con poca
  información.
- Si aparece un temporizador visible, intenta leer los segundos
  restantes. Si no aparece, usa null.
- No prometas aciertos ni inventes probabilidades.
- No fuerces una dirección.

Devuelve ÚNICAMENTE JSON válido con esta estructura:

{{
  "visual_quality": "good",
  "bars": [
    {{"open": 50, "high": 55, "low": 48, "close": 53}}
  ],
  "chart_timer_seconds": null,
  "visible_indicators": ["RSI", "EMA"],
  "market_structure": "descripción breve",
  "price_action": "descripción breve",
  "support_resistance": "descripción breve",
  "candle_patterns": "descripción breve",
  "volatility": "low, medium o high",
  "visual_opinion": "bullish, bearish o neutral",
  "visual_notes": "observaciones y limitaciones"
}}
"""


def extract_json(text):
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        raise ValueError("Gemini no devolvió JSON válido.")

    return json.loads(text[start:end + 1])


def gemini_image_analysis(image_bytes, mime_type, pair, timeframe):
    prompt = ANALYSIS_PROMPT.format(
        pair=pair,
        timeframe=timeframe,
    )

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(
                            image_bytes
                        ).decode("ascii"),
                    }
                },
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 3500,
            "responseMimeType": "application/json",
        },
    }

    request = Request(
        GEMINI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )

    with urlopen(request, timeout=12) as response:
        raw = response.read()

    data = json.loads(raw.decode("utf-8"))

    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini no devolvió un análisis.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [
        part.get("text", "")
        for part in parts
        if part.get("text")
    ]

    if not text_parts:
        raise ValueError("La respuesta de Gemini llegó vacía.")

    return extract_json("\n".join(text_parts))


# ============================================================
# VALIDACION DE VELAS EXTRAIDAS
# ============================================================

def validate_bars(raw_bars):
    if not isinstance(raw_bars, list):
        return []

    result = []

    for item in raw_bars:
        if not isinstance(item, dict):
            continue

        try:
            bar = {
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
            }
        except (KeyError, TypeError, ValueError):
            continue

        values = list(bar.values())
        if not all(0 <= x <= 100 for x in values):
            continue

        if bar["high"] < max(bar["open"], bar["close"]):
            continue

        if bar["low"] > min(bar["open"], bar["close"]):
            continue

        if bar["high"] < bar["low"]:
            continue

        result.append(bar)

    return result


# ============================================================
# ANALISIS COMPLETO
# ============================================================

def make_final_analysis(visual, pair, timeframe):
    bars = validate_bars(visual.get("bars", []))

    if visual.get("visual_quality") != "good":
        return {
            "signal": "SIN ENTRADA",
            "reason": "La calidad visual de la captura no es suficiente.",
            "consensus": 0,
            "bars_count": len(bars),
        }

    if len(bars) < 20:
        return {
            "signal": "SIN ENTRADA",
            "reason": (
                "No se pudieron leer al menos 20 velas completas "
                "para calcular los indicadores."
            ),
            "consensus": 0,
            "bars_count": len(bars),
        }

    indicators = calculate_indicators(bars, timeframe)
    strategy_result = evaluate_strategies(bars, indicators)

    direction = strategy_result["direction"]
    consensus = strategy_result["consensus"]

    visual_opinion = str(
        visual.get("visual_opinion", "neutral")
    ).lower()

    visual_direction = {
        "bullish": 1,
        "bearish": -1,
    }.get(visual_opinion, 0)

    # La opinión visual no puede anular los cálculos.
    # Si contradice la mayoría, se reduce la confianza de consenso.
    if visual_direction and direction and visual_direction != direction:
        consensus = max(0, consensus - 15)

    # Exigir consenso y evidencia mínima.
    if direction == 0 or consensus < 65:
        signal = "SIN ENTRADA"
    elif direction == 1:
        signal = "CALL"
    else:
        signal = "PUT"

    # No presentar el consenso como probabilidad de ganar.
    return {
        "signal": signal,
        "consensus": consensus,
        "bars_count": len(bars),
        "strategies": strategy_result["strategies"],
        "indicators": indicators,
        "visual": visual,
        "buy_weight": strategy_result["buy_weight"],
        "sell_weight": strategy_result["sell_weight"],
    }


def format_result(result, pair, timeframe, elapsed):
    if result["signal"] == "SIN ENTRADA":
        return (
            "⚠️ SIN ENTRADA\n\n"
            f"Par: {pair}\n"
            f"Temporalidad: {timeframe}\n"
            f"Velas utilizables: {result.get('bars_count', 0)}\n\n"
            f"Motivo: {result.get('reason', 'Las estrategias no coinciden suficientemente.')}\n\n"
            "No se fuerza una operación."
        )

    indicators = result["indicators"]
    visual = result["visual"]

    direction_text = (
        "🟢 CALL / SUBE"
        if result["signal"] == "CALL"
        else "🔴 PUT / BAJA"
    )

    strategies = result.get("strategies", [])
    strategy_text = ", ".join(strategies[:8]) or "Sin confirmaciones"

    rsi_value = indicators.get("rsi")
    rsi_text = (
        f"{rsi_value:.1f}" if rsi_value is not None else "No disponible"
    )

    ema_fast = indicators.get("ema_fast")
    ema_slow = indicators.get("ema_slow")

    ema_text = (
        f"{ema_fast:.2f} / {ema_slow:.2f}"
        if ema_fast is not None and ema_slow is not None
        else "No disponible"
    )

    macd_value = indicators.get("macd_histogram")
    macd_text = (
        f"{macd_value:.4f}"
        if macd_value is not None
        else "No disponible"
    )

    return (
        f"{direction_text}\n\n"
        f"Par: {pair}\n"
        f"Temporalidad: {timeframe}\n"
        f"Consenso de estrategias: {result['consensus']}%\n"
        f"Tiempo de análisis: {elapsed:.1f} segundos\n\n"
        "📐 ANÁLISIS MATEMÁTICO\n"
        f"RSI: {rsi_text}\n"
        f"EMA rápida/lenta: {ema_text}\n"
        f"MACD histograma: {macd_text}\n"
        f"Pendiente: {indicators.get('slope')}\n"
        f"ATR estimado: {indicators.get('atr')}\n"
        f"Estocástico: {indicators.get('stochastic')}\n\n"
        "🧠 ESTRATEGIAS QUE COINCIDEN\n"
        f"{strategy_text}\n\n"
        "👁️ LECTURA VISUAL\n"
        f"{visual.get('market_structure', 'No disponible')}\n"
        f"{visual.get('price_action', 'No disponible')}\n\n"
        "⚠️ El consenso es una medida de coincidencia entre "
        "métodos, NO una probabilidad comprobada de ganar. "
        "Los valores OHLC se estiman desde la imagen."
    )


# ============================================================
# COMANDOS TELEGRAM
# ============================================================

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 BOT QUOTEX OTC CON GEMINI\n\n"
        "Usa /analizar para comenzar.\n"
        "Primero elegirás el par OTC, después la temporalidad "
        "y finalmente enviarás la captura del gráfico.\n\n"
        "Comandos:\n"
        "/analizar - iniciar análisis\n"
        "/cancelar - cancelar selección\n"
        "/estado - ver selección actual"
    )


async def analizar_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()
    context.user_data["stage"] = "pair"

    await update.message.reply_text(
        "1️⃣ ELIGE EL PAR OTC:",
        reply_markup=pair_keyboard(),
    )


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data.clear()
    await update.message.reply_text(
        "Proceso cancelado. Cuando quieras, escribe /analizar."
    )


async def estado_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    pair = context.user_data.get("pair", "No seleccionado")
    timeframe = context.user_data.get("timeframe", "No seleccionada")
    stage = context.user_data.get("stage", "Sin proceso")

    await update.message.reply_text(
        f"Estado: {stage}\nPar: {pair}\nTemporalidad: {timeframe}"
    )


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    data = query.data or ""

    if data == "CANCEL":
        context.user_data.clear()
        await query.edit_message_text(
            "Proceso cancelado. Escribe /analizar para comenzar otra vez."
        )
        return

    if data.startswith("PAIR|"):
        pair = data.split("|", 1)[1]

        if pair not in OTC_PAIRS:
            await query.edit_message_text("Par no válido. Escribe /analizar.")
            return

        context.user_data["pair"] = pair
        context.user_data["stage"] = "timeframe"

        await query.edit_message_text(
            f"Par seleccionado: {pair}\n\n"
            "2️⃣ AHORA ELIGE LA TEMPORALIDAD:",
            reply_markup=timeframe_keyboard(),
        )
        return

    if data.startswith("TF|"):
        timeframe = data.split("|", 1)[1]

        if timeframe not in TIMEFRAMES:
            await query.edit_message_text(
                "Temporalidad no válida. Escribe /analizar."
            )
            return

        if not context.user_data.get("pair"):
            await query.edit_message_text(
                "Primero debes elegir el par. Escribe /analizar."
            )
            return

        context.user_data["timeframe"] = timeframe
        context.user_data["stage"] = "photo"

        pair = context.user_data["pair"]

        await query.edit_message_text(
            f"Par: {pair}\n"
            f"Temporalidad: {timeframe}\n\n"
            "3️⃣ ENVÍA LA CAPTURA DE QUOTEX.\n\n"
            "Envíala aproximadamente 20 segundos antes "
            "del cierre de la vela actual.\n"
            "Procura que se vean al menos 20 velas completas, "
            "el nombre del par y los indicadores que tengas "
            "activados.\n\n"
            "Cuando llegue la imagen, comenzará el análisis."
        )


# ============================================================
# RECEPCION DE CAPTURAS
# ============================================================

async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get("stage") != "photo":
        await update.message.reply_text(
            "Primero escribe /analizar, elige el par y la temporalidad."
        )
        return

    pair = context.user_data.get("pair")
    timeframe = context.user_data.get("timeframe")

    if not pair or not timeframe:
        context.user_data.clear()
        await update.message.reply_text(
            "Falta seleccionar el par o la temporalidad. "
            "Escribe /analizar."
        )
        return

    photo = update.message.photo[-1]
    start = time.monotonic()

    status = await update.message.reply_text(
        "🔎 Captura recibida.\n"
        f"Par: {pair}\n"
        f"Temporalidad: {timeframe}\n\n"
        "Analizando estructura, velas, indicadores y estrategias..."
    )

    try:
        telegram_file = await context.bot.get_file(photo.file_id)
        image_bytes = bytes(await telegram_file.download_as_bytearray())

        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("La imagen supera el tamaño permitido.")

        # Las fotos de Telegram se entregan normalmente como JPEG.
        mime_type = "image/jpeg"

        remaining = ANALYSIS_TIMEOUT - (time.monotonic() - start)
        if remaining <= 0:
            raise TimeoutError("Se agotó el tiempo de análisis.")

        visual = await asyncio.wait_for(
            asyncio.to_thread(
                gemini_image_analysis,
                image_bytes,
                mime_type,
                pair,
                timeframe,
            ),
            timeout=remaining,
        )

        result = make_final_analysis(visual, pair, timeframe)
        elapsed = time.monotonic() - start

        # No se presenta como señal oportuna si llegó demasiado tarde.
        if elapsed > ANALYSIS_TIMEOUT:
            raise TimeoutError("El análisis terminó fuera del límite.")

        text = format_result(result, pair, timeframe, elapsed)

        await status.edit_text(text)

        context.user_data.clear()

    except asyncio.TimeoutError:
        await status.edit_text(
            "⏱️ ANÁLISIS DEMORADO\n\n"
            "Gemini no terminó dentro del tiempo previsto. "
            "No enviaré una señal tardía para la siguiente vela.\n\n"
            "Cuando estés listo, escribe /analizar y envía una "
            "captura nueva."
        )
        context.user_data.clear()

    except HTTPError as exc:
        error_body = ""
        try:
            error_body = exc.read().decode("utf-8")[:500]
        except Exception:
            pass

        log.error("Gemini HTTP %s: %s", exc.code, error_body)

        await status.edit_text(
            "⚠️ GEMINI NO PUDO COMPLETAR EL ANÁLISIS.\n"
            f"Error HTTP: {exc.code}\n\n"
            "No se generó ninguna señal. Intenta nuevamente."
        )
        context.user_data.clear()

    except (URLError, ValueError, KeyError, json.JSONDecodeError) as exc:
        log.exception("Error procesando captura")

        await status.edit_text(
            "⚠️ NO SE PUDO COMPLETAR EL ANÁLISIS.\n"
            f"Detalle: {str(exc)[:350]}\n\n"
            "No se inventaron datos ni señales."
        )
        context.user_data.clear()

    except Exception:
        log.exception("Error inesperado analizando captura")

        await status.edit_text(
            "⚠️ OCURRIÓ UN ERROR INESPERADO.\n"
            "No se generó ninguna señal. Intenta nuevamente."
        )
        context.user_data.clear()


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if context.user_data.get("stage") == "photo":
        await update.message.reply_text(
            "Estoy esperando la captura del gráfico. "
            "Envíala como foto, no como texto."
        )


# ============================================================
# WEBHOOK DE TELEGRAM Y SERVIDOR RENDER
# ============================================================

async def telegram_webhook(request):
    if WEBHOOK_SECRET:
        received = request.headers.get(
            "X-Telegram-Bot-Api-Secret-Token", ""
        )
        if received != WEBHOOK_SECRET:
            raise web.HTTPUnauthorized()

    try:
        data = await request.json()
        update = Update.de_json(data, application.bot)
        await application.process_update(update)
    except Exception:
        log.exception("No se pudo procesar la actualización de Telegram")
        raise web.HTTPBadRequest()

    return web.Response(text="OK")


async def health(request):
    return web.json_response({
        "status": "ok",
        "service": "quotex-otc-gemini",
        "model": GEMINI_MODEL,
    })


async def home(request):
    return web.Response(text="Quotex OTC Gemini Bot is running.")


async def main():
    global application

    if not BASE_URL:
        raise RuntimeError(
            "Falta RENDER_EXTERNAL_URL en el entorno de Render."
        )

    application = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .build()
    )

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("analizar", analizar_command))
    application.add_handler(CommandHandler("cancelar", cancel_command))
    application.add_handler(CommandHandler("estado", estado_command))
    application.add_handler(CallbackQueryHandler(callback_handler))
    application.add_handler(
        MessageHandler(filters.PHOTO, photo_handler)
    )
    application.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            text_handler,
        )
    )

    await application.initialize()
    await application.start()

    webhook_url = f"{BASE_URL}/telegram/{WEBHOOK_PATH}"

    await application.bot.set_webhook(
        url=webhook_url,
        secret_token=WEBHOOK_SECRET or None,
        allowed_updates=["message", "callback_query"],
        drop_pending_updates=True,
    )

    server = web.Application(client_max_size=10 * 1024 * 1024)
    server.router.add_get("/", home)
    server.router.add_get("/health", health)
    server.router.add_post(
        f"/telegram/{WEBHOOK_PATH}",
        telegram_webhook,
    )

    runner = web.AppRunner(server)
    await runner.setup()

    site = web.TCPSite(
        runner,
        host="0.0.0.0",
        port=PORT,
    )
    await site.start()

    log.info("Bot iniciado.")
    log.info("Webhook activo en %s", webhook_url)
    log.info("Modelo Gemini: %s", GEMINI_MODEL)

    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
        await application.stop()
        await application.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
