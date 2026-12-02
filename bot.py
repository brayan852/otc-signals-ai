
import asyncio
import logging
import math
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, timedelta, timezone

import aiohttp
import numpy as np
import pandas as pd

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ============================================================
# CONFIGURACION
# ============================================================

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]

API_URL = "https://api.twelvedata.com"

# ============================================================
# PARES PRINCIPALES FOREX
# ============================================================

QUOTEX_MAJOR_PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD",
    "USD/CHF",
    "NZD/USD",
]

TIMEFRAMES = {
    "M1": {"api": "1min", "minutes": 1},
    "M5": {"api": "5min", "minutes": 5},
    "M10": {"api": "1min", "minutes": 10},
}

MIN_CANDLES = 100
MAX_CANDLES = 500
REQUEST_TIMEOUT = 25

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("forex_bot")

API_SEMAPHORE = asyncio.Semaphore(3)
PAIR_CACHE = []
PAIR_CACHE_TIME = 0

USER_STATE = {}
USER_LOCKS = {}


# ============================================================
# UTILIDADES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc)


def safe_float(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def get_user_lock(user_id):
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]


def timeframe_minutes(timeframe):
    return TIMEFRAMES[timeframe]["minutes"]


def next_candle_time(timeframe):
    minutes = timeframe_minutes(timeframe)
    now = utc_now()

    total = now.hour * 60 + now.minute
    next_total = ((total // minutes) + 1) * minutes

    days = next_total // 1440
    next_total %= 1440

    result = now.replace(
        hour=next_total // 60,
        minute=next_total % 60,
        second=0,
        microsecond=0,
    )

    if days:
        result += timedelta(days=days)

    return result


def format_time(value):
    return value.strftime("%H:%M:%S UTC")


# ============================================================
# API TWELVE DATA
# ============================================================

async def api_get(endpoint, params=None):
    request_params = dict(params or {})
    request_params["apikey"] = TWELVE_DATA_API_KEY

    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)

    async with API_SEMAPHORE:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                f"{API_URL}/{endpoint}",
                params=request_params,
            ) as response:

                data = await response.json(content_type=None)

                if response.status != 200:
                    raise RuntimeError(
                        f"Error HTTP Twelve Data: {response.status}"
                    )

                if isinstance(data, dict):
                    if data.get("status") == "error" or data.get("code"):
                        raise RuntimeError(
                            data.get("message", "Error de Twelve Data")
                        )

                return data


async def get_forex_pairs(force=False):
    global PAIR_CACHE, PAIR_CACHE_TIME

    now = time.time()

    if PAIR_CACHE and not force and now - PAIR_CACHE_TIME < 1800:
        return PAIR_CACHE.copy()

    data = await api_get("forex_pairs")
    raw_pairs = data.get("data", [])

    available_pairs = set()

    for item in raw_pairs:
        symbol = item.get("symbol")

        if symbol:
            normalized = str(symbol).strip().upper()
            available_pairs.add(normalized)

    # Mostrar solamente los siete pares principales.
    # Se comprueba que Twelve Data tenga cada instrumento.
    pairs = [
        pair
        for pair in QUOTEX_MAJOR_PAIRS
        if pair in available_pairs
    ]

    if not pairs:
        raise RuntimeError(
            "Twelve Data no devolvió ninguno de los "
            "7 pares principales configurados. "
            "Comprueba la disponibilidad de Forex en tu API."
        )

    PAIR_CACHE = pairs
    PAIR_CACHE_TIME = now

    logger.info(
        "Pares Forex principales disponibles: %s",
        ", ".join(pairs),
    )

    return pairs.copy()


async def get_candles(symbol, interval, outputsize=MAX_CANDLES):
    data = await api_get(
        "time_series",
        {
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "timezone": "UTC",
            "format": "JSON",
        },
    )

    values = data.get("values")

    if not values:
        raise RuntimeError(
            f"No llegaron velas para {symbol} en {interval}."
        )

    df = pd.DataFrame(values)

    required = ["datetime", "open", "high", "low", "close"]

    if any(column not in df.columns for column in required):
        raise RuntimeError("La respuesta de velas está incompleta.")

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce",
    )

    df = df.dropna(
        subset=["datetime", "open", "high", "low", "close"]
    )

    df = df.sort_values("datetime")
    df = df.drop_duplicates("datetime")
    df = df.set_index("datetime")

    interval_minutes = {
        "1min": 1,
        "5min": 5,
        "15min": 15,
    }.get(interval)

    if interval_minutes:
        cutoff = utc_now() - timedelta(minutes=interval_minutes)
        df = df[df.index <= cutoff]

    if len(df) < MIN_CANDLES:
        raise RuntimeError(
            f"Datos insuficientes: {len(df)} velas; "
            f"se necesitan {MIN_CANDLES}."
        )

    return df.tail(MAX_CANDLES).copy()


async def get_analysis_frames(symbol, selected_timeframe):
    tasks = {
        "M1": get_candles(symbol, "1min"),
        "M5": get_candles(symbol, "5min"),
        "M15": get_candles(symbol, "15min"),
    }

    results = await asyncio.gather(
        *tasks.values(),
        return_exceptions=True,
    )

    frames = {}

    for timeframe, result in zip(tasks.keys(), results):
        if isinstance(result, Exception):
            logger.warning(
                "No se obtuvo %s para %s: %s",
                timeframe,
                symbol,
                result,
            )
        else:
            frames[timeframe] = result

    if selected_timeframe not in frames:
        raise RuntimeError(
            f"No hay datos suficientes para {selected_timeframe}."
        )

    return frames


# ============================================================
# INDICADORES
# ============================================================

def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    result = 100 - (100 / (1 + rs))

    return result.fillna(50)


def calculate_atr(df, period=14):
    previous = df["close"].shift(1)

    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous).abs(),
            (df["low"] - previous).abs(),
        ],
        axis=1,
    )

    return ranges.max(axis=1).ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def calculate_adx(df, period=14):
    up = df["high"].diff()
    down = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0.0),
        index=df.index,
    )

    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0.0),
        index=df.index,
    )

    atr = calculate_atr(df, period).replace(0, np.nan)

    plus_di = (
        100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    )

    minus_di = (
        100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    )

    denominator = (plus_di + minus_di).replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / denominator

    adx = dx.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return plus_di.fillna(0), minus_di.fillna(0), adx.fillna(0)


def calculate_indicators(df):
    data = df.copy()
    close = data["close"]
    high = data["high"]
    low = data["low"]

    for period in [5, 9, 12, 20, 21, 26, 50, 100, 200]:
        data[f"ema_{period}"] = close.ewm(
            span=period,
            adjust=False,
        ).mean()

    for period in [20, 50, 200]:
        data[f"sma_{period}"] = close.rolling(period).mean()

    data["rsi_7"] = calculate_rsi(close, 7)
    data["rsi_14"] = calculate_rsi(close, 14)
    data["rsi_21"] = calculate_rsi(close, 21)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(
        span=9,
        adjust=False,
    ).mean()

    data["macd_hist"] = data["macd"] - data["macd_signal"]

    data["atr"] = calculate_atr(data)

    (
        data["plus_di"],
        data["minus_di"],
        data["adx"],
    ) = calculate_adx(data)

    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std(ddof=0)

    data["bb_middle"] = middle
    data["bb_upper"] = middle + 2 * deviation
    data["bb_lower"] = middle - 2 * deviation

    data["bb_width"] = (
        (data["bb_upper"] - data["bb_lower"])
        / middle.replace(0, np.nan)
    )

    lowest = low.rolling(14).min()
    highest = high.rolling(14).max()
    denominator = (highest - lowest).replace(0, np.nan)

    data["stoch_k"] = 100 * (close - lowest) / denominator
    data["stoch_d"] = data["stoch_k"].rolling(3).mean()

    typical = (high + low + close) / 3
    typical_mean = typical.rolling(20).mean()

    mean_deviation = typical.rolling(20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))),
        raw=True,
    )

    data["cci"] = (
        (typical - typical_mean)
        / (0.015 * mean_deviation.replace(0, np.nan))
    )

    highest14 = high.rolling(14).max()
    lowest14 = low.rolling(14).min()

    data["williams_r"] = (
        -100 * (highest14 - close)
        / (highest14 - lowest14).replace(0, np.nan)
    )

    data["roc"] = close.pct_change(10) * 100
    data["momentum"] = close - close.shift(10)

    # Donchian usa las velas anteriores, sin incluir la actual.
    data["donchian_high"] = high.rolling(20).max().shift(1)
    data["donchian_low"] = low.rolling(20).min().shift(1)

    data["zscore"] = (
        (close - close.rolling(30).mean())
        / close.rolling(30).std(ddof=0).replace(0, np.nan)
    )

    data["volatility"] = close.pct_change().rolling(20).std()

    data["efficiency"] = (
        (close - close.shift(10)).abs()
        / close.diff().abs().rolling(10).sum().replace(0, np.nan)
    )

    data["regression_slope"] = close.rolling(20).apply(
        lambda x: np.polyfit(np.arange(len(x)), x, 1)[0],
        raw=True,
    )

    # Heikin Ashi.
    data["heikin_close"] = (
        data["open"] + high + low + close
    ) / 4

    data["heikin_open"] = (
        data["open"].shift(1) + close.shift(1)
    ) / 2

    data["heikin_open"] = data["heikin_open"].fillna(
        (data["open"] + close) / 2
    )

    # Ichimoku simplificado.
    data["tenkan"] = (
        high.rolling(9).max() + low.rolling(9).min()
    ) / 2

    data["kijun"] = (
        high.rolling(26).max() + low.rolling(26).min()
    ) / 2

    data["senkou_a"] = (
        data["tenkan"] + data["kijun"]
    ) / 2

    data["senkou_b"] = (
        high.rolling(52).max() + low.rolling(52).min()
    ) / 2

    return data.replace([np.inf, -np.inf], np.nan)


# ============================================================
# PRICE ACTION
# ============================================================

def candle_patterns(df):
    current = df.iloc[-1]
    previous = df.iloc[-2]

    body = abs(current["close"] - current["open"])
    candle_range = max(current["high"] - current["low"], 1e-12)

    upper_wick = current["high"] - max(
        current["open"],
        current["close"],
    )

    lower_wick = min(
        current["open"],
        current["close"],
    ) - current["low"]

    return {
        "bullish_engulfing": (
            previous["close"] < previous["open"]
            and current["close"] > current["open"]
            and current["open"] <= previous["close"]
            and current["close"] >= previous["open"]
        ),
        "bearish_engulfing": (
            previous["close"] > previous["open"]
            and current["close"] < current["open"]
            and current["open"] >= previous["close"]
            and current["close"] <= previous["open"]
        ),
        "bullish_pin": (
            lower_wick > body * 2
            and lower_wick > upper_wick * 1.5
            and current["close"] > current["open"]
        ),
        "bearish_pin": (
            upper_wick > body * 2
            and upper_wick > lower_wick * 1.5
            and current["close"] < current["open"]
        ),
        "doji": body / candle_range < 0.10,
        "inside_bar": (
            current["high"] < previous["high"]
            and current["low"] > previous["low"]
        ),
        "outside_bar": (
            current["high"] > previous["high"]
            and current["low"] < previous["low"]
        ),
        "bullish_marubozu": (
            current["close"] > current["open"]
            and upper_wick / candle_range < 0.08
            and lower_wick / candle_range < 0.08
        ),
        "bearish_marubozu": (
            current["close"] < current["open"]
            and upper_wick / candle_range < 0.08
            and lower_wick / candle_range < 0.08
        ),
    }


# ============================================================
# ESTRUCTURA Y LIQUIDEZ INFERIDA
# ============================================================

def analyze_structure(df):
    high = df["high"]
    low = df["low"]
    current = df.iloc[-1]

    previous_high = high.iloc[-21:-1].max()
    previous_low = low.iloc[-21:-1].min()

    atr = safe_float(current["atr"])

    if atr <= 0:
        atr = max(
            safe_float(current["high"] - current["low"]),
            1e-8,
        )

    recent_high = high.tail(50).max()
    recent_low = low.tail(50).min()
    midpoint = (recent_high + recent_low) / 2

    return {
        "bos_bullish": current["close"] > previous_high,
        "bos_bearish": current["close"] < previous_low,
        "sweep_high": (
            current["high"] > previous_high
            and current["close"] < previous_high
        ),
        "sweep_low": (
            current["low"] < previous_low
            and current["close"] > previous_low
        ),
        "bullish_fvg": (
            df["low"].iloc[-1] > df["high"].iloc[-3]
        ),
        "bearish_fvg": (
            df["high"].iloc[-1] < df["low"].iloc[-3]
        ),
        "premium": current["close"] > midpoint,
        "discount": current["close"] < midpoint,
        "support": safe_float(recent_low),
        "resistance": safe_float(recent_high),
    }


# ============================================================
# REGIMEN
# ============================================================

def detect_regime(df):
    row = df.iloc[-1]

    adx = safe_float(row["adx"])
    atr = safe_float(row["atr"])
    close = safe_float(row["close"])
    efficiency = safe_float(row["efficiency"])
    volatility = safe_float(row["volatility"])

    if close <= 0 or atr <= 0:
        return "DATOS INSUFICIENTES"

    if adx >= 25 and efficiency >= 0.25:
        if row["ema_20"] > row["ema_50"]:
            return "TENDENCIA ALCISTA"
        if row["ema_20"] < row["ema_50"]:
            return "TENDENCIA BAJISTA"

    if adx < 18 and atr / close < 0.0015:
        return "RANGO / BAJA VOLATILIDAD"

    if adx < 18:
        return "LATERAL"

    if volatility > 0.002:
        return "VOLATILIDAD ELEVADA"

    return "TRANSICION / MIXTO"


# ============================================================
# PUNTUACION DE FAMILIAS
# ============================================================

def score_trend(df):
    row = df.iloc[-1]
    score = 0

    pairs = [
        ("ema_9", "ema_20"),
        ("ema_20", "ema_50"),
        ("ema_50", "ema_200"),
    ]

    for fast, slow in pairs:
        score += 1 if row[fast] > row[slow] else -1

    score += 1 if row["macd"] > row["macd_signal"] else -1
    score += 1 if row["plus_di"] > row["minus_di"] else -1
    score += 1 if row["tenkan"] > row["kijun"] else -1
    score += 1 if row["heikin_close"] > row["heikin_open"] else -1

    return score / 7


def score_momentum(df):
    row = df.iloc[-1]
    score = 0

    if row["rsi_14"] > 55:
        score += 1
    elif row["rsi_14"] < 45:
        score -= 1

    if row["rsi_7"] > 55:
        score += 1
    elif row["rsi_7"] < 45:
        score -= 1

    score += 1 if row["macd_hist"] > 0 else -1
    score += 1 if row["stoch_k"] > row["stoch_d"] else -1

    if row["cci"] > 50:
        score += 1
    elif row["cci"] < -50:
        score -= 1

    if row["roc"] > 0:
        score += 1
    elif row["roc"] < 0:
        score -= 1

    if row["momentum"] > 0:
        score += 1
    elif row["momentum"] < 0:
        score -= 1

    return score / 7


def score_reversion(df):
    row = df.iloc[-1]
    score = 0

    if row["close"] < row["bb_lower"]:
        score += 1
    elif row["close"] > row["bb_upper"]:
        score -= 1

    if row["rsi_14"] < 30:
        score += 1
    elif row["rsi_14"] > 70:
        score -= 1

    if row["williams_r"] < -80:
        score += 1
    elif row["williams_r"] > -20:
        score -= 1

    if row["zscore"] < -1.5:
        score += 1
    elif row["zscore"] > 1.5:
        score -= 1

    return score / 4


def score_breakout(df):
    row = df.iloc[-1]
    score = 0

    if row["close"] > row["donchian_high"]:
        score += 1
    elif row["close"] < row["donchian_low"]:
        score -= 1

    if row["close"] > row["bb_upper"]:
        score += 1
    elif row["close"] < row["bb_lower"]:
        score -= 1

    score += 1 if row["macd_hist"] > 0 else -1

    median_atr = df["atr"].tail(30).median()

    if row["atr"] > median_atr:
        score += 0.5
    else:
        score -= 0.5

    return score / 3.5


def score_price_action(df):
    patterns = candle_patterns(df)
    score = 0

    if patterns["bullish_engulfing"]:
        score += 2
    if patterns["bearish_engulfing"]:
        score -= 2
    if patterns["bullish_pin"]:
        score += 1
    if patterns["bearish_pin"]:
        score -= 1
    if patterns["bullish_marubozu"]:
        score += 1
    if patterns["bearish_marubozu"]:
        score -= 1

    return score / 4, patterns


def score_structure(df):
    structure = analyze_structure(df)
    score = 0

    if structure["bos_bullish"]:
        score += 2
    if structure["bos_bearish"]:
        score -= 2
    if structure["sweep_low"]:
        score += 1
    if structure["sweep_high"]:
        score -= 1
    if structure["bullish_fvg"]:
        score += 0.5
    if structure["bearish_fvg"]:
        score -= 0.5
    if structure["discount"]:
        score += 0.5
    if structure["premium"]:
        score -= 0.5

    return score / 4, structure


# ============================================================
# MULTITEMPORAL
# ============================================================

def multi_timeframe_score(frames):
    values = []

    for timeframe in ["M15", "M5", "M1"]:
        if timeframe not in frames:
            continue

        df = calculate_indicators(frames[timeframe])
        row = df.iloc[-1]

        direction = 0

        if row["ema_20"] > row["ema_50"]:
            direction += 1
        elif row["ema_20"] < row["ema_50"]:
            direction -= 1

        if row["macd_hist"] > 0:
            direction += 1
        elif row["macd_hist"] < 0:
            direction -= 1

        values.append(direction / 2)

    return float(np.mean(values)) if values else 0.0


# ============================================================
# MOTOR DE ANALISIS ADAPTATIVO
# ============================================================

def analyze_market(frames, selected_timeframe):
    df = calculate_indicators(frames[selected_timeframe])

    if len(df) < MIN_CANDLES:
        raise RuntimeError("Historial insuficiente.")

    row = df.iloc[-1]

    required = [
        row["close"],
        row["ema_20"],
        row["ema_50"],
        row["rsi_14"],
        row["atr"],
        row["macd"],
        row["donchian_high"],
    ]

    if any(pd.isna(value) for value in required):
        raise RuntimeError("Indicadores incompletos.")

    trend = score_trend(df)
    momentum = score_momentum(df)
    reversion = score_reversion(df)
    breakout = score_breakout(df)

    price_action, patterns = score_price_action(df)
    structure_score, structure = score_structure(df)

    mtf = multi_timeframe_score(frames)
    regime = detect_regime(df)

    weights = {
        "trend": 0.18,
        "momentum": 0.14,
        "price_action": 0.16,
        "structure": 0.14,
        "reversion": 0.10,
        "breakout": 0.10,
        "mtf": 0.12,
        "regime": 0.06,
    }

    if "TENDENCIA" in regime:
        weights["trend"] += 0.04
        weights["reversion"] -= 0.04

    if "LATERAL" in regime or "RANGO" in regime:
        weights["reversion"] += 0.04
        weights["breakout"] -= 0.04

    family_scores = {
        "trend": trend,
        "momentum": momentum,
        "price_action": price_action,
        "structure": structure_score,
        "reversion": reversion,
        "breakout": breakout,
        "mtf": mtf,
        "regime": (
            1 if "ALCISTA" in regime
            else -1 if "BAJISTA" in regime
            else 0
        ),
    }

    initial_score = sum(
        family_scores[name] * weights[name]
        for name in weights
    )

    candidates = [
        (
            "TENDENCIA + MOMENTUM",
            trend * 0.55 + momentum * 0.45,
        ),
        (
            "PRICE ACTION + ESTRUCTURA",
            price_action * 0.55 + structure_score * 0.45,
        ),
        (
            "REVERSIÓN + MOMENTUM",
            reversion * 0.55 + momentum * 0.45,
        ),
        (
            "RUPTURA + TENDENCIA",
            breakout * 0.55 + trend * 0.45,
        ),
        (
            "MULTITEMPORAL + TENDENCIA",
            mtf * 0.55 + trend * 0.45,
        ),
        (
            "CONFLUENCIA GLOBAL",
            initial_score,
        ),
    ]

    best_name, best_score = max(
        candidates,
        key=lambda item: abs(item[1]),
    )

    final_score = initial_score * 0.60 + best_score * 0.40

    bullish_evidence = sum(
        max(value, 0)
        for value in family_scores.values()
    )

    bearish_evidence = sum(
        max(-value, 0)
        for value in family_scores.values()
    )

    if final_score >= 0:
        direction = "CALL"
        opposing = bearish_evidence
        supporting = bullish_evidence
    else:
        direction = "PUT"
        opposing = bullish_evidence
        supporting = bearish_evidence

    total = supporting + opposing

    opposition_ratio = (
        opposing / total if total > 0 else 0.5
    )

    final_score *= max(
        0.50,
        1 - opposition_ratio * 0.45,
    )

    if abs(final_score) < 0.000001:
        ema_direction = row["ema_9"] - row["ema_50"]

        if ema_direction > 0:
            direction = "CALL"
        elif ema_direction < 0:
            direction = "PUT"
        else:
            direction = (
                "CALL"
                if row["close"] >= row["open"]
                else "PUT"
            )

    strength = abs(final_score)

    if strength >= 0.45:
        quality = "CONFLUENCIA RELATIVAMENTE ALTA"
    elif strength >= 0.25:
        quality = "CONFLUENCIA MODERADA"
    else:
        quality = "CONFLUENCIA DÉBIL"

    return {
        "direction": direction,
        "score": final_score,
        "quality": quality,
        "regime": regime,
        "strategy": best_name,
        "families": family_scores,
        "patterns": patterns,
        "structure": structure,
        "opposition": opposition_ratio,
        "price": safe_float(row["close"]),
        "atr": safe_float(row["atr"]),
        "rsi": safe_float(row["rsi_14"]),
        "adx": safe_float(row["adx"]),
    }


# ============================================================
# BOTONES TELEGRAM
# ============================================================

def pairs_keyboard(pairs):
    buttons = []
    visible = pairs[:30]

    for index in range(0, len(visible), 2):
        row = []

        for symbol in visible[index:index + 2]:
            row.append(
                InlineKeyboardButton(
                    symbol,
                    callback_data=f"PAIR:{symbol}",
                )
            )

        buttons.append(row)

    return InlineKeyboardMarkup(buttons)


def timeframe_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("M1", callback_data="TF:M1"),
            InlineKeyboardButton("M5", callback_data="TF:M5"),
            InlineKeyboardButton("M10", callback_data="TF:M10"),
        ],
        [
            InlineKeyboardButton(
                "Cancelar",
                callback_data="CANCEL",
            )
        ],
    ])


# ============================================================
# COMANDO START
# ============================================================

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 BOT DE ANÁLISIS FOREX\n\n"
        "Usa /analizar para comenzar.\n\n"
        "Selecciona tu par Forex y después la temporalidad.\n\n"
        "/analizar - Comenzar análisis\n"
        "/cancelar - Cancelar proceso"
    )


# ============================================================
# COMANDO ANALIZAR
# ============================================================

async def analizar(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    try:
        await update.message.reply_text(
            "🔎 Consultando pares Forex disponibles..."
        )

        pairs = await get_forex_pairs()

        USER_STATE[user_id] = {"step": "pair"}

        await update.message.reply_text(
            "Selecciona el par que quieres analizar:",
            reply_markup=pairs_keyboard(pairs),
        )

    except Exception as error:
        logger.exception("Error cargando pares")

        await update.message.reply_text(
            "⚠️ No pude cargar los pares Forex.\n\n"
            f"Detalle: {str(error)[:350]}"
        )


# ============================================================
# CANCELAR
# ============================================================

async def cancelar(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    USER_STATE.pop(user_id, None)

    await update.message.reply_text(
        "Proceso cancelado. Usa /analizar para comenzar."
    )


# ============================================================
# CONSTRUIR INFORME
# ============================================================

def build_signal_message(symbol, timeframe, result):
    direction_emoji = (
        "🟢" if result["direction"] == "CALL" else "🔴"
    )

    family_names = {
        "trend": "Tendencia",
        "momentum": "Momentum",
        "price_action": "Price action",
        "structure": "Estructura",
        "reversion": "Reversión",
        "breakout": "Rupturas",
        "mtf": "Multitemporal",
        "regime": "Régimen",
    }

    family_lines = []

    for name, score in result["families"].items():
        if score > 0.10:
            state = "Alcista"
        elif score < -0.10:
            state = "Bajista"
        else:
            state = "Neutral"

        family_lines.append(
            f"• {family_names[name]}: {state}"
        )

    pattern_names = {
        "bullish_engulfing": "Envolvente alcista",
        "bearish_engulfing": "Envolvente bajista",
        "bullish_pin": "Pin bar alcista",
        "bearish_pin": "Pin bar bajista",
        "doji": "Doji",
        "inside_bar": "Inside bar",
        "outside_bar": "Outside bar",
        "bullish_marubozu": "Marubozu alcista",
        "bearish_marubozu": "Marubozu bajista",
    }

    detected = [
        pattern_names[name]
        for name, value in result["patterns"].items()
        if value
    ]

    pattern_text = (
        ", ".join(detected)
        if detected
        else "Sin patrón destacado"
    )

    structure = result["structure"]

    entry = next_candle_time(timeframe)
    expiry = timeframe_minutes(timeframe)

    return (
        "━━━━━━━━━━━━━━━━━━\n"
        "📊 ANÁLISIS FOREX COMPLETADO\n"
        "━━━━━━━━━━━━━━━━━━\n\n"
        f"💱 Par: {symbol}\n"
        f"⏱ Temporalidad: {timeframe}\n"
        f"{direction_emoji} DIRECCIÓN: {result['direction']}\n\n"
        "🕒 PLAN DE ENTRADA\n"
        f"Próxima vela: {format_time(entry)}\n"
        f"Expiración técnica: {expiry} minuto(s)\n\n"
        "🧭 CONTEXTO DEL MERCADO\n"
        f"Régimen: {result['regime']}\n"
        f"Precio de referencia: {result['price']:.6f}\n"
        f"RSI 14: {result['rsi']:.2f}\n"
        f"ADX: {result['adx']:.2f}\n"
        f"ATR: {result['atr']:.6f}\n\n"
        "🧠 CONFLUENCIAS\n"
        + "\n".join(family_lines)
        + "\n\n"
        "🕯 PRICE ACTION\n"
        f"{pattern_text}\n\n"
        "🏗 ESTRUCTURA Y LIQUIDEZ INFERIDA\n"
        f"• BOS alcista: {'Sí' if structure['bos_bullish'] else 'No'}\n"
        f"• BOS bajista: {'Sí' if structure['bos_bearish'] else 'No'}\n"
        f"• Barrido de mínimos: {'Sí' if structure['sweep_low'] else 'No'}\n"
        f"• Barrido de máximos: {'Sí' if structure['sweep_high'] else 'No'}\n"
        f"• FVG alcista: {'Sí' if structure['bullish_fvg'] else 'No'}\n"
        f"• FVG bajista: {'Sí' if structure['bearish_fvg'] else 'No'}\n\n"
        "🔬 MOTOR ADAPTATIVO\n"
        f"Combinación: {result['strategy']}\n"
        f"Calidad técnica: {result['quality']}\n"
        f"Contradicción opuesta: {result['opposition'] * 100:.1f}%\n\n"
        "⚠️ IMPORTANTE\n"
        "La calidad técnica no es una probabilidad de ganar.\n"
        "Twelve Data puede mostrar precios diferentes a Quotex.\n"
        "Comprueba el precio y la vela en Quotex antes de operar.\n"
        "No hay garantía de resultados."
    )


# ============================================================
# MANEJADOR DE BOTONES
# ============================================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query
    user_id = query.from_user.id

    await query.answer()

    if query.data == "CANCEL":
        USER_STATE.pop(user_id, None)

        await query.edit_message_text(
            "Proceso cancelado. Usa /analizar para comenzar."
        )
        return

    if query.data.startswith("PAIR:"):
        symbol = query.data.split(":", 1)[1]

        # Validar que el par pertenezca a la lista permitida.
        if symbol not in QUOTEX_MAJOR_PAIRS:
            await query.edit_message_text(
                "Par no permitido. Usa /analizar para elegir uno válido."
            )
            return

        state = USER_STATE.get(user_id)

        if not state or state.get("step") != "pair":
            await query.edit_message_text(
                "La selección expiró. Usa /analizar nuevamente."
            )
            return

        USER_STATE[user_id] = {
            "step": "timeframe",
            "symbol": symbol,
        }

        await query.edit_message_text(
            f"Par seleccionado: {symbol}\n\n"
            "Selecciona la temporalidad:",
            reply_markup=timeframe_keyboard(),
        )
        return

    if query.data.startswith("TF:"):
        timeframe = query.data.split(":", 1)[1]

        state = USER_STATE.get(user_id)

        if not state or "symbol" not in state:
            await query.edit_message_text(
                "La selección expiró. Usa /analizar nuevamente."
            )
            return

        symbol = state["symbol"]

        if timeframe == "M10":
            USER_STATE.pop(user_id, None)

            await query.edit_message_text(
                "⚠️ M10 queda conservado en el menú, pero no "
                "está habilitado en esta versión.\n\n"
                "Twelve Data no ofrece velas M10 nativas y "
                "no se utilizará una agregación con historial "
                "insuficiente.\n\n"
                "Usa M1 o M5 con /analizar."
            )
            return

        if timeframe not in ("M1", "M5"):
            await query.edit_message_text(
                "Temporalidad no válida. Usa /analizar."
            )
            return

        lock = get_user_lock(user_id)

        if lock.locked():
            await query.edit_message_text(
                "Ya tienes un análisis en curso."
            )
            return

        async with lock:
            USER_STATE.pop(user_id, None)

            await query.edit_message_text(
                f"⏳ Analizando {symbol} en {timeframe}...\n\n"
                "Consultando velas, tendencia, momentum, "
                "price action, estructura, volatilidad y "
                "confluencias multitemporales."
            )

            try:
                frames = await get_analysis_frames(
                    symbol,
                    timeframe,
                )

                result = analyze_market(
                    frames,
                    timeframe,
                )

                message = build_signal_message(
                    symbol,
                    timeframe,
                    result,
                )

                await query.message.reply_text(message)

            except Exception as error:
                logger.exception(
                    "Error analizando %s en %s",
                    symbol,
                    timeframe,
                )

                await query.message.reply_text(
                    "⚠️ NO SE PUDO COMPLETAR EL ANÁLISIS\n\n"
                    "No se generará una señal con datos inválidos.\n\n"
                    f"Detalle: {str(error)[:400]}\n\n"
                    "Puedes intentarlo nuevamente con /analizar."
                )


# ============================================================
# ERRORES GENERALES
# ============================================================

async def error_handler(update, context):
    logger.error(
        "Error no controlado: %s",
        context.error,
        exc_info=context.error,
    )


# ============================================================
# SERVIDOR HTTP PARA RENDER WEB SERVICE
# ============================================================

class HealthHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        if self.path not in ("/", "/health", "/healthz"):
            self.send_response(404)
            self.end_headers()
            return

        body = b'{"status":"ok","service":"forex-telegram-bot"}'

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))

    server = ThreadingHTTPServer(
        ("0.0.0.0", port),
        HealthHandler,
    )

    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )

    thread.start()

    logger.info(
        "Servidor HTTP activo en 0.0.0.0:%s",
        port,
    )

    return server


# ============================================================
# INICIO
# ============================================================

def main():
    # Abrir primero el puerto que Render necesita.
    http_server = start_health_server()

    application = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CommandHandler("analizar", analizar)
    )

    application.add_handler(
        CommandHandler("cancelar", cancelar)
    )

    application.add_handler(
        CallbackQueryHandler(button_handler)
    )

    application.add_error_handler(error_handler)

    logger.info("Bot Forex iniciado correctamente.")

    try:
        application.run_polling(
            drop_pending_updates=True,
        )
    finally:
        http_server.shutdown()
        http_server.server_close()


if __name__ == "__main__":
    main()
