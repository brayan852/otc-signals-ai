
import os
import asyncio
import logging
from datetime import datetime, timedelta, timezone

import aiohttp
import numpy as np
import pandas as pd

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.ext import (
    Application,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
)

# ============================================================
# 1. CONFIGURACION
# ============================================================

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_API_KEY")

BASE_URL = "https://api.twelvedata.com"
TIMEOUT = aiohttp.ClientTimeout(total=25)

MAX_PAIRS_PER_PAGE = 10
MIN_CANDLES = 100

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)

# Estado temporal por usuario.
USER_PAIRS = {}
USER_SELECTION = {}
USER_LOCKS = {}

# ============================================================
# 2. UTILIDADES
# ============================================================

def get_lock(user_id):
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]


def utc_now():
    return datetime.now(timezone.utc)


def interval_minutes(timeframe):
    return {
        "M1": 1,
        "M5": 5,
        "M10": 10,
        "M15": 15,
        "M30": 30,
    }[timeframe]


def next_candle_time(timeframe):
    minutes = interval_minutes(timeframe)
    now = utc_now()

    minute = (now.minute // minutes) * minutes
    candle_start = now.replace(
        minute=minute,
        second=0,
        microsecond=0,
    )

    if candle_start <= now:
        candle_start += timedelta(minutes=minutes)

    return candle_start


def format_time(value):
    return value.strftime("%H:%M:%S UTC")


def safe_float(value, default=0.0):
    try:
        result = float(value)
        if np.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass
    return default


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


def normalize_symbol(symbol):
    return str(symbol).replace("_", "/").upper().strip()


# ============================================================
# 3. CONEXION CON TWELVE DATA
# ============================================================

async def api_get(session, endpoint, params):
    params["apikey"] = TWELVE_DATA_KEY

    async with session.get(
        f"{BASE_URL}/{endpoint}",
        params=params,
    ) as response:

        data = await response.json(content_type=None)

        if response.status != 200:
            raise RuntimeError(
                f"Error HTTP de Twelve Data: {response.status}"
            )

        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(
                data.get("message", "Error de Twelve Data")
            )

        if isinstance(data, dict) and data.get("code"):
            raise RuntimeError(
                data.get("message", "Error de API")
            )

        return data


async def get_forex_pairs(session):
    data = await api_get(
        session,
        "forex_pairs",
        {},
    )

    rows = data.get("data", [])

    pairs = []

    for item in rows:
        symbol = item.get("symbol")

        if not symbol:
            base = item.get("currency_base")
            quote = item.get("currency_quote")

            if base and quote:
                symbol = f"{base}/{quote}"

        if symbol:
            pairs.append(normalize_symbol(symbol))

    return sorted(set(pairs))


async def get_candles(session, symbol, interval, outputsize=500):
    data = await api_get(
        session,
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
            data.get("message", "No llegaron velas del mercado.")
        )

    df = pd.DataFrame(values)

    required = ["datetime", "open", "high", "low", "close"]

    for column in required:
        if column not in df.columns:
            raise RuntimeError(
                f"Falta la columna {column} en los datos."
            )

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce",
    )

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(
            df["volume"],
            errors="coerce",
        )
    else:
        df["volume"] = 0.0

    df = df.dropna(
        subset=["datetime", "open", "high", "low", "close"]
    )

    df = df.sort_values("datetime")
    df = df.drop_duplicates("datetime")
    df = df.set_index("datetime")

    # Solo se utilizan velas completamente cerradas.
    now = pd.Timestamp.now(tz="UTC")
    duration = pd.Timedelta(minutes=int(interval.replace("min", "")))

    df = df[df.index + duration <= now]

    if len(df) < MIN_CANDLES:
        raise RuntimeError(
            f"Datos insuficientes: llegaron {len(df)} velas cerradas."
        )

    return df


# ============================================================
# 4. AGREGACION DE TEMPORALIDADES
# ============================================================

def resample_candles(df, minutes):
    rule = f"{minutes}min"

    result = df.resample(
        rule,
        label="left",
        closed="left",
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })

    result = result.dropna(
        subset=["open", "high", "low", "close"]
    )

    now = pd.Timestamp.now(tz="UTC")
    duration = pd.Timedelta(minutes=minutes)

    result = result[result.index + duration <= now]

    return result


# ============================================================
# 5. INDICADORES TECNICOS
# ============================================================

def calculate_indicators(df):
    d = df.copy()

    close = d["close"]
    high = d["high"]
    low = d["low"]
    open_price = d["open"]

    # Medias moviles.
    for period in [5, 9, 12, 20, 21, 26, 50, 100, 200]:
        d[f"ema{period}"] = close.ewm(
            span=period,
            adjust=False,
        ).mean()

    d["sma20"] = close.rolling(20).mean()
    d["sma50"] = close.rolling(50).mean()
    d["sma200"] = close.rolling(200).mean()

    # MACD.
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(
        span=9,
        adjust=False,
    ).mean()

    d["macd_hist"] = d["macd"] - d["macd_signal"]

    # RSI.
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))

    # RSI corto y largo.
    for period in [7, 21]:
        g = delta.clip(lower=0).ewm(
            alpha=1 / period,
            adjust=False,
        ).mean()

        l = (-delta.clip(upper=0)).ewm(
            alpha=1 / period,
            adjust=False,
        ).mean()

        r = g / l.replace(0, np.nan)
        d[f"rsi{period}"] = 100 - (100 / (1 + r))

    # Bollinger Bands.
    d["bb_mid"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()

    d["bb_upper"] = d["bb_mid"] + 2 * bb_std
    d["bb_lower"] = d["bb_mid"] - 2 * bb_std

    d["bb_width"] = (
        (d["bb_upper"] - d["bb_lower"])
        / d["bb_mid"].replace(0, np.nan)
    )

    # ATR.
    previous_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    d["tr"] = tr
    d["atr"] = tr.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    # ADX y DI.
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0),
        0.0,
    )

    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0),
        0.0,
    )

    atr_safe = d["atr"].replace(0, np.nan)

    d["plus_di"] = (
        100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean()
        / atr_safe
    )

    d["minus_di"] = (
        100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean()
        / atr_safe
    )

    dx = (
        100
        * (d["plus_di"] - d["minus_di"]).abs()
        / (d["plus_di"] + d["minus_di"]).replace(0, np.nan)
    )

    d["adx"] = dx.ewm(
        alpha=1 / 14,
        adjust=False,
    ).mean()

    # Estocastico.
    lowest = low.rolling(14).min()
    highest = high.rolling(14).max()

    d["stoch_k"] = (
        100 * (close - lowest)
        / (highest - lowest).replace(0, np.nan)
    )

    d["stoch_d"] = d["stoch_k"].rolling(3).mean()

    # CCI.
    typical = (high + low + close) / 3
    typical_mean = typical.rolling(20).mean()

    mean_deviation = typical.rolling(20).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))),
        raw=True,
    )

    d["cci"] = (
        (typical - typical_mean)
        / (0.015 * mean_deviation.replace(0, np.nan))
    )

    # Williams %R.
    d["williams"] = (
        -100
        * (highest - close)
        / (highest - lowest).replace(0, np.nan)
    )

    # ROC y Momentum.
    d["roc"] = close.pct_change(10) * 100
    d["momentum"] = close - close.shift(10)

    # TSI.
    double_smoothed = (
        delta.ewm(span=25, adjust=False).mean()
        .ewm(span=13, adjust=False).mean()
    )

    abs_smoothed = (
        delta.abs().ewm(span=25, adjust=False).mean()
        .ewm(span=13, adjust=False).mean()
    )

    d["tsi"] = (
        100 * double_smoothed
        / abs_smoothed.replace(0, np.nan)
    )

    # Donchian.
    d["donchian_high"] = high.rolling(20).max()
    d["donchian_low"] = low.rolling(20).min()

    # Keltner.
    d["keltner_mid"] = close.ewm(
        span=20,
        adjust=False,
    ).mean()

    d["keltner_upper"] = (
        d["keltner_mid"] + 2 * d["atr"]
    )

    d["keltner_lower"] = (
        d["keltner_mid"] - 2 * d["atr"]
    )

    # VWAP aproximado: Forex no siempre entrega volumen real.
    typical_price = (high + low + close) / 3
    volume = d["volume"].replace(0, np.nan)

    d["vwap"] = (
        (typical_price * volume).rolling(50).sum()
        / volume.rolling(50).sum()
    )

    # Parabolic SAR simplificado.
    # Se usa como referencia de tendencia, no como SAR institucional.
    d["sar"] = np.where(
        close >= close.shift(1),
        low.rolling(5).min(),
        high.rolling(5).max(),
    )

    # Ichimoku.
    tenkan = (
        high.rolling(9).max()
        + low.rolling(9).min()
    ) / 2

    kijun = (
        high.rolling(26).max()
        + low.rolling(26).min()
    ) / 2

    d["ichimoku_tenkan"] = tenkan
    d["ichimoku_kijun"] = kijun

    d["ichimoku_a"] = (tenkan + kijun) / 2

    d["ichimoku_b"] = (
        high.rolling(52).max()
        + low.rolling(52).min()
    ) / 2

    # Heikin Ashi.
    d["ha_close"] = (
        open_price + high + low + close
    ) / 4

    ha_open = pd.Series(index=d.index, dtype=float)

    ha_open.iloc[0] = (
        open_price.iloc[0] + close.iloc[0]
    ) / 2

    for i in range(1, len(d)):
        ha_open.iloc[i] = (
            ha_open.iloc[i - 1] + d["ha_close"].iloc[i - 1]
        ) / 2

    d["ha_open"] = ha_open

    # Estadistica.
    returns = close.pct_change()

    d["volatility"] = returns.rolling(20).std()
    d["zscore"] = (
        close - close.rolling(20).mean()
    ) / close.rolling(20).std().replace(0, np.nan)

    d["regression_slope"] = close.rolling(20).apply(
        lambda x: np.polyfit(np.arange(len(x)), x, 1)[0],
        raw=True,
    )

    d["autocorrelation"] = returns.rolling(30).apply(
        lambda x: pd.Series(x).autocorr(lag=1),
        raw=True,
    )

    # Eficiencia direccional.
    movement = close.diff().abs().rolling(20).sum()

    d["efficiency"] = (
        (close - close.shift(20)).abs()
        / movement.replace(0, np.nan)
    )

    return d.replace([np.inf, -np.inf], np.nan)


# ============================================================
# 6. PATRONES DE VELAS Y PRICE ACTION
# ============================================================

def candle_analysis(df):
    last = df.iloc[-1]
    previous = df.iloc[-2]

    body = abs(last["close"] - last["open"])
    candle_range = max(last["high"] - last["low"], 1e-12)

    upper_wick = (
        last["high"] - max(last["open"], last["close"])
    )

    lower_wick = (
        min(last["open"], last["close"]) - last["low"]
    )

    body_ratio = body / candle_range
    upper_ratio = upper_wick / candle_range
    lower_ratio = lower_wick / candle_range

    score = 0.0
    patterns = []

    bullish = last["close"] > last["open"]
    bearish = last["close"] < last["open"]

    previous_bearish = previous["close"] < previous["open"]
    previous_bullish = previous["close"] > previous["open"]

    # Envolvente alcista.
    if (
        bullish
        and previous_bearish
        and last["close"] >= previous["open"]
        and last["open"] <= previous["close"]
    ):
        score += 0.8
        patterns.append("Envolvente alcista")

    # Envolvente bajista.
    if (
        bearish
        and previous_bullish
        and last["open"] >= previous["close"]
        and last["close"] <= previous["open"]
    ):
        score -= 0.8
        patterns.append("Envolvente bajista")

    # Pin bar y martillo.
    if lower_ratio > 0.60 and body_ratio < 0.35:
        score += 0.65
        patterns.append("Rechazo inferior / martillo")

    if upper_ratio > 0.60 and body_ratio < 0.35:
        score -= 0.65
        patterns.append("Rechazo superior / estrella fugaz")

    # Doji.
    if body_ratio < 0.10:
        patterns.append("Doji: indecision")

    # Marubozu aproximado.
    if body_ratio > 0.85:
        if bullish:
            score += 0.55
            patterns.append("Marubozu alcista")
        elif bearish:
            score -= 0.55
            patterns.append("Marubozu bajista")

    # Inside bar.
    if (
        last["high"] < previous["high"]
        and last["low"] > previous["low"]
    ):
        patterns.append("Inside bar")

    # Outside bar.
    if (
        last["high"] > previous["high"]
        and last["low"] < previous["low"]
    ):
        patterns.append("Outside bar")

    return clamp(score), patterns


# ============================================================
# 7. ESTRUCTURA, LIQUIDEZ Y NIVELES
# ============================================================

def structure_analysis(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    last = df.iloc[-1]

    recent_high = high.iloc[-31:-1].max()
    recent_low = low.iloc[-31:-1].min()

    score = 0.0
    notes = []

    if last["close"] > recent_high:
        score += 0.8
        notes.append("Ruptura de maximo reciente / BOS alcista")

    elif last["close"] < recent_low:
        score -= 0.8
        notes.append("Ruptura de minimo reciente / BOS bajista")

    # Barrido de liquidez.
    if last["high"] > recent_high and last["close"] < recent_high:
        score -= 0.7
        notes.append("Posible barrido de liquidez superior")

    if last["low"] < recent_low and last["close"] > recent_low:
        score += 0.7
        notes.append("Posible barrido de liquidez inferior")

    # Equal highs y equal lows aproximados.
    tolerance = max(
        safe_float(last["atr"]) * 0.15,
        abs(safe_float(last["close"])) * 0.00001,
    )

    highs = high.iloc[-30:-1]
    lows = low.iloc[-30:-1]

    if (abs(highs - recent_high) <= tolerance).sum() >= 2:
        notes.append("Posibles equal highs")

    if (abs(lows - recent_low) <= tolerance).sum() >= 2:
        notes.append("Posibles equal lows")

    # Zonas de oferta y demanda aproximadas.
    if last["close"] <= recent_low + tolerance * 3:
        notes.append("Precio cerca de zona de demanda")

    if last["close"] >= recent_high - tolerance * 3:
        notes.append("Precio cerca de zona de oferta")

    # CHOCH aproximado.
    if (
        close.iloc[-2] < close.iloc[-10]
        and last["close"] > close.iloc[-5]
    ):
        notes.append("Posible cambio de caracter alcista")

    elif (
        close.iloc[-2] > close.iloc[-10]
        and last["close"] < close.iloc[-5]
    ):
        notes.append("Posible cambio de caracter bajista")

    # FVG de tres velas.
    if len(df) >= 3:
        if df["low"].iloc[-1] > df["high"].iloc[-3]:
            notes.append("Posible FVG alcista")

        if df["high"].iloc[-1] < df["low"].iloc[-3]:
            notes.append("Posible FVG bajista")

    # Fibonacci del ultimo movimiento.
    swing_high = high.iloc[-50:].max()
    swing_low = low.iloc[-50:].min()
    distance = swing_high - swing_low

    if distance > 0:
        fib_382 = swing_high - distance * 0.382
        fib_500 = swing_high - distance * 0.500
        fib_618 = swing_high - distance * 0.618

        if min(
            abs(last["close"] - fib_382),
            abs(last["close"] - fib_500),
            abs(last["close"] - fib_618),
        ) < safe_float(last["atr"]) * 0.25:
            notes.append("Precio cerca de retroceso Fibonacci")

    return clamp(score), notes


# ============================================================
# 8. REGIMEN DE MERCADO
# ============================================================

def detect_regime(df):
    last = df.iloc[-1]

    adx = safe_float(last["adx"])
    atr = safe_float(last["atr"])
    close = safe_float(last["close"])
    efficiency = safe_float(last["efficiency"])
    volatility = safe_float(last["volatility"])

    atr_percent = atr / close if close else 0

    if not np.isfinite(adx) or not np.isfinite(atr):
        return "Transicion / datos incompletos"

    if atr_percent > 0.004:
        volatility_state = "Volatilidad alta"
    else:
        volatility_state = "Volatilidad normal o baja"

    if adx >= 25 and efficiency > 0.30:
        direction = (
            "Tendencia alcista"
            if last["ema20"] > last["ema50"]
            else "Tendencia bajista"
        )

        return f"{direction}; {volatility_state}"

    if adx < 18 and efficiency < 0.25:
        return f"Mercado lateral; {volatility_state}"

    if volatility > 0.002:
        return f"Regimen de transicion; {volatility_state}"

    return f"Regimen mixto; {volatility_state}"


# ============================================================
# 9. PUNTUACION POR FAMILIAS
# ============================================================

def trend_score(df):
    x = df.iloc[-1]

    score = 0.0

    if x["ema9"] > x["ema20"]:
        score += 0.25
    else:
        score -= 0.25

    if x["ema20"] > x["ema50"]:
        score += 0.30
    else:
        score -= 0.30

    if x["ema50"] > x["ema200"]:
        score += 0.25
    else:
        score -= 0.25

    if x["macd"] > x["macd_signal"]:
        score += 0.25
    else:
        score -= 0.25

    if x["plus_di"] > x["minus_di"]:
        score += 0.20
    else:
        score -= 0.20

    if x["close"] > x["ichimoku_kijun"]:
        score += 0.15
    else:
        score -= 0.15

    return clamp(score)


def momentum_score(df):
    x = df.iloc[-1]

    score = 0.0

    if x["rsi"] > 55:
        score += 0.35
    elif x["rsi"] < 45:
        score -= 0.35

    if x["macd_hist"] > 0:
        score += 0.30
    elif x["macd_hist"] < 0:
        score -= 0.30

    if x["stoch_k"] > x["stoch_d"]:
        score += 0.20
    else:
        score -= 0.20

    if x["tsi"] > 0:
        score += 0.20
    elif x["tsi"] < 0:
        score -= 0.20

    if x["roc"] > 0:
        score += 0.15
    elif x["roc"] < 0:
        score -= 0.15

    return clamp(score)


def reversion_score(df):
    x = df.iloc[-1]

    score = 0.0

    if x["rsi"] < 30:
        score += 0.65
    elif x["rsi"] > 70:
        score -= 0.65

    if x["williams"] < -80:
        score += 0.35
    elif x["williams"] > -20:
        score -= 0.35

    if x["cci"] < -100:
        score += 0.25
    elif x["cci"] > 100:
        score -= 0.25

    if x["close"] < x["bb_lower"]:
        score += 0.50
    elif x["close"] > x["bb_upper"]:
        score -= 0.50

    return clamp(score)


def breakout_score(df):
    x = df.iloc[-1]
    previous = df.iloc[-2]

    score = 0.0

    if x["close"] > previous["high"]:
        score += 0.35

    if x["close"] < previous["low"]:
        score -= 0.35

    if x["close"] > x["donchian_high"]:
        score += 0.65

    if x["close"] < x["donchian_low"]:
        score -= 0.65

    if x["atr"] > df["atr"].rolling(30).mean().iloc[-1]:
        score *= 1.15

    return clamp(score)


def statistical_score(df):
    x = df.iloc[-1]

    score = 0.0

    slope = safe_float(x["regression_slope"])
    close = safe_float(x["close"])

    if close:
        normalized_slope = slope / close * 10000
        score += clamp(normalized_slope / 2)

    zscore = safe_float(x["zscore"])

    if zscore > 1.5:
        score += 0.25
    elif zscore < -1.5:
        score -= 0.25

    if safe_float(x["efficiency"]) > 0.35:
        if x["close"] > x["ema20"]:
            score += 0.20
        else:
            score -= 0.20

    return clamp(score)


def multi_timeframe_score(scores):
    weights = {
        "M30": 0.30,
        "M15": 0.25,
        "M5": 0.25,
        "M1": 0.20,
    }

    total = 0.0
    weight_total = 0.0

    for timeframe, weight in weights.items():
        if timeframe in scores:
            total += scores[timeframe] * weight
            weight_total += weight

    if weight_total == 0:
        return 0.0

    return clamp(total / weight_total)


# ============================================================
# 10. ANALISIS COMPLETO
# ============================================================

def analyze_market(frames, selected_timeframe):
    main = frames[selected_timeframe]

    last = main.iloc[-1]

    regime = detect_regime(main)

    trend = trend_score(main)
    momentum = momentum_score(main)
    reversion = reversion_score(main)
    breakout = breakout_score(main)
    statistics = statistical_score(main)

    price_action, patterns = candle_analysis(main)
    structure, structure_notes = structure_analysis(main)

    timeframe_scores = {}

    for tf in ["M1", "M5", "M15", "M30"]:
        if tf in frames:
            timeframe_scores[tf] = trend_score(frames[tf])

    mtf = multi_timeframe_score(timeframe_scores)

    # Pesos iniciales del diseño.
    # No son pesos optimizados mediante backtesting.
    weights = {
        "trend": 0.18,
        "momentum": 0.14,
        "price_action": 0.16,
        "structure": 0.14,
        "reversion": 0.10,
        "breakout": 0.10,
        "mtf": 0.12,
        "statistics": 0.06,
    }

    scores = {
        "trend": trend,
        "momentum": momentum,
        "price_action": price_action,
        "structure": structure,
        "reversion": reversion,
        "breakout": breakout,
        "mtf": mtf,
        "statistics": statistics,
    }

    # Ajuste por regimen.
    if "lateral" in regime.lower():
        weights["reversion"] += 0.06
        weights["trend"] -= 0.03
        weights["breakout"] -= 0.03

    elif "tendencia" in regime.lower():
        weights["trend"] += 0.05
        weights["momentum"] += 0.03
        weights["reversion"] -= 0.04
        weights["breakout"] -= 0.04

    # Normalizacion.
    total_weight = sum(weights.values())

    for key in weights:
        weights[key] /= total_weight

    initial_score = sum(
        scores[key] * weights[key]
        for key in scores
    )

    # Estrategia libre adaptativa:
    # se prueban combinaciones alternativas cuando hay poca claridad.
    adaptive_candidates = [
        initial_score,
        0.45 * trend + 0.30 * mtf + 0.25 * momentum,
        0.40 * price_action + 0.35 * structure + 0.25 * momentum,
        0.45 * reversion + 0.30 * price_action + 0.25 * statistics,
        0.40 * breakout + 0.35 * trend + 0.25 * momentum,
        0.50 * mtf + 0.30 * structure + 0.20 * trend,
    ]

    # Se compara la direccion y se penalizan desacuerdos.
    positive = sum(1 for x in adaptive_candidates if x > 0.10)
    negative = sum(1 for x in adaptive_candidates if x < -0.10)

    adaptive_score = float(np.median(adaptive_candidates))

    # Analisis contrario: buscar señales opuestas.
    opposite_evidence = (
        abs(min(0, trend))
        + abs(min(0, momentum))
        + abs(min(0, price_action))
        + abs(min(0, structure))
        if adaptive_score > 0
        else (
            max(0, trend)
            + max(0, momentum)
            + max(0, price_action)
            + max(0, structure)
        )
    )

    agreement = max(positive, negative) / len(adaptive_candidates)

    # No se afirma que esto sea una probabilidad de ganar.
    technical_quality = (
        abs(adaptive_score) * 65
        + agreement * 25
        - min(opposite_evidence, 2) * 5
    )

    technical_quality = max(
        1,
        min(95, round(technical_quality)),
    )

    # Siempre se entrega la direccion mejor respaldada
    # cuando los datos son validos.
    direction = "CALL" if adaptive_score >= 0 else "PUT"

    confirmations = []

    for name, value in scores.items():
        if direction == "CALL" and value > 0.15:
            confirmations.append(name)

        elif direction == "PUT" and value < -0.15:
            confirmations.append(name)

    contradictions = []

    for name, value in scores.items():
        if direction == "CALL" and value < -0.15:
            contradictions.append(name)

        elif direction == "PUT" and value > 0.15:
            contradictions.append(name)

    # Soportes y resistencias aproximados.
    support = main["low"].iloc[-30:].min()
    resistance = main["high"].iloc[-30:].max()

    # Distancia normalizada por ATR.
    atr = safe_float(last["atr"])
    price = safe_float(last["close"])

    if atr > 0:
        support_distance = (price - support) / atr
        resistance_distance = (resistance - price) / atr
    else:
        support_distance = 0
        resistance_distance = 0

    return {
        "direction": direction,
        "score": adaptive_score,
        "quality": technical_quality,
        "regime": regime,
        "confirmations": confirmations,
        "contradictions": contradictions,
        "patterns": patterns,
        "structure_notes": structure_notes,
        "support": support,
        "resistance": resistance,
        "support_distance": support_distance,
        "resistance_distance": resistance_distance,
        "rsi": safe_float(last["rsi"]),
        "adx": safe_float(last["adx"]),
        "atr": atr,
        "price": price,
        "adaptive_candidates": adaptive_candidates,
        "opposite_evidence": opposite_evidence,
        "timeframe_scores": timeframe_scores,
    }


# ============================================================
# 11. OBTENER MARCOS TEMPORALES
# ============================================================

async def get_analysis_frames(session, symbol, selected_timeframe):
    # Se consultan M1, M5 y M15.
    # M10 y M30 se construyen agregando velas M1 o M5.
    tasks = [
        get_candles(session, symbol, "1min", 500),
        get_candles(session, symbol, "5min", 500),
        get_candles(session, symbol, "15min", 300),
    ]

    results = await asyncio.gather(
        *tasks,
        return_exceptions=True,
    )

    m1, m5, m15 = results

    frames = {}

    if not isinstance(m1, Exception):
        frames["M1"] = calculate_indicators(m1)
        frames["M10"] = calculate_indicators(
            resample_candles(m1, 10)
        )

    if not isinstance(m5, Exception):
        frames["M5"] = calculate_indicators(m5)
        frames["M30"] = calculate_indicators(
            resample_candles(m5, 30)
        )

    if not isinstance(m15, Exception):
        frames["M15"] = calculate_indicators(m15)

    if selected_timeframe not in frames:
        raise RuntimeError(
            f"No se pudieron obtener suficientes datos para {selected_timeframe}."
        )

    for tf in list(frames):
        if len(frames[tf]) < MIN_CANDLES:
            if tf == selected_timeframe:
                raise RuntimeError(
                    f"No hay suficientes velas cerradas para {tf}."
                )
            del frames[tf]

    return frames


# ============================================================
# 12. MENSAJE DE RESULTADO
# ============================================================

def build_signal_message(symbol, timeframe, result):
    direction = result["direction"]

    entry = next_candle_time(timeframe)
    expiry = entry + timedelta(
        minutes=interval_minutes(timeframe)
    )

    confirmations = (
        ", ".join(result["confirmations"])
        if result["confirmations"]
        else "Confirmaciones tecnicas limitadas"
    )

    contradictions = (
        ", ".join(result["contradictions"])
        if result["contradictions"]
        else "No se detectaron contradicciones fuertes"
    )

    patterns = (
        ", ".join(result["patterns"])
        if result["patterns"]
        else "Sin patron de vela destacado"
    )

    structure = (
        "; ".join(result["structure_notes"])
        if result["structure_notes"]
        else "Sin evento estructural destacado"
    )

    timeframe_context = "\n".join(
        f"• {tf}: {value:+.2f}"
        for tf, value in result["timeframe_scores"].items()
    )

    if result["quality"] >= 75:
        quality_label = "Confluencia tecnica alta"
    elif result["quality"] >= 55:
        quality_label = "Confluencia tecnica moderada"
    else:
        quality_label = "Confluencia tecnica baja"

    return (
        f"📊 ANALISIS FOREX\n\n"
        f"Par: {symbol}\n"
        f"Temporalidad: {timeframe}\n"
        f"Precio de referencia: {result['price']}\n\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"📣 DIRECCION: {direction}\n"
        f"━━━━━━━━━━━━━━━━━━\n\n"
        f"🕒 Entrada estimada: {format_time(entry)}\n"
        f"⏳ Vencimiento estimado: {format_time(expiry)}\n\n"
        f"📈 Calidad tecnica: {result['quality']}/95\n"
        f"{quality_label}\n"
        f"⚠️ No representa una probabilidad de acierto.\n\n"
        f"🌐 Regimen: {result['regime']}\n"
        f"RSI: {result['rsi']:.2f}\n"
        f"ADX: {result['adx']:.2f}\n"
        f"ATR: {result['atr']:.6f}\n\n"
        f"✅ Familias a favor:\n{confirmations}\n\n"
        f"🔍 Analisis contrario:\n{contradictions}\n\n"
        f"🕯 Price Action:\n{patterns}\n\n"
        f"🏗 Estructura y liquidez:\n{structure}\n\n"
        f"📍 Soporte aproximado: {result['support']:.6f}\n"
        f"📍 Resistencia aproximada: {result['resistance']:.6f}\n"
        f"Distancia soporte/ATR: {result['support_distance']:.2f}\n"
        f"Distancia resistencia/ATR: {result['resistance_distance']:.2f}\n\n"
        f"🧭 Contexto multitemporal:\n{timeframe_context}\n\n"
        f"🧠 Estrategia libre adaptativa:\n"
        f"Se compararon {len(result['adaptive_candidates'])} combinaciones.\n"
        f"Puntuacion direccional: {result['score']:+.3f}\n"
        f"Evidencia contraria: {result['opposite_evidence']:.2f}\n\n"
        f"⚠️ IMPORTANTE:\n"
        f"Las cotizaciones de Twelve Data pueden diferir de Quotex. "
        f"Comprueba el precio y el horario antes de utilizar la señal. "
        f"Forex implica riesgo y no hay garantia de resultados."
    )


# ============================================================
# 13. INTERFAZ DE TELEGRAM
# ============================================================

def pair_keyboard(pairs, page=0):
    start = page * MAX_PAIRS_PER_PAGE
    end = start + MAX_PAIRS_PER_PAGE

    visible = pairs[start:end]

    keyboard = []

    for i in range(0, len(visible), 2):
        row = []

        for j in range(i, min(i + 2, len(visible))):
            symbol = visible[j]
            index = start + j

            row.append(
                InlineKeyboardButton(
                    symbol,
                    callback_data=f"PAIR:{index}",
                )
            )

        keyboard.append(row)

    navigation = []

    if page > 0:
        navigation.append(
            InlineKeyboardButton(
                "⬅️ Anterior",
                callback_data=f"PAGE:{page - 1}",
            )
        )

    if end < len(pairs):
        navigation.append(
            InlineKeyboardButton(
                "Siguiente ➡️",
                callback_data=f"PAGE:{page + 1}",
            )
        )

    if navigation:
        keyboard.append(navigation)

    return InlineKeyboardMarkup(keyboard)


def timeframe_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("M1", callback_data="TF:M1"),
            InlineKeyboardButton("M5", callback_data="TF:M5"),
            InlineKeyboardButton("M10", callback_data="TF:M10"),
        ],
    ])


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 BOT PERSONAL DE ANALISIS FOREX\n\n"
        "Comandos disponibles:\n"
        "/analizar - Seleccionar par y temporalidad\n"
        "/cancelar - Cancelar la seleccion actual\n\n"
        "El bot analiza datos de Forex de Twelve Data."
    )


async def analyze_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not TWELVE_DATA_KEY or not TELEGRAM_TOKEN:
        await update.message.reply_text(
            "Faltan las variables de entorno del bot."
        )
        return

    await update.message.reply_text(
        "🔎 Consultando los pares Forex disponibles..."
    )

    try:
        async with aiohttp.ClientSession(
            timeout=TIMEOUT
        ) as session:

            pairs = await get_forex_pairs(session)

        if not pairs:
            await update.message.reply_text(
                "No se encontraron pares disponibles en Twelve Data."
            )
            return

        user_id = update.effective_user.id
        USER_PAIRS[user_id] = pairs

        await update.message.reply_text(
            f"Selecciona el par que deseas analizar.\n"
            f"Pares encontrados: {len(pairs)}",
            reply_markup=pair_keyboard(pairs, 0),
        )

    except Exception as error:
        logger.exception("Error al consultar pares")

        await update.message.reply_text(
            f"⚠️ No se pudo consultar la lista de pares:\n{error}"
        )


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    USER_SELECTION.pop(user_id, None)

    await update.message.reply_text(
        "Seleccion cancelada. Puedes comenzar otra vez con /analizar."
    )


# ============================================================
# 14. RESPUESTA A LOS BOTONES
# ============================================================

async def button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    query = update.callback_query
    await query.answer()

    user_id = query.from_user.id
    data = query.data

    if data.startswith("PAGE:"):
        page = int(data.split(":")[1])
        pairs = USER_PAIRS.get(user_id, [])

        if not pairs:
            await query.edit_message_text(
                "La lista ya no esta disponible. Usa /analizar."
            )
            return

        await query.edit_message_reply_markup(
            reply_markup=pair_keyboard(pairs, page)
        )
        return

    if data.startswith("PAIR:"):
        pairs = USER_PAIRS.get(user_id, [])
        index = int(data.split(":")[1])

        if index >= len(pairs):
            await query.edit_message_text(
                "Seleccion no valida. Usa /analizar."
            )
            return

        symbol = pairs[index]

        USER_SELECTION[user_id] = {
            "symbol": symbol,
        }

        await query.edit_message_text(
            f"Par seleccionado: {symbol}\n\n"
            f"Ahora selecciona la temporalidad:",
            reply_markup=timeframe_keyboard(),
        )
        return

    if data.startswith("TF:"):
        selection = USER_SELECTION.get(user_id)

        if not selection:
            await query.edit_message_text(
                "Primero selecciona un par con /analizar."
            )
            return

        timeframe = data.split(":")[1]

        if timeframe not in ["M1", "M5", "M10"]:
            await query.edit_message_text(
                "Temporalidad no valida."
            )
            return

        symbol = selection["symbol"]

        await query.edit_message_text(
            f"🔬 Analizando {symbol} en {timeframe}.\n"
            f"Consultando velas, indicadores y temporalidades...\n"
            f"Por favor espera."
        )

        lock = get_lock(user_id)

        if lock.locked():
            await query.message.reply_text(
                "Ya hay un analisis en curso para este usuario."
            )
            return

        async with lock:
            try:
                async with aiohttp.ClientSession(
                    timeout=TIMEOUT
                ) as session:

                    frames = await get_analysis_frames(
                        session,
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
                logger.exception("Fallo durante el analisis")

                await query.message.reply_text(
                    "⚠️ NO SE PUDO COMPLETAR EL ANALISIS\n\n"
                    f"Motivo: {error}\n\n"
                    "No se ha inventado una señal porque los datos "
                    "no pudieron validarse. Puedes intentarlo otra vez."
                )

            finally:
                USER_SELECTION.pop(user_id, None)


# ============================================================
# 15. INICIO DEL BOT
# ============================================================

def main():
    if not TELEGRAM_TOKEN:
        raise RuntimeError(
            "No existe la variable TELEGRAM_BOT_TOKEN."
        )

    if not TWELVE_DATA_KEY:
        raise RuntimeError(
            "No existe la variable TWELVE_DATA_API_KEY."
        )

    application = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start_command)
    )

    application.add_handler(
        CommandHandler("analizar", analyze_command)
    )

    application.add_handler(
        CommandHandler("cancelar", cancel_command)
    )

    application.add_handler(
        CallbackQueryHandler(button_handler)
    )

    logger.info("Bot Forex iniciado.")

    application.run_polling(
        allowed_updates=Update.ALL_TYPES
    )


if __name__ == "__main__":
    main()
