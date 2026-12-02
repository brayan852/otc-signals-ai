import asyncio
import logging
import math
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import numpy as np
import pandas as pd
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CommandHandler, CallbackQueryHandler, MessageHandler, ContextTypes, filters

# ============================== CONFIG ==============================
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]
API_URL = "https://api.twelvedata.com"
QUOTEX_MAJOR_PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD"]
# M15 es interno para contexto. M10 se conserva deshabilitado y no se ofrece.
TIMEFRAMES = {
    "M1": {"api": "1min", "minutes": 1, "enabled": True},
    "M5": {"api": "5min", "minutes": 5, "enabled": True},
    "M10": {"api": None, "minutes": 10, "enabled": False},
    "M15": {"api": "15min", "minutes": 15, "enabled": True},
}
MIN_CANDLES = 100
MAX_CANDLES = 500
REQUEST_TIMEOUT = 25
PAIR_CACHE, PAIR_CACHE_TIME = [], 0
USER_STATE, USER_LOCKS = {}, {}
HTTP_SERVER = None
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("forex_bot")

# ============================== HELPERS / API ==============================
def utc_now():
    return datetime.now(timezone.utc)

def safe_float(value, default=0.0):
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default

def get_user_lock(user_id):
    if user_id not in USER_LOCKS:
        USER_LOCKS[user_id] = asyncio.Lock()
    return USER_LOCKS[user_id]

def timeframe_minutes(tf):
    return TIMEFRAMES[tf]["minutes"]

def next_candle_time(tf):
    minutes = timeframe_minutes(tf)
    now = utc_now()
    total = now.hour * 60 + now.minute
    nxt = ((total // minutes) + 1) * minutes
    days, nxt = divmod(nxt, 1440)
    result = now.replace(hour=nxt // 60, minute=nxt % 60, second=0, microsecond=0)
    return result + timedelta(days=days)

def format_time(value):
    return value.strftime("%H:%M:%S UTC")

async def api_get(endpoint, params=None):
    p = dict(params or {})
    p["apikey"] = TWELVE_DATA_API_KEY
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(f"{API_URL}/{endpoint}", params=p) as response:
            try:
                data = await response.json(content_type=None)
            except Exception as exc:
                raise RuntimeError("Twelve Data devolviÃ³ una respuesta no vÃ¡lida.") from exc
            if response.status != 200:
                raise RuntimeError(f"Error HTTP Twelve Data: {response.status}")
            if isinstance(data, dict) and (data.get("status") == "error" or data.get("code")):
                raise RuntimeError(data.get("message", "Error de Twelve Data"))
            return data

async def get_forex_pairs(force=False):
    global PAIR_CACHE, PAIR_CACHE_TIME
    now = time.time()
    if PAIR_CACHE and not force and now - PAIR_CACHE_TIME < 1800:
        return PAIR_CACHE.copy()
    data = await api_get("forex_pairs")
    available = {str(x.get("symbol", "")).strip().upper().replace(" ", "") for x in data.get("data", []) if x.get("symbol")}
    pairs = [p for p in QUOTEX_MAJOR_PAIRS if p.upper().replace(" ", "") in available]
    if not pairs:
        raise RuntimeError("Twelve Data no confirmÃ³ ninguno de los siete pares configurados.")
    PAIR_CACHE, PAIR_CACHE_TIME = pairs, now
    logger.info("Pares disponibles: %s", ", ".join(pairs))
    return pairs.copy()

async def get_candles(symbol, interval, outputsize=MAX_CANDLES):
    data = await api_get("time_series", {"symbol": symbol, "interval": interval, "outputsize": outputsize, "timezone": "UTC", "format": "JSON"})
    values = data.get("values")
    if not values:
        raise RuntimeError(f"No llegaron velas para {symbol} en {interval}.")
    df = pd.DataFrame(values)
    required = ["datetime", "open", "high", "low", "close"]
    if any(c not in df.columns for c in required):
        raise RuntimeError("La respuesta de velas estÃ¡ incompleta.")
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=required).sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    mins = {"1min": 1, "5min": 5, "15min": 15}.get(interval)
    if mins:
        # Se excluye la vela cuyo intervalo aÃºn no ha terminado.
        df = df[df.index + pd.Timedelta(minutes=mins) <= utc_now()]
    if len(df) < MIN_CANDLES:
        raise RuntimeError(f"Datos insuficientes: {len(df)} velas; se necesitan {MIN_CANDLES}.")
    if (df[["high", "low", "open", "close"]] <= 0).any().any():
        raise RuntimeError("Se recibieron precios no vÃ¡lidos.")
    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any() or (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise RuntimeError("La serie contiene velas OHLC inconsistentes.")
    return df.tail(outputsize).copy()

async def get_analysis_frames(symbol, selected_tf):
    tasks = {"M1": get_candles(symbol, "1min"), "M5": get_candles(symbol, "5min"), "M15": get_candles(symbol, "15min")}
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    frames = {}
    for tf, result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.warning("No se obtuvo %s de %s: %s", tf, symbol, result)
        else:
            frames[tf] = result
    if selected_tf not in frames:
        raise RuntimeError(f"No hay datos suficientes para {selected_tf}.")
    return frames

async def get_live_twelve_price(symbol):
    """Obtiene una cotizaciÃ³n puntual de Twelve Data, distinta del cierre histÃ³rico."""
    data = await api_get("price", {"symbol": symbol})
    price = safe_float(data.get("price"), 0.0) if isinstance(data, dict) else 0.0
    if price <= 0:
        raise RuntimeError("Twelve Data no devolviÃ³ una cotizaciÃ³n puntual vÃ¡lida.")
    return price

def pip_size(symbol):
    return 0.01 if symbol.endswith("/JPY") else 0.0001

# ============================== INDICATORS ==============================
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)

def calculate_atr(df, period=14):
    prev = df.close.shift(1)
    tr = pd.concat([df.high-df.low, (df.high-prev).abs(), (df.low-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

def calculate_adx(df, period=14):
    up, down = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr = calculate_atr(df, period).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1/period, adjust=False).mean()/atr
    mdi = 100 * minus.ewm(alpha=1/period, adjust=False).mean()/atr
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    return pdi.fillna(0), mdi.fillna(0), adx.fillna(0)

def calculate_indicators(df):
    d = df.copy(); c, h, l = d.close, d.high, d.low
    for n in [5, 9, 12, 20, 21, 26, 50, 100, 200]: d[f"ema_{n}"] = c.ewm(span=n, adjust=False).mean()
    for n in [20, 50, 200]: d[f"sma_{n}"] = c.rolling(n).mean()
    for n in [7, 14, 21]: d[f"rsi_{n}"] = calculate_rsi(c, n)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["macd"] = e12-e26; d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean(); d["macd_hist"] = d.macd-d.macd_signal
    d["atr"] = calculate_atr(d); d["plus_di"], d["minus_di"], d["adx"] = calculate_adx(d)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d["bb_middle"], d["bb_upper"], d["bb_lower"] = mid, mid+2*sd, mid-2*sd
    d["bb_width"] = (d.bb_upper-d.bb_lower)/mid.replace(0, np.nan)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max(); den = (hi14-lo14).replace(0, np.nan)
    d["stoch_k"] = 100*(c-lo14)/den; d["stoch_d"] = d.stoch_k.rolling(3).mean()
    tp = (h+l+c)/3; tpmean = tp.rolling(20).mean()
    md = tp.rolling(20).apply(lambda x: np.mean(np.abs(x-np.mean(x))), raw=True)
    d["cci"] = (tp-tpmean)/(0.015*md.replace(0, np.nan))
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    d["williams_r"] = -100*(hh-c)/(hh-ll).replace(0, np.nan)
    d["roc"] = c.pct_change(10)*100; d["momentum"] = c-c.shift(10)
    d["donchian_high"] = h.rolling(20).max().shift(1); d["donchian_low"] = l.rolling(20).min().shift(1)
    d["keltner_mid"] = c.ewm(span=20, adjust=False).mean(); d["keltner_upper"] = d.keltner_mid+2*d.atr; d["keltner_lower"] = d.keltner_mid-2*d.atr
    d["zscore"] = (c-c.rolling(30).mean())/c.rolling(30).std(ddof=0).replace(0, np.nan)
    d["volatility"] = c.pct_change().rolling(20).std()
    d["efficiency"] = (c-c.shift(10)).abs()/c.diff().abs().rolling(10).sum().replace(0, np.nan)
    d["regression_slope"] = c.rolling(20).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=True)
    d["heikin_close"] = (d.open+h+l+c)/4
    d["heikin_open"] = ((d.open.shift(1)+c.shift(1))/2).fillna((d.open+c)/2)
    d["tenkan"] = (h.rolling(9).max()+l.rolling(9).min())/2
    d["kijun"] = (h.rolling(26).max()+l.rolling(26).min())/2
    d["senkou_a"] = (d.tenkan+d.kijun)/2; d["senkou_b"] = (h.rolling(52).max()+l.rolling(52).min())/2
    # Volumen Forex spot puede no existir/no ser centralizado: no se rellena artificialmente.
    if "volume" in d.columns and d.volume.notna().sum() >= 30:
        d["volume_sma"] = d.volume.rolling(20).mean()
        d["volume_ratio"] = d.volume/d.volume_sma.replace(0, np.nan)
    return d.replace([np.inf, -np.inf], np.nan)

# ============================== PRICE ACTION / STRUCTURE ==============================
def candle_patterns(df):
    a, b = df.iloc[-1], df.iloc[-2]
    body = abs(a.close-a.open); rng = max(a.high-a.low, 1e-12)
    uw = a.high-max(a.open,a.close); lw = min(a.open,a.close)-a.low
    return {
        "bullish_engulfing": b.close < b.open and a.close > a.open and a.open <= b.close and a.close >= b.open,
        "bearish_engulfing": b.close > b.open and a.close < a.open and a.open >= b.close and a.close <= b.open,
        "bullish_pin": lw > max(body,1e-12)*2 and lw > uw*1.5 and a.close > a.open,
        "bearish_pin": uw > max(body,1e-12)*2 and uw > lw*1.5 and a.close < a.open,
        "doji": body/rng < .10,
        "inside_bar": a.high < b.high and a.low > b.low,
        "outside_bar": a.high > b.high and a.low < b.low,
        "bullish_marubozu": a.close>a.open and uw/rng<.08 and lw/rng<.08,
        "bearish_marubozu": a.close<a.open and uw/rng<.08 and lw/rng<.08,
    }

def pivot_points(series, left=3, right=3, high=True):
    vals = series.to_numpy(); points=[]
    for i in range(left, len(vals)-right):
        window = vals[i-left:i+right+1]; v=vals[i]
        if (v == np.max(window) if high else v == np.min(window)):
            points.append((i, float(v)))
    return points

def analyze_structure(df):
    h,l,c = df.high,df.low,df.close; row=df.iloc[-1]
    ph,pl = pivot_points(h),pivot_points(l,high=False)
    last_high = ph[-1][1] if ph else float(h.iloc[-21:-1].max())
    last_low = pl[-1][1] if pl else float(l.iloc[-21:-1].min())
    prev_high = ph[-2][1] if len(ph)>1 else float(h.iloc[-30:-1].max())
    prev_low = pl[-2][1] if len(pl)>1 else float(l.iloc[-30:-1].min())
    bos_up = row.close > last_high and row.close > row.open
    bos_down = row.close < last_low and row.close < row.open
    prior_trend_up = last_high > prev_high and last_low > prev_low
    prior_trend_down = last_high < prev_high and last_low < prev_low
    choch_up = prior_trend_down and row.close > last_high
    choch_down = prior_trend_up and row.close < last_low
    look_h, look_l = h.iloc[-21:-1].max(), l.iloc[-21:-1].min()
    sweep_high = row.high > look_h and row.close < look_h
    sweep_low = row.low < look_l and row.close > look_l
    # Zonas de mÃ¡ximos/mÃ­nimos iguales: aproximaciÃ³n con tolerancia basada en ATR.
    atr=max(safe_float(row.get("atr",0)),1e-12); tol=atr*.12
    recent_h=h.iloc[-80:-1]; recent_l=l.iloc[-80:-1]
    eqh = any(abs(float(x)-float(y))<=tol for i,x in enumerate(recent_h) for y in recent_h.iloc[i+1:])
    eql = any(abs(float(x)-float(y))<=tol for i,x in enumerate(recent_l) for y in recent_l.iloc[i+1:])
    # FVG de tres velas y mitigaciÃ³n posterior aproximada.
    bull_gap = float(l.iloc[-1]) > float(h.iloc[-3]); bear_gap = float(h.iloc[-1]) < float(l.iloc[-3])
    bull_size = max(0.0,float(l.iloc[-1])-float(h.iloc[-3])); bear_size=max(0.0,float(l.iloc[-3])-float(h.iloc[-1]))
    recent_high=float(h.tail(50).max()); recent_low=float(l.tail(50).min()); midpoint=(recent_high+recent_low)/2
    # Ãltimo FVG detectado en las Ãºltimas 30 velas y si el precio volviÃ³ a su zona.
    bull_zones=[]; bear_zones=[]
    start=max(2,len(df)-30)
    for j in range(start,len(df)):
        if float(l.iloc[j]) > float(h.iloc[j-2]):
            bull_zones.append((float(h.iloc[j-2]),float(l.iloc[j]),j))
        if float(h.iloc[j]) < float(l.iloc[j-2]):
            bear_zones.append((float(h.iloc[j]),float(l.iloc[j-2]),j))
    bull_mitigated=False; bear_mitigated=False
    bull_active=False; bear_active=False
    if bull_zones:
        zlo,zhi,zi=bull_zones[-1]
        later=l.iloc[zi+1:]
        bull_mitigated=bool(len(later) and ((later <= zhi) & (h.iloc[zi+1:] >= zlo)).any())
        bull_active=bool(row.close >= zlo and row.close <= zhi and not bull_mitigated)
    if bear_zones:
        zlo,zhi,zi=bear_zones[-1]
        later=h.iloc[zi+1:]
        bear_mitigated=bool(len(later) and ((later >= zlo) & (l.iloc[zi+1:] <= zhi)).any())
        bear_active=bool(row.close >= zlo and row.close <= zhi and not bear_mitigated)
    # Zonas aproximadas de oferta/demanda usando pivotes recientes, no Ã³rdenes reales.
    demand_zone = pl[-1][1] if pl else recent_low
    supply_zone = ph[-1][1] if ph else recent_high
    near_demand = abs(float(row.close)-float(demand_zone)) <= atr*0.35
    near_supply = abs(float(row.close)-float(supply_zone)) <= atr*0.35
    return {
        "bos_bullish":bool(bos_up),"bos_bearish":bool(bos_down),"choch_bullish":bool(choch_up),"choch_bearish":bool(choch_down),
        "sweep_high":bool(sweep_high),"sweep_low":bool(sweep_low),"equal_highs":bool(eqh),"equal_lows":bool(eql),
        "bullish_fvg":bool(bull_gap),"bearish_fvg":bool(bear_gap),"bullish_fvg_size":bull_size,"bearish_fvg_size":bear_size,
        "bullish_fvg_mitigated":bull_mitigated,"bearish_fvg_mitigated":bear_mitigated,
        "bullish_fvg_active":bull_active,"bearish_fvg_active":bear_active,
        "near_demand":bool(near_demand),"near_supply":bool(near_supply),"demand_zone":float(demand_zone),"supply_zone":float(supply_zone),
        "premium":bool(row.close>midpoint),"discount":bool(row.close<midpoint),"support":recent_low,"resistance":recent_high,
        "last_swing_high":last_high,"last_swing_low":last_low,
    }

def detect_divergence(df):
    # Divergencia regular con pivotes confirmados; evita comparar puntos sin estructura.
    hp=pivot_points(df.high, high=True); lp=pivot_points(df.low, high=False)
    out={"bullish_rsi":False,"bearish_rsi":False,"bullish_macd":False,"bearish_macd":False}
    if len(lp)>=2:
        (i1,p1),(i2,p2)=lp[-2:]
        out["bullish_rsi"] = p2<p1 and df.rsi_14.iloc[i2]>df.rsi_14.iloc[i1]
        out["bullish_macd"] = p2<p1 and df.macd.iloc[i2]>df.macd.iloc[i1]
    if len(hp)>=2:
        (i1,p1),(i2,p2)=hp[-2:]
        out["bearish_rsi"] = p2>p1 and df.rsi_14.iloc[i2]<df.rsi_14.iloc[i1]
        out["bearish_macd"] = p2>p1 and df.macd.iloc[i2]<df.macd.iloc[i1]
    return out

# ============================== REGIME / STRATEGY FAMILIES ==============================
def detect_regime(df):
    r=df.iloc[-1]; adx=safe_float(r.adx); atr=safe_float(r.atr); close=safe_float(r.close); eff=safe_float(r.efficiency); vol=safe_float(r.volatility)
    if close<=0 or atr<=0:return "DATOS INSUFICIENTES"
    if adx>=25 and eff>=.25:
        if r.ema_20>r.ema_50:return "TENDENCIA ALCISTA"
        if r.ema_20<r.ema_50:return "TENDENCIA BAJISTA"
    if adx<18 and atr/close<.0015:return "RANGO / BAJA VOLATILIDAD"
    if adx<18:return "LATERAL"
    if vol>.002:return "VOLATILIDAD ELEVADA"
    return "TRANSICION / MIXTO"

def clamp(x): return max(-1.0,min(1.0,safe_float(x)))
def score_families(df, structure, patterns, div):
    r=df.iloc[-1]; scores={}
    # Tendencia: EMA, MACD, DI, Ichimoku y Heikin-Ashi.
    vals=[np.sign(r.ema_9-r.ema_20),np.sign(r.ema_20-r.ema_50),np.sign(r.ema_50-r.ema_200),np.sign(r.macd_hist),np.sign(r.plus_di-r.minus_di),np.sign(r.tenkan-r.kijun),np.sign(r.heikin_close-r.heikin_open)]
    scores["trend"]=clamp(np.mean(vals))
    mom=[np.sign(r.rsi_14-50),np.sign(r.rsi_7-50),np.sign(r.macd_hist),np.sign(r.stoch_k-r.stoch_d),np.sign(r.cci),np.sign(r.roc),np.sign(r.momentum)]
    scores["momentum"]=clamp(np.mean(mom))
    rev=0
    if r.close<r.bb_lower:rev+=1
    if r.rsi_14<30:rev+=1
    if r.williams_r<-80:rev+=1
    if r.zscore<-1.5:rev+=1
    if r.close>r.bb_upper:rev-=1
    if r.rsi_14>70:rev-=1
    if r.williams_r>-20:rev-=1
    if r.zscore>1.5:rev-=1
    scores["reversion"]=clamp(rev/4)
    br=0
    if r.close>r.donchian_high:br+=1
    if r.close<r.donchian_low:br-=1
    if r.close>r.bb_upper and r.macd_hist>0:br+=1
    if r.close<r.bb_lower and r.macd_hist<0:br-=1
    if r.atr>df.atr.tail(30).median():br+=.5*np.sign(r.macd_hist)
    scores["breakout"]=clamp(br/2.5)
    p=0
    for k,v in patterns.items():
        if v and k.startswith("bullish"):p+=1
        if v and k.startswith("bearish"):p-=1
    scores["price_action"]=clamp(p/3)
    st=0
    for key,weight,sign in [("bos_bullish",2,1),("bos_bearish",2,-1),("choch_bullish",2,1),("choch_bearish",2,-1),("sweep_low",1,1),("sweep_high",1,-1),("bullish_fvg",.5,1),("bearish_fvg",.5,-1),("discount",.25,1),("premium",.25,-1)]:
        if structure[key]:st+=weight*sign
    if div["bullish_rsi"] or div["bullish_macd"]:st+=.75
    if div["bearish_rsi"] or div["bearish_macd"]:st-=.75
    scores["structure"]=clamp(st/5)
    return scores

def multi_timeframe_score(frames):
    vals=[]
    for tf in ["M15","M5","M1"]:
        if tf not in frames:continue
        d=calculate_indicators(frames[tf]);r=d.iloc[-1]
        direction=np.sign(r.ema_20-r.ema_50)+np.sign(r.macd_hist)
        vals.append(float(direction/2))
    return float(np.mean(vals)) if vals else 0.0

def adaptive_weights(regime):
    w={"trend":.20,"momentum":.16,"price_action":.15,"structure":.15,"reversion":.10,"breakout":.10,"mtf":.14}
    if "TENDENCIA" in regime:w["trend"]+=.06;w["reversion"]-=.05;w["breakout"]+=.02
    elif "LATERAL" in regime or "RANGO" in regime:w["reversion"]+=.08;w["breakout"]-=.06;w["trend"]-=.03
    elif "VOLATILIDAD" in regime:w["breakout"]+=.04;w["price_action"]+=.02;w["reversion"]-=.04
    total=sum(w.values());return {k:v/total for k,v in w.items()}

def quick_walkforward_check(df):
    # Prueba histÃ³rica sencilla sin look-ahead: seÃ±al de tendencia/momentum al cierre,
    # resultado de la vela siguiente. Es diagnÃ³stico, no backtest de ejecuciÃ³n Quotex.
    c=df.close; ema20=c.ewm(span=20,adjust=False).mean();ema50=c.ewm(span=50,adjust=False).mean();macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=macd-macd.ewm(span=9,adjust=False).mean()
    sig=np.sign((ema20-ema50)+(hist/(c.abs()+1e-12))*c.abs())
    nxt=np.sign(c.shift(-1)-c)
    valid=(sig!=0)&nxt.notna()
    n=int(valid.sum())
    if n<20:return {"trades":n,"hit_rate":None}
    return {"trades":n,"hit_rate":float((sig[valid]==nxt[valid]).mean())}

def strategy_scores(df, structure, patterns):
    """Scores independientes (-1 a +1); son reglas tÃ©cnicas heurÃ­sticas, no probabilidades."""
    r=df.iloc[-1]
    out={}
    # Fibonacci: retrocesos de la Ãºltima oscilaciÃ³n de 80 velas y direcciÃ³n de tendencia.
    swing_hi=float(df.high.tail(80).max()); swing_lo=float(df.low.tail(80).min())
    span=max(swing_hi-swing_lo,1e-12)
    fib_levels=[swing_hi-span*x for x in (0.382,0.5,0.618,0.786)]
    fib_dist=min(abs(float(r.close)-x) for x in fib_levels)
    fib_near=fib_dist <= max(safe_float(r.atr)*0.30,1e-12)
    trend_dir=np.sign(safe_float(r.ema_20)-safe_float(r.ema_50))
    out['FIBONACCI + TENDENCIA']=clamp(float(trend_dir) if fib_near else 0.0)
    # BB Squeeze: contracciÃ³n BB dentro de Keltner y posterior cierre fuera del canal.
    squeeze=(df.bb_upper < df.keltner_upper) & (df.bb_lower > df.keltner_lower)
    recent_squeeze=bool(squeeze.iloc[-11:-1].any())
    bb_break_up=recent_squeeze and r.close>r.bb_upper and r.macd_hist>0
    bb_break_dn=recent_squeeze and r.close<r.bb_lower and r.macd_hist<0
    out['BB SQUEEZE + KELTNER']=1.0 if bb_break_up else -1.0 if bb_break_dn else 0.0
    # Cruce estocÃ¡stico con contexto de sobreventa/sobrecompra.
    prev=df.iloc[-2]
    st_up=prev.stoch_k <= prev.stoch_d and r.stoch_k > r.stoch_d and min(r.stoch_k,r.stoch_d)<35
    st_dn=prev.stoch_k >= prev.stoch_d and r.stoch_k < r.stoch_d and max(r.stoch_k,r.stoch_d)>65
    out['CRUCE ESTOCÃSTICO']=1.0 if st_up else -1.0 if st_dn else 0.0
    # Falsa ruptura: mecha rompe rango previo y el cierre vuelve al interior.
    prior_hi=float(df.high.iloc[-21:-1].max()); prior_lo=float(df.low.iloc[-21:-1].min())
    false_up=r.high>prior_hi and r.close<prior_hi
    false_dn=r.low<prior_lo and r.close>prior_lo
    out['FALSA RUPTURA + RECHAZO']=1.0 if false_dn else -1.0 if false_up else 0.0
    # Fibonacci no presupone que el nivel actÃºe como soporte: exige tendencia y proximidad.
    # Zonas de oferta/demanda y FVG mitigado se ponderan sÃ³lo al haber reacciÃ³n observable.
    zone=0.0
    if structure['near_demand'] and r.close>r.open: zone+=0.7
    if structure['near_supply'] and r.close<r.open: zone-=0.7
    if structure['bullish_fvg_active']: zone+=0.5
    if structure['bearish_fvg_active']: zone-=0.5
    out['OFERTA/DEMANDA + FVG']=clamp(zone)
    # Estrategias adicionales del diseÃ±o original, evaluadas por separado.
    out['EMA + MACD + ADX']=clamp((np.sign(r.ema_20-r.ema_50)+np.sign(r.macd_hist)+np.sign(r.plus_di-r.minus_di))/3 if r.adx>=18 else 0)
    pull=0.0
    if r.ema_9>r.ema_20 and r.low<=r.ema_20 and r.close>r.ema_9 and r.rsi_14>50: pull=1.0
    elif r.ema_9<r.ema_20 and r.high>=r.ema_20 and r.close<r.ema_9 and r.rsi_14<50: pull=-1.0
    out['PULLBACK EMA + RSI']=pull
    bb=1.0 if r.close<r.bb_lower and r.rsi_14<35 and r.stoch_k<25 else -1.0 if r.close>r.bb_upper and r.rsi_14>65 and r.stoch_k>75 else 0.0
    out['BOLLINGER REENTRY + RSI + STOCH']=bb
    cciwr=1.0 if r.cci<-100 and r.williams_r<-80 and r.rsi_14<35 else -1.0 if r.cci>100 and r.williams_r>-20 and r.rsi_14>65 else 0.0
    out['CCI + WILLIAMS + RSI REVERSIÃN']=cciwr
    don=1.0 if r.close>r.donchian_high and r.atr>df.atr.tail(30).median() else -1.0 if r.close<r.donchian_low and r.atr>df.atr.tail(30).median() else 0.0
    out['DONCHIAN + ATR BREAKOUT']=don
    ichi=1.0 if r.close>r.senkou_a and r.close>r.senkou_b and r.tenkan>r.kijun else -1.0 if r.close<r.senkou_a and r.close<r.senkou_b and r.tenkan<r.kijun else 0.0
    out['ICHIMOKU']=ichi
    ha=1.0 if r.heikin_close>r.heikin_open and r.close>r.ema_20 else -1.0 if r.heikin_close<r.heikin_open and r.close<r.ema_20 else 0.0
    out['HEIKIN ASHI + EMA']=ha
    pa=1.0 if patterns['bullish_engulfing'] or patterns['bullish_pin'] or patterns['bullish_marubozu'] else -1.0 if patterns['bearish_engulfing'] or patterns['bearish_pin'] or patterns['bearish_marubozu'] else 0.0
    out['PRICE ACTION']=pa
    sm=1.0 if structure['bos_bullish'] or structure['sweep_low'] else -1.0 if structure['bos_bearish'] or structure['sweep_high'] else 0.0
    out['BOS + SWEEP + FVG']=sm
    dv=detect_divergence(df)
    out['DIVERGENCIA RSI + MACD']=1.0 if dv['bullish_rsi'] or dv['bullish_macd'] else -1.0 if dv['bearish_rsi'] or dv['bearish_macd'] else 0.0
    roc_macd=1.0 if r.roc>0 and r.macd_hist>0 else -1.0 if r.roc<0 and r.macd_hist<0 else 0.0
    out['ROC + MACD MOMENTUM']=roc_macd
    return {k:clamp(v) for k,v in out.items()}, {
        'fib_levels':fib_levels,'fib_near':bool(fib_near),'recent_squeeze':recent_squeeze,
        'stoch_bull_cross':bool(st_up),'stoch_bear_cross':bool(st_dn),
        'false_break_bull':bool(false_dn),'false_break_bear':bool(false_up),
    }

def strategy_walkforward_stats(df):
    """Prueba walk-forward diagnÃ³stica: calcula cada seÃ±al con el prefijo disponible y compara la vela siguiente."""
    d=calculate_indicators(df.tail(260))
    names=None; outcomes={}
    # Se usan hasta 150 observaciones recientes para limitar el tiempo de respuesta.
    first=max(205,len(d)-151)
    for i in range(first,len(d)-1):
        hist=d.iloc[:i+1]
        if len(hist)<MIN_CANDLES: continue
        try:
            structure=analyze_structure(hist)
            patterns=candle_patterns(hist)
            scores,_=strategy_scores(hist,structure,patterns)
        except (ValueError,IndexError,KeyError):
            continue
        if names is None:
            names=list(scores)
            outcomes={name:[] for name in names}
        move=np.sign(float(d.close.iloc[i+1])-float(d.close.iloc[i]))
        if move==0: continue
        for name,score in scores.items():
            if score>0.15: outcomes[name].append(1 if move>0 else 0)
            elif score<-.15: outcomes[name].append(1 if move<0 else 0)
    result={}
    for name,vals in (outcomes or {}).items():
        result[name]={'trades':len(vals),'hit_rate':float(np.mean(vals)) if vals else None}
    return result

def analyze_market(frames, selected_tf, quotex_price=None, twelve_live_price=None, symbol=None):
    """Combina familias independientes; las estrategias individuales son diagnÃ³stico, no votos extra."""
    df = calculate_indicators(frames[selected_tf])
    if len(df) < MIN_CANDLES:
        raise RuntimeError("Historial insuficiente.")
    r = df.iloc[-1]
    required = [r.close, r.ema_20, r.ema_50, r.rsi_14, r.atr, r.macd,
                r.donchian_high, r.adx, r.stoch_k, r.bb_upper, r.keltner_upper]
    if any(pd.isna(x) for x in required):
        raise RuntimeError("Indicadores incompletos; no se fabricarÃ¡ una seÃ±al.")

    patterns = candle_patterns(df)
    structure = analyze_structure(df)
    divergence = detect_divergence(df)
    regime = detect_regime(df)
    families = score_families(df, structure, patterns, divergence)
    mtf = multi_timeframe_score(frames)
    families["mtf"] = mtf
    extras, extra_details = strategy_scores(df, structure, patterns)
    weights = adaptive_weights(regime)

    # No se suman las 16 estrategias como si fueran independientes: muchas comparten datos.
    # La decisiÃ³n principal usa siete familias con pesos adaptados al rÃ©gimen.
    raw_score = float(sum(families[k] * weights[k] for k in weights))

    # Reglas de prudencia: evitar que una vela aislada o una estrategia suelta domine.
    aligned_bull = sum(1 for v in families.values() if v >= 0.18)
    aligned_bear = sum(1 for v in families.values() if v <= -0.18)
    strong_bull = sum(1 for k, v in families.items() if k in ("trend", "momentum", "structure", "mtf") and v >= 0.30)
    strong_bear = sum(1 for k, v in families.items() if k in ("trend", "momentum", "structure", "mtf") and v <= -0.30)

    # En rango se exige mÃ¡s peso de reversiÃ³n y rechazo; en tendencia se prioriza continuidad.
    if "RANGO" in regime or "LATERAL" in regime:
        raw_score = (raw_score * 0.82) + (families["reversion"] * 0.18)
    elif "TENDENCIA" in regime:
        raw_score = (raw_score * 0.88) + (families["trend"] * 0.12)

    if abs(raw_score) < 0.025:
        tie = (families["mtf"] * 0.40 + families["trend"] * 0.35 + families["momentum"] * 0.25)
        if abs(tie) < 0.01:
            tie = 1.0 if r.close >= r.open else -1.0
        raw_score = 0.025 if tie > 0 else -0.025

    direction = "CALL" if raw_score > 0 else "PUT"
    supporting = aligned_bull if direction == "CALL" else aligned_bear
    opposing = aligned_bear if direction == "CALL" else aligned_bull
    opposition = opposing / max(supporting + opposing, 1)

    # CotizaciÃ³n manual de Quotex frente a la cotizaciÃ³n puntual de Twelve Data.
    quote_check = {"available": False, "quotex": None, "twelve": None, "diff": None, "pips": None, "warning": None}
    if quotex_price is not None and twelve_live_price is not None:
        pip = pip_size(symbol or "EUR/USD")
        quote_check["available"] = True
        quote_check["quotex"] = float(quotex_price)
        quote_check["twelve"] = float(twelve_live_price)
        quote_check["diff"] = abs(float(quotex_price) - float(twelve_live_price))
        # El sÃ­mbolo se aÃ±ade por el llamador a travÃ©s del parÃ¡metro auxiliar.
        quote_check["pips"] = quote_check["diff"] / pip

    strength = min(1.0, abs(raw_score) * (1.0 - 0.30 * opposition))
    if quote_check["available"] and quote_check["pips"] is not None:
        max_diff = safe_float(os.getenv("QUOTEX_MAX_PRICE_DIFF_PIPS", "2.0"), 2.0)
        if quote_check["pips"] > max_diff:
            quote_check["warning"] = f"Diferencia elevada ({quote_check['pips']:.1f} pips); verifica la cotizaciÃ³n antes de entrar."
            strength *= 0.75
        else:
            quote_check["warning"] = "Diferencia dentro del margen configurado."
    elif quotex_price is None:
        quote_check["warning"] = "No se proporcionÃ³ precio de Quotex; no se pudo comprobar la diferencia entre plataformas."

    # El nivel de calidad depende de la fuerza y del acuerdo entre familias, no de una estrategia aislada.
    if strength >= 0.34 and supporting >= 4 and opposition <= 0.35:
        quality = "BUENA CONFLUENCIA"
    elif strength >= 0.20 and supporting >= 3 and opposition <= 0.50:
        quality = "CONFLUENCIA MODERADA"
    else:
        quality = "SEÃAL DÃBIL â DIRECCIÃN MENOS DESFAVORABLE"

    # Estrategia explicativa: sÃ³lo se elige entre las que apoyan la direcciÃ³n; no decide por sÃ­ sola.
    agreeing = [(name, score) for name, score in extras.items() if score * raw_score > 0.15]
    if agreeing:
        best_name = max(agreeing, key=lambda item: abs(item[1]))[0]
    else:
        best_name = "Confluencia de familias"

    volume_text = "No disponible; Forex spot no tiene volumen centralizado."
    if "volume_ratio" in df.columns and pd.notna(r.get("volume_ratio", np.nan)):
        vr = safe_float(r.volume_ratio)
        volume_text = f"Actividad relativa {vr:.2f}x (dato del proveedor; no es volumen centralizado)."

    stats = strategy_walkforward_stats(df.tail(300))
    return {
        "direction": direction, "score": strength, "signed_score": raw_score,
        "quality": quality, "regime": regime, "strategy": best_name,
        "families": families, "weights": weights, "extra_strategies": extras,
        "extra_details": extra_details, "patterns": patterns, "structure": structure,
        "divergence": divergence, "opposition": opposition, "supporting": supporting,
        "opposing": opposing, "aligned_bull": aligned_bull, "aligned_bear": aligned_bear,
        "price": safe_float(r.close), "atr": safe_float(r.atr),
        "rsi": safe_float(r.rsi_14), "adx": safe_float(r.adx),
        "volume_text": volume_text, "strategy_stats": stats, "quote_check": quote_check,
    }

# ============================== TELEGRAM UI ==============================
def pairs_keyboard(pairs):
    rows=[]
    for i in range(0,len(pairs),2):rows.append([InlineKeyboardButton(x,callback_data=f"PAIR:{x}") for x in pairs[i:i+2]])
    return InlineKeyboardMarkup(rows)

def timeframe_keyboard():
    return InlineKeyboardMarkup([[InlineKeyboardButton("M1",callback_data="TF:M1"),InlineKeyboardButton("M5",callback_data="TF:M5"),InlineKeyboardButton("M10 (desactivado)",callback_data="TF:M10")],[InlineKeyboardButton("Cancelar",callback_data="CANCEL")]])

async def start(update:Update,context:ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("ð¤ BOT DE ANÃLISIS FOREX\n\nUsa /analizar para comenzar.\n/analizar â elegir par y temporalidad\n/cancelar â cancelar proceso")

async def analizar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    uid=update.effective_user.id
    try:
        await update.message.reply_text("ð Consultando pares Forex disponibles en Twelve Data...")
        pairs=await get_forex_pairs()
        USER_STATE[uid]={"step":"pair"}
        await update.message.reply_text("Selecciona el par que quieres analizar:",reply_markup=pairs_keyboard(pairs))
    except Exception as e:
        logger.exception("Error cargando pares")
        await update.message.reply_text(f"â ï¸ No pude cargar los pares Forex.\nDetalle: {str(e)[:300]}")

async def cancelar(update:Update,context:ContextTypes.DEFAULT_TYPE):
    USER_STATE.pop(update.effective_user.id,None)
    await update.message.reply_text("Proceso cancelado. Usa /analizar para comenzar.")

def build_signal_message(symbol, tf, result):
    direction = result["direction"]
    emoji = "ð¢" if direction == "CALL" else "ð´"
    side = "SUBE" if direction == "CALL" else "BAJA"
    names = {"trend":"Tendencia", "momentum":"Impulso", "price_action":"Velas",
             "structure":"Estructura", "reversion":"Rebote", "breakout":"Rupturas", "mtf":"Temporalidades"}
    supportive = [names.get(k,k) for k,v in result["families"].items() if v * result["signed_score"] > 0.12]
    contrary = [names.get(k,k) for k,v in result["families"].items() if v * result["signed_score"] < -0.12]
    patterns = {"bullish_engulfing":"envolvente alcista", "bearish_engulfing":"envolvente bajista",
                "bullish_pin":"rechazo alcista", "bearish_pin":"rechazo bajista",
                "bullish_marubozu":"vela alcista amplia", "bearish_marubozu":"vela bajista amplia", "doji":"indecisiÃ³n"}
    detected = [label for key,label in patterns.items() if result["patterns"].get(key)]
    q = result["quote_check"]
    if q["available"]:
        quote_line = (f"Precio que escribiste en Quotex: {q['quotex']:.6f}\n"
                      f"Precio en Twelve Data: {q['twelve']:.6f}\n"
                      f"Diferencia: {q['diff']:.6f} ({q['pips']:.1f} pips)\n"
                      f"Control: {q['warning']}")
    else:
        quote_line = "ComparaciÃ³n Quotex/Twelve Data: no realizada.\n" + str(q["warning"])
    quality = result["quality"]
    if q.get("warning") and "Diferencia elevada" in q["warning"]:
        quality += "\nâ ï¸ PRECIO DESCUADRADO: no uses la entrada hasta verificarlo."
    support_text = ", ".join(supportive[:5]) if supportive else "pocas confirmaciones"
    contrary_text = ", ".join(contrary[:4]) if contrary else "ninguna contradicciÃ³n fuerte"
    candle = "; ".join(detected) if detected else "sin patrÃ³n de vela claro"
    entry = format_time(next_candle_time(tf))
    expiry = timeframe_minutes(tf)
    return (
        "ââââââââââââââââââ\n"
        "ð£ SEÃAL FOREX\n"
        "ââââââââââââââââââ\n\n"
        f"ð± {symbol}  |  â± {tf}\n"
        f"{emoji} DIRECCIÃN: {direction} ({side})\n"
        f"ð PrÃ³xima vela: {entry}\n"
        f"â ExpiraciÃ³n orientativa: {expiry} minuto(s)\n\n"
        "ð RESUMEN DEL ANÃLISIS\n"
        f"â¢ Mercado: {result['regime']}\n"
        f"â¢ Fuerza del anÃ¡lisis: {result['score']*100:.0f}/100 (no es probabilidad)\n"
        f"â¢ Calidad: {quality}\n"
        f"â¢ Apoyan la direcciÃ³n: {support_text}\n"
        f"â¢ En contra: {contrary_text}\n"
        f"â¢ Vela reciente: {candle}\n\n"
        "ð¹ CONTROL DE PRECIOS\n"
        f"â¢ Ãltimo cierre analizado: {result['price']:.6f}\n"
        + quote_line + "\n\n"
        "ð§  Â¿POR QUÃ ESTA DIRECCIÃN?\n"
        f"Se eligiÃ³ {direction} porque el balance de tendencia, impulso, velas, estructura y temporalidades favorece esa direcciÃ³n. "
        "Las estrategias individuales sirven como comprobaciÃ³n adicional; no se cuentan como votos independientes.\n\n"
        "â ï¸ IMPORTANTE\n"
        "La seÃ±al no garantiza ganancias. Twelve Data y Quotex pueden tener cotizaciones y spreads distintos. "
        "Si el precio estÃ¡ desactualizado, la diferencia es alta o la vela ya se moviÃ³, no tomes la entrada basÃ¡ndote en este mensaje."
    )

async def run_analysis_and_send(message, context, user_id, symbol, tf, quotex_price=None):
    status = await message.reply_text(f"â³ Analizando {symbol} en {tf} y comparando las cotizaciones disponibles...")
    try:
        frames_task = get_analysis_frames(symbol, tf)
        price_task = get_live_twelve_price(symbol)
        frames_result, twelve_price_result = await asyncio.gather(frames_task, price_task, return_exceptions=True)
        if isinstance(frames_result, Exception):
            raise frames_result
        twelve_price = None if isinstance(twelve_price_result, Exception) else twelve_price_result
        if isinstance(twelve_price_result, Exception):
            logger.warning("No se pudo obtener precio puntual de Twelve Data: %s", twelve_price_result)
        result = analyze_market(frames_result, tf, quotex_price=quotex_price, twelve_live_price=twelve_price, symbol=symbol)
        # El pip se calcula con el sÃ­mbolo exacto y se incorpora a la comparaciÃ³n.
        if quotex_price is not None and twelve_price is not None:
            qc = result["quote_check"]
            qc["pips"] = qc["diff"] / pip_size(symbol)
            max_diff = safe_float(os.getenv("QUOTEX_MAX_PRICE_DIFF_PIPS", "2.0"), 2.0)
            if qc["pips"] > max_diff:
                qc["warning"] = f"Diferencia elevada ({qc['pips']:.1f} pips); verifica la cotizaciÃ³n antes de entrar."
            else:
                qc["warning"] = "Diferencia dentro del margen configurado."
        elif quotex_price is not None and twelve_price is None:
            result["quote_check"] = {"available":False,"warning":"No se pudo consultar el precio actual de Twelve Data; comparaciÃ³n incompleta."}
        await message.reply_text(build_signal_message(symbol, tf, result))
        try:
            await status.delete()
        except Exception:
            pass
    except Exception as exc:
        logger.exception("Error analizando %s %s", symbol, tf)
        await message.reply_text(f"â ï¸ No se pudo completar el anÃ¡lisis. No se inventarÃ¡ una seÃ±al.\nDetalle: {str(exc)[:300]}\nUsa /analizar para intentarlo otra vez.")

async def quote_price_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    state = USER_STATE.get(uid)
    if not state or state.get("step") != "quotex_price":
        return
    raw = (update.message.text or "").strip().replace(",", ".")
    try:
        price = float(raw)
        if not math.isfinite(price) or price <= 0:
            raise ValueError
    except ValueError:
        await update.message.reply_text("Escribe solamente el precio actual que ves en Quotex. Ejemplo: 1.08395")
        return
    symbol, tf = state["symbol"], state["timeframe"]
    USER_STATE.pop(uid, None)
    lock = get_user_lock(uid)
    if lock.locked():
        await update.message.reply_text("Ya tienes un anÃ¡lisis en curso.")
        return
    async with lock:
        await run_analysis_and_send(update.message, context, uid, symbol, tf, price)

async def button_handler(update:Update,context:ContextTypes.DEFAULT_TYPE):
    q=update.callback_query;uid=q.from_user.id;await q.answer()
    if q.data=="CANCEL":
        USER_STATE.pop(uid,None);await q.edit_message_text("Proceso cancelado. Usa /analizar.");return
    if q.data.startswith("PAIR:"):
        symbol=q.data.split(":",1)[1];state=USER_STATE.get(uid)
        if symbol not in QUOTEX_MAJOR_PAIRS or not state or state.get("step")!="pair":
            await q.edit_message_text("SelecciÃ³n no vÃ¡lida o expirada. Usa /analizar.");return
        # Revalida contra la lista que Twelve Data devolviÃ³ en cachÃ©.
        if symbol not in PAIR_CACHE:
            await q.edit_message_text("Ese par ya no aparece disponible. Usa /analizar.");return
        USER_STATE[uid]={"step":"timeframe","symbol":symbol}
        await q.edit_message_text(f"Par seleccionado: {symbol}\n\nSelecciona la temporalidad:",reply_markup=timeframe_keyboard());return
    if q.data == "QPX:SKIP":
        state=USER_STATE.get(uid)
        if not state or state.get("step")!="quotex_price":
            await q.edit_message_text("La selecciÃ³n expirÃ³. Usa /analizar nuevamente.");return
        symbol,tf=state["symbol"],state["timeframe"]
        USER_STATE.pop(uid,None)
        lock=get_user_lock(uid)
        if lock.locked():
            await q.edit_message_text("Ya tienes un anÃ¡lisis en curso.");return
        async with lock:
            await q.edit_message_text(f"â³ Analizando {symbol} en {tf} sin comparaciÃ³n manual de Quotex...")
            await run_analysis_and_send(q.message,context,uid,symbol,tf,None)
        return
    if q.data.startswith("TF:"):
        tf=q.data.split(":",1)[1];state=USER_STATE.get(uid)
        if not state or "symbol" not in state:
            await q.edit_message_text("La selecciÃ³n expirÃ³. Usa /analizar nuevamente.");return
        if tf=="M10":
            USER_STATE.pop(uid,None);await q.edit_message_text("â ï¸ M10 permanece desactivado. Usa M1 o M5.");return
        if tf not in ("M1","M5"):
            await q.edit_message_text("Temporalidad no vÃ¡lida. Usa /analizar.");return
        if get_user_lock(uid).locked():
            await q.edit_message_text("Ya tienes un anÃ¡lisis en curso.");return
        USER_STATE[uid]={"step":"quotex_price","symbol":state["symbol"],"timeframe":tf}
        keyboard=InlineKeyboardMarkup([[InlineKeyboardButton("Continuar sin comparar",callback_data="QPX:SKIP")],[InlineKeyboardButton("Cancelar",callback_data="CANCEL")]])
        await q.edit_message_text(
            f"Par: {state['symbol']} | Temporalidad: {tf}\n\n"
            "Para comprobar la diferencia entre Quotex y Twelve Data, escribe el precio ACTUAL que ves en Quotex.\n\n"
            "Ejemplo EUR/USD: 1.08395\n\n"
            "Si no lo tienes, pulsa Continuar sin comparar. En ese caso la seÃ±al avisarÃ¡ que no se verificÃ³ el precio de Quotex.",
            reply_markup=keyboard
        )

async def error_handler(update,context):
    logger.error("Error no controlado: %s",context.error,exc_info=context.error)

# ============================== RENDER HEALTH SERVER ==============================
class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/","/health","/healthz"):
            self.send_response(404);self.end_headers();return
        body=b'{"status":"ok","service":"forex-telegram-bot"}'
        self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,fmt,*args):return

def start_health_server():
    port=int(os.environ.get("PORT","10000"))
    server=ThreadingHTTPServer(("0.0.0.0",port),HealthHandler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    logger.info("Servidor HTTP activo en puerto %s",port)
    return server

def main():
    server=start_health_server()
    app=Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start",start));app.add_handler(CommandHandler("analizar",analizar));app.add_handler(CommandHandler("cancelar",cancelar))
    app.add_handler(CallbackQueryHandler(button_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, quote_price_handler))
    app.add_error_handler(error_handler)
    logger.info("Bot Forex iniciado.")
    try:app.run_polling(drop_pending_updates=True)
    finally:server.shutdown();server.server_close()

if __name__=="__main__":main()
