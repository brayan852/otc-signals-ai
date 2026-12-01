
 
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from otcharts import Client
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)

# =============== CONFIGURACION ===============

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OTCHARTS_KEY = os.environ["OTCHARTS_API_KEY"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]

BASE_URL = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))

TZ = ZoneInfo("America/Santo_Domingo")

TIMEFRAMES = {
    600: "M10",
    300: "M5",
    60: "M1",
}

ANALYSIS_SECONDS = 60
CANDLE_COUNT = 80
MAX_ASSETS = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("quotex_otcharts_bot")

app = Application.builder().token(TOKEN).updater(None).build()
analysis_lock = asyncio.Lock()


# =============== UTILIDADES OTCHARTS ===============

def get_field(item, name, default=None):
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def create_client():
    if not OTCHARTS_KEY:
        raise RuntimeError("Falta OTCHARTS_API_KEY")
    return Client()


def get_available_assets(client):
    symbols = client.symbols("quotex")

    assets = []

    for item in symbols:
        symbol = get_field(item, "symbol")

        if not symbol:
            continue

        if not str(symbol).lower().endswith("_otc"):
            continue

        # No analizar pares que Quotex indique como cerrados.
        if get_field(item, "open") is False:
            continue

        assets.append({
            "symbol": str(symbol),
            "name": str(get_field(item, "name", symbol)),
            "open": get_field(item, "open"),
        })

    return assets


def get_remaining_quota(client):
    usage = client.usage()
    remaining = get_field(usage, "remaining")

    if remaining is None:
        raise RuntimeError(
            "OTCharts no informó la cuota disponible."
        )

    return int(remaining)


# =============== INDICADORES ===============

def ema_series(values, period):
    if len(values) < period:
        return []

    multiplier = 2 / (period + 1)
    result = sum(values[:period]) / period

    output = [None] * (period - 1)
    output.append(result)

    for value in values[period:]:
        result = (
            value * multiplier
            + result * (1 - multiplier)
        )
        output.append(result)

    return output


def ema(values, period):
    series = ema_series(values, period)
    return series[-1] if series else None


def rsi(values, period=14):
    if len(values) < period + 1:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    recent = changes[-period:]

    gains = [max(x, 0) for x in recent]
    losses = [abs(min(x, 0)) for x in recent]

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    if avg_loss == 0:
        return 100.0

    if avg_gain == 0:
        return 0.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd_values(values):
    fast = ema_series(values, 12)
    slow = ema_series(values, 26)

    if not fast or not slow:
        return None, None

    macd_line = []

    for fast_value, slow_value in zip(fast, slow):
        if fast_value is None or slow_value is None:
            continue

        macd_line.append(fast_value - slow_value)

    signal_line = ema(macd_line, 9)

    if not macd_line or signal_line is None:
        return None, None

    return macd_line[-1], signal_line


def price_action_direction(opens, highs, lows, closes):
    if len(closes) < 3:
        return None

    last_open = opens[-1]
    last_close = closes[-1]

    previous_high = highs[-2]
    previous_low = lows[-2]

    if last_close > previous_high and last_close > last_open:
        return "CALL"

    if last_close < previous_low and last_close < last_open:
        return "PUT"

    return None


# =============== ANALISIS DE VELAS ===============

def analyze_candles(candles):
    if not isinstance(candles, (list, tuple)):
        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Formato de velas incorrecto",
        }

    if len(candles) < 60:
        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Datos insuficientes",
        }

    try:
        # La ultima vela puede estar en formacion.
        closed = candles[:-1]

        opens = [
            float(get_field(c, "open"))
            for c in closed
        ]
        highs = [
            float(get_field(c, "high"))
            for c in closed
        ]
        lows = [
            float(get_field(c, "low"))
            for c in closed
        ]
        closes = [
            float(get_field(c, "close"))
            for c in closed
        ]

        fast = ema(closes, 9)
        slow = ema(closes, 21)
        momentum = rsi(closes, 14)

        macd_line, signal_line = macd_values(closes)

        if any(
            value is None
            for value in (
                fast,
                slow,
                momentum,
                macd_line,
                signal_line,
            )
        ):
            return {
                "direction": None,
                "candidate": None,
                "score": 0,
                "reason": "Indicadores incompletos",
            }

        trend = None

        if fast > slow:
            trend = "CALL"
        elif fast < slow:
            trend = "PUT"

        momentum_direction = None

        if momentum > 50:
            momentum_direction = "CALL"
        elif momentum < 50:
            momentum_direction = "PUT"

        macd_direction = None

        if macd_line > signal_line:
            macd_direction = "CALL"
        elif macd_line < signal_line:
            macd_direction = "PUT"

        price_action = price_action_direction(
            opens,
            highs,
            lows,
            closes,
        )

        votes = {
            "CALL": 0,
            "PUT": 0,
        }

        for direction in (
            trend,
            momentum_direction,
            macd_direction,
            price_action,
        ):
            if direction in votes:
                votes[direction] += 1

        direction = None
        candidate = None

        if votes["CALL"] >= 3:
            direction = "CALL"
        elif votes["PUT"] >= 3:
            direction = "PUT"

        if votes["CALL"] > votes["PUT"]:
            candidate = "CALL"
        elif votes["PUT"] > votes["CALL"]:
            candidate = "PUT"

        return {
            "direction": direction,
            "candidate": candidate,
            "score": max(votes.values()),
            "rsi": round(momentum, 2),
            "ema": trend,
            "macd": macd_direction,
            "price_action": price_action,
            "votes": votes,
            "reason": "Analisis completado",
        }

    except (TypeError, ValueError, KeyError, IndexError):
        log.exception("Error procesando velas")

        return {
            "direction": None,
            "candidate": None,
            "score": 0,
            "reason": "Error procesando velas",
        }


# =============== CONSULTA DE OTCHARTS ===============

def fetch_candles(client, symbol, timeframe):
    return client.candles(
        "quotex",
        symbol,
        tf=timeframe,
        limit=CANDLE_COUNT,
    )


async def get_timeframe_analysis(client, symbol, period):
    candles = await asyncio.wait_for(
        asyncio.to_thread(
            fetch_candles,
            client,
            symbol,
            period,
        ),
        timeout=12,
    )

    return analyze_candles(candles)


async def analyze_asset(client, asset):
    symbol = asset["symbol"]

    tasks = {
        period: get_timeframe_analysis(
            client,
            symbol,
            period,
        )
        for period in TIMEFRAMES
    }

    results = {}

    completed = await asyncio.gather(
        *tasks.values(),
        return_exceptions=True,
    )

    for period, result in zip(tasks.keys(), completed):
        if isinstance(result, Exception):
            log.warning(
                "Error en %s %s: %s",
                symbol,
                TIMEFRAMES[period],
                result,
            )

            results[period] = {
                "direction": None,
                "candidate": None,
                "score": 0,
                "reason": str(result),
            }
        else:
            results[period] = result

    strong_calls = sum(
        r.get("direction") == "CALL"
        for r in results.values()
    )

    strong_puts = sum(
        r.get("direction") == "PUT"
        for r in results.values()
    )

    candidate_calls = sum(
        r.get("candidate") == "CALL"
        for r in results.values()
    )

    candidate_puts = sum(
        r.get("candidate") == "PUT"
        for r in results.values()
    )

    direction = None
    candidate = None

    if strong_calls >= 2:
        direction = "CALL"
    elif strong_puts >= 2:
        direction = "PUT"

    if candidate_calls > candidate_puts:
        candidate = "CALL"
    elif candidate_puts > candidate_calls:
        candidate = "PUT"

    total_score = sum(
        r.get("score", 0)
        for r in results.values()
    )

    return {
        "asset": symbol,
        "name": asset["name"],
        "results": results,
        "direction": direction,
        "candidate": candidate,
        "confirmations": max(strong_calls, strong_puts),
        "total_score": total_score,
    }


# =============== RESULTADOS ===============

def format_timeframe_result(result):
    direction = result.get("direction")
    candidate = result.get("candidate")

    if direction == "CALL":
        return "🟢 CALL"

    if direction == "PUT":
        return "🔴 PUT"

    if candidate == "CALL":
        return "🟡 Candidato CALL"

    if candidate == "PUT":
        return "🟡 Candidato PUT"

    return "⚪ Sin confirmar"


def format_analysis_result(best, scanned, quota):
    now = datetime.now(TZ).strftime("%H:%M:%S")

    details = []

    for period, timeframe in TIMEFRAMES.items():
        details.append(
            f"{timeframe}: "
            f"{format_timeframe_result(best['results'][period])}"
        )

    timeframe_text = "\n".join(details)

    if best["direction"]:
        final_direction = best["direction"]

        final_text = (
            "🟢 CALL — SUBE"
            if final_direction == "CALL"
            else "🔴 PUT — BAJA"
        )

        return (
            "✅ ANÁLISIS TERMINADO\n\n"
            f"💹 Par: {best['asset']}\n"
            f"📛 Nombre: {best['name']}\n\n"
            "📊 RESULTADO POR TEMPORALIDAD\n"
            f"{timeframe_text}\n\n"
            "🎯 SEÑAL TÉCNICA\n"
            f"{final_text}\n"
            f"📈 Confirmaciones: {best['confirmations']}/3\n"
            "⏱ Referencia: próxima vela M10\n\n"
            f"🔎 Pares analizados: {scanned}\n"
            f"📦 Solicitudes restantes: {quota}\n"
            f"🕒 Hora: {now} Santo Domingo\n\n"
            "⚠️ No garantiza resultados.\n"
            "No se ejecutó ninguna operación."
        )

    if best["candidate"]:
        candidate_text = (
            "CALL — SUBE"
            if best["candidate"] == "CALL"
            else "PUT — BAJA"
        )

        return (
            "⚠️ ANÁLISIS TERMINADO\n\n"
            f"💹 Mejor candidato: {best['asset']}\n\n"
            "📊 RESULTADO POR TEMPORALIDAD\n"
            f"{timeframe_text}\n\n"
            f"🔎 Candidato exploratorio: {candidate_text}\n"
            "❗ No alcanzó confirmaciones suficientes.\n"
            "No debe tratarse como entrada operable.\n\n"
            f"📦 Solicitudes restantes: {quota}\n"
            f"🕒 Hora: {now} Santo Domingo"
        )

    return (
        "⚠️ ANÁLISIS TERMINADO\n\n"
        f"Par evaluado: {best['asset']}\n"
        "No se encontraron confirmaciones suficientes.\n"
        "No se inventará una dirección."
    )


# =============== TELEGRAM ===============

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 QUOTEX BPG AI\n\n"
        "Fuente de datos: OTCharts.\n"
        "Mercado: Quotex OTC.\n\n"
        "/analizar - Analisis de 60 segundos\n"
        "/estado - Estado del bot"
    )


async def estado_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🟢 Bot activo.\n"
        "Fuente: OTCharts.\n"
        "Mercado: Quotex OTC.\n"
        "Temporalidades: M10 / M5 / M1.\n"
        "Operaciones automaticas: DESACTIVADAS."
    )


async def countdown(message, start_time):
    while True:
        elapsed = time.monotonic() - start_time
        remaining = max(
            0,
            ANALYSIS_SECONDS - int(elapsed),
        )

        try:
            await message.edit_text(
                "🔎 ANÁLISIS OTC EN CURSO\n\n"
                f"⏳ Tiempo restante: {remaining} segundos\n"
                "📊 Temporalidades: M10 / M5 / M1\n"
                "📈 Indicadores: EMA / RSI / MACD\n"
                "🕯️ Acción del precio\n"
                "🌐 Fuente: OTCharts"
            )
        except Exception as error:
            log.warning("Contador: %s", error)

        if remaining <= 0:
            break

        await asyncio.sleep(min(5, remaining))


async def analizar_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if analysis_lock.locked():
        await update.message.reply_text(
            "Ya existe un análisis en curso. Espera."
        )
        return

    async with analysis_lock:
        status = await update.message.reply_text(
            "⏳ Preparando conexión con OTCharts..."
        )

        timer_message = None
        timer_task = None

        try:
            client = await asyncio.to_thread(create_client)

            start_time = time.monotonic()
            deadline = start_time + ANALYSIS_SECONDS

            timer_message = await update.message.reply_text(
                "🔎 Iniciando análisis OTC..."
            )

            timer_task = asyncio.create_task(
                countdown(timer_message, start_time)
            )

            # symbols() consume una solicitud.
            assets = await asyncio.wait_for(
                asyncio.to_thread(
                    get_available_assets,
                    client,
                ),
                timeout=12,
            )

            if not assets:
                raise RuntimeError(
                    "OTCharts no encontró pares OTC abiertos."
                )

            # usage() no consume cuota.
            quota = await asyncio.to_thread(
                get_remaining_quota,
                client,
            )

            # Tres solicitudes por par: M10, M5 y M1.
            affordable_assets = min(
                MAX_ASSETS,
                quota // len(TIMEFRAMES),
            )

            assets = assets[:affordable_assets]

            if not assets:
                raise RuntimeError(
                    "Cuota insuficiente para consultar "
                    "las tres temporalidades."
                )

            await status.edit_text(
                "🟢 Conexión con OTCharts correcta.\n"
                f"Pares disponibles: {len(assets)}.\n"
                f"Solicitudes restantes: {quota}.\n"
                "Comenzando análisis..."
            )

            best_confirmed = None
            best_candidate = None
            scanned = 0

            for asset in assets:
                remaining_time = deadline - time.monotonic()

                if remaining_time <= 2:
                    break

                await status.edit_text(
                    "📊 ANALIZANDO MERCADO OTC\n\n"
                    f"Par actual: {asset['symbol']}\n"
                    "Temporalidades: M10 / M5 / M1\n"
                    "Fuente: OTCharts"
                )

                try:
                    analysis = await asyncio.wait_for(
                        analyze_asset(client, asset),
                        timeout=min(15, remaining_time),
                    )

                    scanned += 1

                    if analysis["direction"]:
                        if (
                            best_confirmed is None
                            or (
                                analysis["confirmations"],
                                analysis["total_score"],
                            ) > (
                                best_confirmed["confirmations"],
                                best_confirmed["total_score"],
                            )
                        ):
                            best_confirmed = analysis

                    elif analysis["candidate"]:
                        if (
                            best_candidate is None
                            or analysis["total_score"]
                            > best_candidate["total_score"]
                        ):
                            best_candidate = analysis

                except asyncio.TimeoutError:
                    log.warning(
                        "Tiempo agotado: %s",
                        asset["symbol"],
                    )

            remaining_time = deadline - time.monotonic()

            if remaining_time > 0:
                await asyncio.sleep(remaining_time)

            if timer_task:
                await timer_task
                timer_task = None

            quota = await asyncio.to_thread(
                get_remaining_quota,
                client,
            )

            best = best_confirmed or best_candidate

            if best:
                result = format_analysis_result(
                    best,
                    scanned,
                    quota,
                )
            else:
                result = (
                    "⚠️ ANÁLISIS TERMINADO\n\n"
                    "No se recibieron datos suficientes "
                    "para confirmar una dirección.\n\n"
                    "No se inventará ninguna señal.\n"
                    f"📦 Solicitudes restantes: {quota}"
                )

            await status.edit_text(result)

        except Exception as error:
            log.exception("Error durante el análisis")

            await status.edit_text(
                "❌ NO SE PUDO COMPLETAR EL ANÁLISIS\n\n"
                f"Motivo: {str(error)[:500]}\n\n"
                "No se generó ninguna señal."
            )

        finally:
            if timer_task:
                timer_task.cancel()

                try:
                    await timer_task
                except asyncio.CancelledError:
                    pass


# =============== SERVIDOR HTTP RENDER ===============

app.add_handler(CommandHandler("start", start_command))
app.add_handler(CommandHandler("analizar", analizar_command))
app.add_handler(CommandHandler("estado", estado_command))


async def http_response(writer, status, body):
    data = body.encode("utf-8")

    writer.write(
        (
            f"HTTP/1.1 {status}\r\n"
            "Content-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(data)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + data
    )

    await writer.drain()
    writer.close()
    await writer.wait_closed()


async def handle_http(reader, writer):
    try:
        request_line = await asyncio.wait_for(
            reader.readline(),
            timeout=10,
        )

        parts = (
            request_line.decode("latin-1")
            .strip()
            .split()
        )

        if len(parts) != 3:
            await http_response(
                writer,
                "400 Bad Request",
                "Bad request",
            )
            return

        method, path, _ = parts
        headers = {}

        while True:
            line = await reader.readline()

            if line in (b"\r\n", b"\n", b""):
                break

            decoded = line.decode("latin-1")

            if ":" in decoded:
                key, value = decoded.split(":", 1)
                headers[key.strip().lower()] = value.strip()

        if method == "GET" and path in (
            "/",
            "/health",
            "/healthz",
        ):
            await http_response(
                writer,
                "200 OK",
                "OK",
            )
            return

        if method != "POST" or path != "/telegram":
            await http_response(
                writer,
                "404 Not Found",
                "Not found",
            )
            return

        supplied_secret = headers.get(
            "x-telegram-bot-api-secret-token",
            "",
        )

        if supplied_secret != WEBHOOK_SECRET:
            await http_response(
                writer,
                "403 Forbidden",
                "Forbidden",
            )
            return

        content_length = int(
            headers.get("content-length", "0")
        )

        if content_length <= 0 or content_length > 1_000_000:
            await http_response(
                writer,
                "400 Bad Request",
                "Invalid body",
            )
            return

        body = await asyncio.wait_for(
            reader.readexactly(content_length),
            timeout=10,
        )

        data = json.loads(body.decode("utf-8"))

        telegram_update = Update.de_json(
            data,
            app.bot,
        )

        if telegram_update:
            await app.update_queue.put(telegram_update)

        await http_response(
            writer,
            "200 OK",
            "OK",
        )

    except Exception:
        log.exception("Error HTTP")

        try:
            await http_response(
                writer,
                "500 Internal Server Error",
                "Error",
            )
        except Exception:
            pass


async def main():
    if not WEBHOOK_SECRET:
        raise RuntimeError(
            "Falta TELEGRAM_WEBHOOK_SECRET"
        )

    await app.initialize()
    await app.start()

    server = await asyncio.start_server(
        handle_http,
        "0.0.0.0",
        PORT,
    )

    await app.bot.set_webhook(
        url=BASE_URL + "/telegram",
        secret_token=WEBHOOK_SECRET,
        allowed_updates=["message"],
    )

    log.info("Bot OTCharts iniciado.")
    log.info("Servidor HTTP en puerto %s", PORT)

    try:
        async with server:
            await server.serve_forever()

    finally:
        await app.bot.delete_webhook()
        await app.stop()
        await app.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
