
 
import asyncio
import json
import logging
import os
import time

from otcharts import Client
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)

# ==================================================
# CONFIGURACION
# ==================================================

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OTCHARTS_KEY = os.environ["OTCHARTS_API_KEY"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]
BASE_URL = os.environ["RENDER_EXTERNAL_URL"].rstrip("/")
PORT = int(os.environ.get("PORT", "10000"))

VENUE = "quotex"
TIMEFRAMES = {"M1": 60, "M5": 300, "M10": 600}
CANDLE_LIMIT = 120
MAX_SYMBOLS = 5
ANALYSIS_SECONDS = 60

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

client = None
analysis_lock = asyncio.Lock()


# ==================================================
# OTCHARTS
# ==================================================

def get_client():
    global client
    if client is None:
        if not OTCHARTS_KEY:
            raise RuntimeError("Falta OTCHARTS_API_KEY")
        client = Client()
    return client


def field(item, name, default=None):
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def get_usage():
    return get_client().usage()


def get_symbols():
    return get_client().symbols(VENUE)


def get_candles(symbol, timeframe):
    return get_client().candles(
        VENUE,
        symbol,
        tf=TIMEFRAMES[timeframe],
        limit=CANDLE_LIMIT,
    )


# ==================================================
# INDICADORES TECNICOS
# ==================================================

def ema(values, period):
    if len(values) < period:
        return None

    result = sum(values[:period]) / period
    multiplier = 2 / (period + 1)

    for value in values[period:]:
        result = (
            value * multiplier
            + result * (1 - multiplier)
        )

    return result


def rsi(values, period=14):
    if len(values) <= period:
        return None

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    gains = [max(x, 0) for x in changes]
    losses = [max(-x, 0) for x in changes]

    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period

    if avg_loss == 0:
        return 100.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(values):
    fast = ema(values, 12)
    slow = ema(values, 26)

    if fast is None or slow is None:
        return None

    return fast - slow


def analyze_candles(candles):
    closes = []

    for candle in candles:
        try:
            closes.append(float(field(candle, "close")))
        except (TypeError, ValueError):
            continue

    if len(closes) < 35:
        return None

    score = 0
    reasons = []

    ema9 = ema(closes, 9)
    ema21 = ema(closes, 21)
    current_rsi = rsi(closes)
    current_macd = macd(closes)

    # Tendencia EMA
    if ema9 > ema21:
        score += 1
        reasons.append("EMA alcista")
    elif ema9 < ema21:
        score -= 1
        reasons.append("EMA bajista")

    # RSI
    if current_rsi is not None:
        if 50 < current_rsi < 70:
            score += 1
            reasons.append("RSI alcista")
        elif 30 < current_rsi < 50:
            score -= 1
            reasons.append("RSI bajista")

    # MACD
    if current_macd is not None:
        if current_macd > 0:
            score += 1
            reasons.append("MACD positivo")
        elif current_macd < 0:
            score -= 1
            reasons.append("MACD negativo")

    # Momentum de precio
    if closes[-1] > closes[-2] > closes[-3]:
        score += 1
        reasons.append("Momentum alcista")
    elif closes[-1] < closes[-2] < closes[-3]:
        score -= 1
        reasons.append("Momentum bajista")

    # Estructura de máximos y mínimos
    if closes[-1] > closes[-5]:
        score += 1
        reasons.append("Precio sobre nivel anterior")
    elif closes[-1] < closes[-5]:
        score -= 1
        reasons.append("Precio bajo nivel anterior")

    return {
        "score": score,
        "rsi": current_rsi,
        "price": closes[-1],
        "reasons": reasons,
    }


# ==================================================
# ANALISIS DE CADA PAREJA
# ==================================================

async def analyze_asset(symbol):
    tasks = {
        tf: asyncio.to_thread(get_candles, symbol, tf)
        for tf in TIMEFRAMES
    }

    responses = await asyncio.gather(
        *tasks.values(),
        return_exceptions=True,
    )

    results = {}

    for tf, response in zip(tasks.keys(), responses):
        if isinstance(response, Exception):
            logger.warning(
                "Error en %s %s: %s",
                symbol,
                tf,
                response,
            )
            return None

        result = analyze_candles(response)

        if result is None:
            return None

        results[tf] = result

    weighted_score = (
        results["M10"]["score"] * 3
        + results["M5"]["score"] * 2
        + results["M1"]["score"]
    )

    direction = None

    if weighted_score >= 5 and results["M10"]["score"] >= 1:
        direction = "CALL 🟢"
    elif weighted_score <= -5 and results["M10"]["score"] <= -1:
        direction = "PUT 🔴"

    return {
        "symbol": symbol,
        "score": weighted_score,
        "direction": direction,
        "results": results,
    }


# ==================================================
# ESCANEO DE INSTRUMENTOS
# ==================================================

async def run_scan(progress):
    try:
        # usage() no consume consultas.
        usage = await asyncio.to_thread(get_usage)
        remaining = int(field(usage, "remaining", 0))

        # symbols() consume una consulta.
        if remaining < 4:
            return {
                "error": "No quedan consultas suficientes para analizar una pareja."
            }

        instruments = await asyncio.to_thread(get_symbols)

        available = []

        for item in instruments:
            symbol = field(item, "symbol")
            is_open = field(item, "open")
            payout = field(item, "payout")

            if not symbol:
                continue

            if not str(symbol).lower().endswith("_otc"):
                continue

            # Solo instrumentos confirmados como abiertos.
            if is_open is not True:
                continue

            available.append({
                "symbol": str(symbol),
                "payout": payout,
            })

        if not available:
            return {
                "error": "OTCharts no encontró parejas OTC abiertas para operar."
            }

        # En caso de que OTCharts proporcione payout,
        # ordenar por el mayor. Si no, no inventarlo.
        if all(
            isinstance(item["payout"], (int, float))
            for item in available
        ):
            available.sort(
                key=lambda item: item["payout"],
                reverse=True,
            )

        # Una consulta para symbols y tres por pareja.
        max_assets = min(
            MAX_SYMBOLS,
            (remaining - 1) // 3,
            len(available),
        )

        selected = available[:max_assets]
        results = []

        for index, item in enumerate(selected, start=1):
            symbol = item["symbol"]

            progress["pair"] = symbol
            progress["position"] = index
            progress["total"] = len(selected)
            progress["phase"] = "Consultando M1, M5 y M10"

            result = await analyze_asset(symbol)

            if result:
                result["payout"] = item["payout"]
                results.append(result)

        candidates = [
            item for item in results
            if item["direction"] is not None
        ]

        candidates.sort(
            key=lambda item: abs(item["score"]),
            reverse=True,
        )

        progress["phase"] = "Análisis de datos completado"

        return {
            "scanned": len(selected),
            "results": results,
            "candidates": candidates,
        }

    except Exception as error:
        logger.exception("Error de OTCharts")
        return {"error": str(error)}


# ==================================================
# COMANDOS TELEGRAM
# ==================================================

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🤖 BOT QUOTEX OTC M10\n\n"
        "Proveedor de datos: OTCharts\n"
        "Períodos: M1, M5 y M10\n\n"
        "Comandos:\n"
        "/analizar - Análisis de 60 segundos\n"
        "/estado - Estado y consultas disponibles\n\n"
        "El bot genera señales informativas. "
        "No ejecuta operaciones."
    )


async def estado_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        usage = await asyncio.to_thread(get_usage)

        used = field(usage, "used", "No disponible")
        quota = field(usage, "quota", "No disponible")
        remaining = field(usage, "remaining", "No disponible")
        quota_per = field(usage, "quota_per", "No disponible")

        await update.message.reply_text(
            "🟢 ESTADO DEL BOT\n\n"
            "Proveedor: OTCharts\n"
            "Mercado: Quotex\n"
            f"Consultas usadas: {used}\n"
            f"Consultas disponibles: {remaining}\n"
            f"Límite: {quota}\n"
            f"Período: {quota_per}"
        )

    except Exception as error:
        logger.exception("Error en /estado")
        await update.message.reply_text(
            f"⚠️ No se pudo consultar OTCharts: {error}"
        )


async def analizar_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if analysis_lock.locked():
        await update.message.reply_text(
            "⏳ Ya hay un análisis en curso. Espera a que termine."
        )
        return

    async with analysis_lock:
        progress = {
            "pair": "Preparando instrumentos",
            "position": 0,
            "total": 0,
            "phase": "Conectando con OTCharts",
        }

        status = await update.message.reply_text(
            "🔎 INICIANDO ANÁLISIS OTC\n"
            "⏱️ Tiempo: 60 segundos"
        )

        start_time = time.monotonic()
        scan_task = asyncio.create_task(run_scan(progress))

        # El análisis dura 60 segundos exactos desde el inicio.
        for remaining in range(55, -1, -5):
            await asyncio.sleep(5)

            elapsed = int(time.monotonic() - start_time)
            pair = progress["pair"]

            if progress["total"]:
                pair_line = (
                    f"Pareja: {pair}\n"
                    f"Progreso: {progress['position']}/"
                    f"{progress['total']}\n"
                )
            else:
                pair_line = f"Estado: {pair}\n"

            if scan_task.done():
                phase = "Datos recibidos; esperando el cierre del análisis"
            else:
                phase = progress["phase"]

            try:
                await status.edit_text(
                    "🔎 ANALIZANDO QUOTEX OTC\n\n"
                    f"⏱️ Tiempo restante: {remaining} segundos\n"
                    f"{pair_line}"
                    f"📊 {phase}\n"
                    "Períodos: M1 · M5 · M10"
                )
            except Exception:
                logger.warning("No se pudo actualizar el contador")

        if not scan_task.done():
            scan_task.cancel()

            await status.edit_text(
                "⚠️ El análisis superó los 60 segundos.\n\n"
                "No se generó ninguna señal porque los datos "
                "no llegaron a tiempo."
            )
            return

        try:
            report = scan_task.result()
        except Exception as error:
            logger.exception("Error finalizando análisis")
            await status.edit_text(
                f"⚠️ Error al finalizar el análisis: {error}"
            )
            return

        if report.get("error"):
            await status.edit_text(
                "⚠️ NO SE PUDO COMPLETAR EL ANÁLISIS\n\n"
                f"{report['error']}\n\n"
                "No se inventaron datos ni señales."
            )
            return

        candidates = report["candidates"]

        if not candidates:
            await status.edit_text(
                "📊 ANÁLISIS TERMINADO\n\n"
                f"Parejas analizadas: {report['scanned']}\n"
                "Períodos: M1 · M5 · M10\n\n"
                "⚪ SIN SEÑAL CONFIRMADA\n\n"
                "Los indicadores no mostraron suficiente "
                "confluencia. No se recomienda forzar una entrada."
            )
            return

        best = candidates[0]
        data = best["results"]

        message = (
            "📊 SEÑAL TÉCNICA DETECTADA\n\n"
            f"💱 Pareja: {best['symbol']}\n"
            f"📍 Dirección: {best['direction']}\n"
            "⏱️ Período principal: M10\n"
            f"📈 Puntuación técnica: {abs(best['score'])}/18\n"
        )

        payout = best.get("payout")

        if isinstance(payout, (int, float)):
            message += f"💰 Payout informado: {payout}%\n"
        else:
            message += "💰 Payout: no disponible en tu plan\n"

        message += "\nCONFIRMACIONES:\n"

        for tf in ("M10", "M5", "M1"):
            item = data[tf]
            message += (
                f"\n{tf}: puntuación {item['score']}\n"
                f"RSI: {item['rsi']:.1f}\n"
                f"Precio: {item['price']}\n"
            )

        message += (
            "\n⚠️ Esta es una señal técnica informativa, "
            "no una garantía de resultado.\n"
            "Verifica el precio y la apertura de la pareja "
            "en Quotex antes de decidir."
        )

        await status.edit_text(message)


# ==================================================
# SERVIDOR HTTP PARA RENDER
# ==================================================

async def http_reply(writer, status, body=""):
    data = body.encode("utf-8")

    header = (
        f"HTTP/1.1 {status}\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(data)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    )

    writer.write(header.encode("utf-8") + data)
    await writer.drain()
    writer.close()

    try:
        await writer.wait_closed()
    except Exception:
        pass


async def handle_http(reader, writer, application):
    try:
        raw_headers = await asyncio.wait_for(
            reader.readuntil(b"\r\n\r\n"),
            timeout=10,
        )

        lines = raw_headers.decode("iso-8859-1").split("\r\n")
        request = lines[0].split()

        if len(request) < 2:
            await http_reply(writer, "400 Bad Request")
            return

        method, path = request[0], request[1]
        headers = {}

        for line in lines[1:]:
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()

        if method == "GET" and path in ("/", "/health"):
            await http_reply(writer, "200 OK", "Bot activo")
            return

        if method != "POST" or path != "/telegram":
            await http_reply(writer, "404 Not Found", "Not found")
            return

        secret = headers.get(
            "x-telegram-bot-api-secret-token",
            "",
        )

        if secret != WEBHOOK_SECRET:
            await http_reply(writer, "403 Forbidden", "Forbidden")
            return

        length = int(headers.get("content-length", "0"))

        if length <= 0 or length > 1_000_000:
            await http_reply(writer, "400 Bad Request", "Invalid body")
            return

        body = await asyncio.wait_for(
            reader.readexactly(length),
            timeout=15,
        )

        payload = json.loads(body.decode("utf-8"))

        telegram_update = Update.de_json(
            payload,
            application.bot,
        )

        await application.process_update(telegram_update)

        await http_reply(writer, "200 OK", "OK")

    except Exception:
        logger.exception("Error en el servidor HTTP")

        try:
            await http_reply(
                writer,
                "500 Internal Server Error",
                "Internal error",
            )
        except Exception:
            pass


# ==================================================
# ARRANQUE
# ==================================================

async def main():
    required = (
        TOKEN,
        OTCHARTS_KEY,
        WEBHOOK_SECRET,
        BASE_URL,
    )

    if not all(required):
        raise RuntimeError("Falta una variable de entorno obligatoria.")

    application = (
        Application.builder()
        .token(TOKEN)
        .build()
    )

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("estado", estado_command))
    application.add_handler(CommandHandler("analizar", analizar_command))

    await application.initialize()
    await application.start()

    await application.bot.set_webhook(
        url=f"{BASE_URL}/telegram",
        secret_token=WEBHOOK_SECRET,
        allowed_updates=["message"],
    )

    server = await asyncio.start_server(
        lambda reader, writer: handle_http(
            reader,
            writer,
            application,
        ),
        host="0.0.0.0",
        port=PORT,
    )

    logger.info("Bot iniciado.")
    logger.info("Servidor escuchando en puerto %s", PORT)

    try:
        async with server:
            await server.serve_forever()
    finally:
        server.close()
        await server.wait_closed()
        await application.stop()
        await application.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
