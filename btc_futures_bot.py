"""
╔══════════════════════════════════════════════════════════════════╗
║     BOT TRADING ALGORÍTMICO - BTC/USDT Futuros Perpetuos        ║
║     Estrategia: EMA Crossover + ATR Dynamic Stop-Loss            ║
║     Timeframe: 4h | Apalancamiento: x3-x5 | Modo: Hedge         ║
╚══════════════════════════════════════════════════════════════════╝

ADVERTENCIA: Este bot opera con dinero real. Úsalo bajo tu propio
riesgo. Siempre prueba primero en modo TESTNET antes de producción.

REQUISITOS:
    pip install python-binance pandas pandas-ta python-dotenv

CONFIGURACIÓN:
    Crea un archivo .env con:
        BINANCE_API_KEY=tu_api_key
        BINANCE_API_SECRET=tu_api_secret
        TESTNET=true   # Cambiar a false para producción
"""

import os
import time
import logging
from datetime import datetime
from dotenv import load_dotenv
import pandas as pd
import pandas_ta as ta
from binance.client import Client
from binance.enums import *
from binance.exceptions import BinanceAPIException

# ─────────────────────────────────────────────
#  CONFIGURACIÓN
# ─────────────────────────────────────────────
load_dotenv()

# Credenciales
API_KEY    = os.getenv("BINANCE_API_KEY", "")
API_SECRET = os.getenv("BINANCE_API_SECRET", "")
TESTNET    = os.getenv("TESTNET", "true").lower() == "true"

# Parámetros de la estrategia
SYMBOL        = "BTCUSDT"
INTERVAL      = Client.KLINE_INTERVAL_4HOUR   # 4h swing
LEVERAGE      = 5                              # x3-x5 (ajustable)
RISK_PCT      = 0.01                           # 1% del capital por operación
ATR_PERIOD    = 14                             # Período ATR para stop-loss
ATR_MULTIPLIER = 2.0                           # Stop = ATR * multiplicador
EMA_FAST      = 21                             # EMA rápida
EMA_SLOW      = 55                             # EMA lenta
EMA_TREND     = 200                            # EMA de tendencia principal
RSI_PERIOD    = 14                             # Filtro RSI
RSI_OVERBOUGHT = 70
RSI_OVERSOLD   = 30
LOOP_INTERVAL  = 60 * 30                       # Revisar cada 30 minutos

# ─────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("bot_trading.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  CLIENTE BINANCE
# ─────────────────────────────────────────────
def crear_cliente() -> Client:
    client = Client(API_KEY, API_SECRET, testnet=TESTNET)
    if TESTNET:
        client.FUTURES_URL = "https://testnet.binancefuture.com/fapi"
        log.warning("⚠️  Modo TESTNET activado — no hay dinero real en riesgo")
    else:
        log.warning("🔴 Modo PRODUCCIÓN — operaciones con dinero real")
    return client


# ─────────────────────────────────────────────
#  DATOS DE MERCADO
# ─────────────────────────────────────────────
def obtener_klines(client: Client, limit: int = 300) -> pd.DataFrame:
    """Obtiene velas históricas y calcula indicadores."""
    klines = client.futures_klines(
        symbol=SYMBOL,
        interval=INTERVAL,
        limit=limit
    )
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df.set_index("timestamp", inplace=True)

    # ── Indicadores ──────────────────────────
    df["ema_fast"]  = ta.ema(df["close"], length=EMA_FAST)
    df["ema_slow"]  = ta.ema(df["close"], length=EMA_SLOW)
    df["ema_trend"] = ta.ema(df["close"], length=EMA_TREND)
    df["atr"]       = ta.atr(df["high"], df["low"], df["close"], length=ATR_PERIOD)
    df["rsi"]       = ta.rsi(df["close"], length=RSI_PERIOD)

    return df.dropna()


# ─────────────────────────────────────────────
#  SEÑALES DE TRADING
# ─────────────────────────────────────────────
def generar_senal(df: pd.DataFrame) -> str:
    """
    Lógica de señal:
      LONG  → EMA21 cruza arriba de EMA55 + precio > EMA200 + RSI < 70
      SHORT → EMA21 cruza abajo de EMA55 + precio < EMA200 + RSI > 30
      HOLD  → ninguna condición cumplida
    """
    curr = df.iloc[-1]
    prev = df.iloc[-2]

    precio    = curr["close"]
    ema_fast  = curr["ema_fast"]
    ema_slow  = curr["ema_slow"]
    ema_trend = curr["ema_trend"]
    rsi       = curr["rsi"]

    cruce_alcista = (prev["ema_fast"] <= prev["ema_slow"]) and (ema_fast > ema_slow)
    cruce_bajista = (prev["ema_fast"] >= prev["ema_slow"]) and (ema_fast < ema_slow)

    if cruce_alcista and precio > ema_trend and rsi < RSI_OVERBOUGHT:
        return "LONG"
    elif cruce_bajista and precio < ema_trend and rsi > RSI_OVERSOLD:
        return "SHORT"
    return "HOLD"


# ─────────────────────────────────────────────
#  GESTIÓN DE CUENTA Y POSICIONES
# ─────────────────────────────────────────────
def obtener_balance(client: Client) -> float:
    """Retorna el balance disponible en USDT."""
    account = client.futures_account()
    for asset in account["assets"]:
        if asset["asset"] == "USDT":
            return float(asset["availableBalance"])
    return 0.0


def obtener_posicion_activa(client: Client) -> dict | None:
    """Retorna la posición abierta en BTCUSDT, si existe."""
    posiciones = client.futures_position_information(symbol=SYMBOL)
    for pos in posiciones:
        if float(pos["positionAmt"]) != 0:
            return pos
    return None


def calcular_cantidad(client: Client, precio: float, atr: float) -> float:
    """
    Calcula el tamaño de la posición basado en:
      - % del capital a arriesgar (RISK_PCT)
      - Stop-loss definido por ATR
    """
    balance   = obtener_balance(client)
    riesgo    = balance * RISK_PCT
    stop_dist = atr * ATR_MULTIPLIER
    cantidad  = (riesgo * LEVERAGE) / stop_dist

    # Redondear a 3 decimales (precisión de BTC en Binance)
    cantidad = round(cantidad, 3)
    log.info(f"💰 Balance: {balance:.2f} USDT | Riesgo: {riesgo:.2f} USDT | Qty: {cantidad} BTC")
    return cantidad


# ─────────────────────────────────────────────
#  ÓRDENES
# ─────────────────────────────────────────────
def configurar_apalancamiento(client: Client):
    """Configura el apalancamiento y modo hedge."""
    try:
        client.futures_change_leverage(symbol=SYMBOL, leverage=LEVERAGE)
        client.futures_change_margin_type(symbol=SYMBOL, marginType="ISOLATED")
        log.info(f"⚙️  Apalancamiento x{LEVERAGE} configurado (margen aislado)")
    except BinanceAPIException as e:
        # El margen ya puede estar configurado
        log.debug(f"Config apalancamiento: {e.message}")


def abrir_long(client: Client, cantidad: float, precio: float, atr: float):
    """Abre posición LONG con stop-loss dinámico."""
    stop_price = round(precio - (atr * ATR_MULTIPLIER), 2)
    take_profit = round(precio + (atr * ATR_MULTIPLIER * 2), 2)  # RR 1:2

    log.info(f"🟢 LONG | Entrada: {precio} | SL: {stop_price} | TP: {take_profit} | Qty: {cantidad}")

    # Orden de mercado
    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_BUY,
        type=ORDER_TYPE_MARKET,
        quantity=cantidad
    )

    # Stop-Loss
    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_SELL,
        type=FUTURE_ORDER_TYPE_STOP_MARKET,
        stopPrice=stop_price,
        closePosition=True
    )

    # Take-Profit
    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_SELL,
        type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
        stopPrice=take_profit,
        closePosition=True
    )


def abrir_short(client: Client, cantidad: float, precio: float, atr: float):
    """Abre posición SHORT con stop-loss dinámico."""
    stop_price  = round(precio + (atr * ATR_MULTIPLIER), 2)
    take_profit = round(precio - (atr * ATR_MULTIPLIER * 2), 2)  # RR 1:2

    log.info(f"🔴 SHORT | Entrada: {precio} | SL: {stop_price} | TP: {take_profit} | Qty: {cantidad}")

    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_SELL,
        type=ORDER_TYPE_MARKET,
        quantity=cantidad
    )

    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_BUY,
        type=FUTURE_ORDER_TYPE_STOP_MARKET,
        stopPrice=stop_price,
        closePosition=True
    )

    client.futures_create_order(
        symbol=SYMBOL,
        side=SIDE_BUY,
        type=FUTURE_ORDER_TYPE_TAKE_PROFIT_MARKET,
        stopPrice=take_profit,
        closePosition=True
    )


def cerrar_posicion(client: Client, posicion: dict):
    """Cierra una posición abierta completamente."""
    amt = float(posicion["positionAmt"])
    side = SIDE_SELL if amt > 0 else SIDE_BUY
    cantidad = abs(amt)

    client.futures_create_order(
        symbol=SYMBOL,
        side=side,
        type=ORDER_TYPE_MARKET,
        quantity=cantidad,
        reduceOnly=True
    )
    log.info(f"⬛ Posición cerrada | {cantidad} BTC")


# ─────────────────────────────────────────────
#  LOOP PRINCIPAL
# ─────────────────────────────────────────────
def run():
    log.info("=" * 60)
    log.info("  BOT INICIADO — BTC/USDT Futuros | Estrategia EMA+ATR")
    log.info("=" * 60)

    client = crear_cliente()
    configurar_apalancamiento(client)

    while True:
        try:
            hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log.info(f"🔄 Ciclo: {hora}")

            df        = obtener_klines(client)
            senal     = generar_senal(df)
            precio    = df.iloc[-1]["close"]
            atr       = df.iloc[-1]["atr"]
            rsi       = df.iloc[-1]["rsi"]
            ema_fast  = df.iloc[-1]["ema_fast"]
            ema_slow  = df.iloc[-1]["ema_slow"]

            log.info(
                f"📊 Precio: {precio:.2f} | EMA21: {ema_fast:.2f} | "
                f"EMA55: {ema_slow:.2f} | ATR: {atr:.2f} | RSI: {rsi:.1f} | "
                f"Señal: {senal}"
            )

            posicion = obtener_posicion_activa(client)

            if senal == "HOLD":
                log.info("⏸️  Sin señal — esperando...")

            elif senal == "LONG":
                if posicion and float(posicion["positionAmt"]) < 0:
                    log.info("🔄 Cerrando SHORT antes de abrir LONG")
                    cerrar_posicion(client, posicion)
                    time.sleep(2)
                    posicion = None

                if not posicion:
                    cantidad = calcular_cantidad(client, precio, atr)
                    if cantidad > 0:
                        abrir_long(client, cantidad, precio, atr)
                else:
                    log.info("✅ Ya en LONG — manteniendo posición")

            elif senal == "SHORT":
                if posicion and float(posicion["positionAmt"]) > 0:
                    log.info("🔄 Cerrando LONG antes de abrir SHORT")
                    cerrar_posicion(client, posicion)
                    time.sleep(2)
                    posicion = None

                if not posicion:
                    cantidad = calcular_cantidad(client, precio, atr)
                    if cantidad > 0:
                        abrir_short(client, cantidad, precio, atr)
                else:
                    log.info("✅ Ya en SHORT — manteniendo posición")

        except BinanceAPIException as e:
            log.error(f"❌ Error Binance API: {e.status_code} - {e.message}")
        except Exception as e:
            log.error(f"❌ Error inesperado: {e}", exc_info=True)

        log.info(f"💤 Próximo ciclo en {LOOP_INTERVAL // 60} minutos...\n")
        time.sleep(LOOP_INTERVAL)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    run()
