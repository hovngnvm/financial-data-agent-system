import asyncio
import json
import urllib.request
from datetime import datetime
import websockets
import feedparser
from aiokafka import AIOKafkaProducer

import vnstock
from vnstock import Quote

setup_api_key = getattr(vnstock, "setup_api_key", None)
if setup_api_key is None:
    from vnstock.core import setup_api_key

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_SEEN_NEWS_CACHE: int = 5000
VNSTOCK_POLL_INTERVAL_SECONDS: int = 4
VNSTOCK_RATE_LIMIT_BACKOFF_SECONDS: int = 30
VNSTOCK_THOUSAND_UNIT_THRESHOLD: float = 1000.0
RSS_POLL_INTERVAL_SECONDS: int = 15
RSS_REQUEST_TIMEOUT_SECONDS: int = 10
RETRY_BACKOFF_SECONDS: int = 5

BINANCE_STREAMS: str = "btcusdt@trade/ethusdt@trade"
BINANCE_WS_URL: str = f"wss://stream.binance.com:9443/stream?streams={BINANCE_STREAMS}"
CRYPTO_SYMBOL_NORMALIZE: dict[str, str] = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}

FINANCIAL_RSS_FEEDS: list[str] = [
    "https://cafef.vn/thi-truong-chung-khoan.rss",
    "https://cafef.vn/kinh-te-vi-mo.rss",
    "https://cafef.vn/doanh-nghiep.rss",
    "https://vietstock.vn/rss/tin-moi-nhat.rss",
    "https://vnexpress.net/rss/kinh-doanh.rss"
]


def normalize_vnstock_price(raw_price: float) -> float:
    """Convert thousand-VND stock quotes (e.g. 28.5 from KBS) to full VND (28500.0)."""
    price = float(raw_price)
    if 0.0 < price < VNSTOCK_THOUSAND_UNIT_THRESHOLD:
        return round(price * 1000.0, 2)
    return price


def _fetch_rss_feed(url: str, timeout: int = RSS_REQUEST_TIMEOUT_SECONDS):
    """Download an RSS feed with an explicit socket timeout and parse it."""
    req = urllib.request.Request(url, headers={"User-Agent": "FinAgent-RSS/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    return feedparser.parse(raw_bytes)

async def get_producer() -> AIOKafkaProducer:
    """Create and start an async Kafka producer."""
    producer = AIOKafkaProducer(
        bootstrap_servers=settings.kafka_broker,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    await producer.start()
    return producer

async def stream_binance_websocket(producer: AIOKafkaProducer) -> None:
    """Read live trades from the Binance WebSocket stream."""
    logger.info("Opening live WebSocket connection to Binance Trade Stream...")
    
    while True:
        try:
            async with websockets.connect(BINANCE_WS_URL) as ws:
                while True:
                    msg = await ws.recv()
                    data = json.loads(msg)
                    
                    trade_data = data.get('data', data)
                    raw_symbol = str(trade_data['s']).upper()
                    payload = {
                        "ingest_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                        "data_source": "binance_websocket_live",
                        "asset_class": "CRYPTO",
                        "payload": {
                            "symbol": CRYPTO_SYMBOL_NORMALIZE.get(raw_symbol, raw_symbol),
                            "price": float(trade_data['p']),
                            "volume": float(trade_data['q'])
                        }
                    }
                    await producer.send_and_wait(settings.topic_market, payload)
                    
        except websockets.exceptions.ConnectionClosed:
            logger.warning("Binance WS connection lost. Reconnecting in %ss...", RETRY_BACKOFF_SECONDS)
            await asyncio.sleep(RETRY_BACKOFF_SECONDS)
        except Exception as e:
            logger.error(f"Binance WS stream error: {e}")
            await asyncio.sleep(RETRY_BACKOFF_SECONDS)

async def stream_vnstock_polling(producer: AIOKafkaProducer) -> None:
    """Poll stock price updates from the vnstock Quote API with rate-limit backoff."""
    logger.info("Initializing REST API Polling stream via vnstock...")
    
    if setup_api_key and settings.vnstock_api_key:
        try:
            setup_api_key(settings.vnstock_api_key)
            logger.info("Configured Vnstock API Key from environment.")
        except Exception as e:
            logger.debug(f"Vnstock setup_api_key skipped: {e}")
    
    tracked_symbols = settings.tracked_stock_symbols
    sym_idx = 0
    while True:
        sym = tracked_symbols[sym_idx % len(tracked_symbols)]
        sym_idx += 1
        try:
            df = await asyncio.to_thread(lambda s=sym: Quote(symbol=s, source="kbs").intraday())
            if df is not None and not df.empty:
                latest_row = df.iloc[0]
                normalized_price = normalize_vnstock_price(latest_row['price'])
                payload = {
                    "ingest_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                    "data_source": "vnstock_kbs_intraday",
                    "asset_class": "STOCK",
                    "payload": {
                        "symbol": sym,
                        "price": normalized_price,
                        "volume": float(latest_row['volume'])
                    }
                }
                await producer.send_and_wait(settings.topic_market, payload)
                logger.debug(f"Streamed live tick for {sym}: {normalized_price}")
            await asyncio.sleep(VNSTOCK_POLL_INTERVAL_SECONDS)
        except Exception as e:
            logger.warning(f"API rate limit or error for {sym}: {e}. Backing off {VNSTOCK_RATE_LIMIT_BACKOFF_SECONDS}s...")
            await asyncio.sleep(VNSTOCK_RATE_LIMIT_BACKOFF_SECONDS)

async def stream_rss_news_feeds(producer: AIOKafkaProducer) -> None:
    """Poll financial news entries from the configured RSS feeds."""
    logger.info("Starting live listener for financial RSS feeds...")
    
    seen_guids: dict[str, bool] = {}
    
    while True:
        try:
            for url in FINANCIAL_RSS_FEEDS:
                feed = await asyncio.to_thread(_fetch_rss_feed, url)
                for entry in feed.entries[:3]:
                    guid = entry.get('id', entry.get('link', ''))
                    if guid and guid not in seen_guids:
                        seen_guids[guid] = True
                        if len(seen_guids) > MAX_SEEN_NEWS_CACHE:
                            seen_guids.pop(next(iter(seen_guids)))
                        
                        payload = {
                            "ingest_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                            "data_source": "rss_financial_feed",
                            "payload": {
                                "title": entry.get('title', ''),
                                "summary": entry.get('summary', entry.get('description', '')),
                                "link": entry.get('link', ''),
                                "published": entry.get('published', datetime.now().strftime("%Y-%m-%d"))
                            }
                        }
                        await producer.send_and_wait(settings.topic_news, payload)
            await asyncio.sleep(RSS_POLL_INTERVAL_SECONDS)
        except Exception as e:
            logger.error(f"RSS news stream error: {e}")
            await asyncio.sleep(RETRY_BACKOFF_SECONDS)

async def main() -> None:
    producer = await get_producer()
    try:
        await asyncio.gather(
            stream_binance_websocket(producer),
            stream_vnstock_polling(producer),
            stream_rss_news_feeds(producer)
        )
    finally:
        await producer.stop()

if __name__ == "__main__":
    asyncio.run(main())