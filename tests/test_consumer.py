import asyncio
import importlib
import json
import sys
import types
import urllib.request
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
import pandas as pd
import pytest
from aiokafka import ConsumerRecord

from src.config import settings
from src.consumer import (
    PriceCacheManager,
    _run_consumer_loop,
    process_market_batch,
    process_news_batch,
)
from src.database import db_manager


def _make_record(topic: str, value: bytes, offset: int = 0) -> ConsumerRecord:
    return ConsumerRecord(
        topic=topic, partition=0, offset=offset, timestamp=1000 + offset, timestamp_type=0,
        key=None, value=value, checksum=None, serialized_key_size=0, serialized_value_size=len(value), headers=[],
    )


def _offline_cache() -> PriceCacheManager:
    cache = PriceCacheManager()
    cache._pinged = True
    cache.use_redis = False
    return cache


@pytest.fixture(autouse=True)
def mock_db_client(mocker):
    mock_client = MagicMock()
    mock_client.query_df.return_value = pd.DataFrame()
    mocker.patch("clickhouse_connect.get_client", return_value=mock_client)
    db_manager._client = mock_client
    yield mock_client
    db_manager._client = None


@pytest.mark.anyio
async def test_process_market_batch_success(mocker):
    mocker.patch("src.consumer.price_cache", _offline_cache())
    mock_ingest = mocker.patch.object(db_manager, "ingest_df")
    mocker.patch("src.consumer.tool_calculate_technical_indicators", side_effect=lambda df: df)

    mock_producer = AsyncMock()
    valid_payload = {
        "ingest_timestamp": "2026-07-18 11:00:00.000",
        "payload": {"symbol": "BTCUSDT", "price": 60000.0, "volume": 1.5},
    }
    msg = _make_record("finagent_bronze_market", json.dumps(valid_payload).encode("utf-8"), offset=12)

    await process_market_batch([msg], mock_producer)

    mock_ingest.assert_called_once()
    ingested_df = mock_ingest.call_args.kwargs["dataframe"]
    assert ingested_df["symbol"].iloc[0] == "BTCUSDT"
    assert ingested_df["price"].iloc[0] == 60000.0
    mock_producer.send_and_wait.assert_not_called()


@pytest.mark.anyio
async def test_process_market_batch_malformed_goes_to_dlq(mocker):
    mock_ingest = mocker.patch.object(db_manager, "ingest_df")
    mock_producer = AsyncMock()
    bad_msg = _make_record("finagent_bronze_market", b"invalid-json", offset=13)

    await process_market_batch([bad_msg], mock_producer)

    mock_ingest.assert_not_called()
    mock_producer.send_and_wait.assert_called_once_with(settings.topic_market_dlq, mocker.ANY)
    dlq_payload = mock_producer.send_and_wait.call_args.args[1]
    assert dlq_payload["offset"] == 13
    assert dlq_payload["original_topic"] == "finagent_bronze_market"
    assert "invalid-json" in dlq_payload["raw_payload"]


@pytest.mark.anyio
async def test_process_market_batch_db_error_raises_exception(mocker):
    mocker.patch("src.consumer.price_cache", _offline_cache())
    mocker.patch("src.consumer.tool_calculate_technical_indicators", side_effect=lambda df: df)
    mocker.patch.object(db_manager, "ingest_df", side_effect=Exception("DB Connection Timeout"))

    valid_payload = {
        "ingest_timestamp": "2026-07-18 11:00:00.000",
        "payload": {"symbol": "BTCUSDT", "price": 60000.0, "volume": 1.5},
    }
    msg = _make_record("finagent_bronze_market", json.dumps(valid_payload).encode("utf-8"), offset=14)

    with pytest.raises(Exception, match="DB Connection Timeout"):
        await process_market_batch([msg], AsyncMock())


@pytest.mark.anyio
async def test_price_cache_manager_in_memory_fallback(mock_db_client):
    cache = _offline_cache()
    mock_db_client.query_df.return_value = pd.DataFrame([{
        "timestamp": datetime.strptime("2026-07-18 10:00:00.000000", "%Y-%m-%d %H:%M:%S.%f"),
        "symbol": "ETHUSDT",
        "price": 3000.0,
        "volume": 10.0,
    }])

    new_records = [
        {"timestamp": "2026-07-18 10:01:00.000000", "symbol": "ETHUSDT", "price": 3010.0, "volume": 5.0},
        {"timestamp": "2026-07-18 10:02:00.000000", "symbol": "ETHUSDT", "price": 3020.0, "volume": 8.0},
    ]

    window = await cache.update_window("ETHUSDT", new_records)
    assert [r["price"] for r in window] == [3000.0, 3010.0, 3020.0]

    mock_db_client.query_df.reset_mock()
    more_records = [{"timestamp": "2026-07-18 10:03:00.000000", "symbol": "ETHUSDT", "price": 3030.0, "volume": 2.0}]
    window2 = await cache.update_window("ETHUSDT", more_records)
    assert len(window2) == 4 and window2[-1]["price"] == 3030.0
    mock_db_client.query_df.assert_not_called()


@pytest.mark.anyio
async def test_price_cache_manager_redis_error_falls_back_to_memory(mock_db_client):
    cache = PriceCacheManager()
    cache._pinged = True
    cache.use_redis = True
    cache.redis = MagicMock()
    cache.redis.zcard = AsyncMock(side_effect=RuntimeError("redis down"))
    mock_db_client.query_df.return_value = pd.DataFrame([{
        "timestamp": datetime.strptime("2026-07-18 10:00:00.000000", "%Y-%m-%d %H:%M:%S.%f"),
        "symbol": "HPG",
        "price": 28000.0,
        "volume": 500.0,
    }])

    history = await cache.get_history_window("HPG")
    assert cache.use_redis is False
    assert len(history) == 1 and history[0]["price"] == 28000.0


@pytest.mark.anyio
async def test_run_consumer_loop_commits_and_seeks_on_error(mocker):
    tp = MagicMock(topic="finagent_bronze_market", partition=0)
    rec100 = MagicMock(offset=100)
    rec101 = MagicMock(offset=101)

    mock_consumer = MagicMock()
    mock_consumer.start = AsyncMock()
    mock_consumer.stop = AsyncMock()
    mock_consumer.commit = AsyncMock()
    mock_consumer.seek = MagicMock()
    mock_consumer.getmany = AsyncMock(side_effect=[{tp: [rec100, rec101]}, asyncio.CancelledError()])
    mocker.patch("src.consumer.AIOKafkaConsumer", return_value=mock_consumer)
    mocker.patch("src.consumer.asyncio.sleep", new_callable=AsyncMock)

    with pytest.raises(asyncio.CancelledError):
        await _run_consumer_loop(
            topic="finagent_bronze_market", group_id="g1", max_records=10,
            batch_handler=AsyncMock(), producer=AsyncMock(), consumer_name="OkConsumer",
        )
    mock_consumer.commit.assert_awaited_once_with({tp: 102})
    mock_consumer.seek.assert_not_called()

    mock_consumer.commit.reset_mock()
    mock_consumer.getmany = AsyncMock(side_effect=[{tp: [rec100, rec101]}, asyncio.CancelledError()])
    mock_consumer.stop.reset_mock()
    with pytest.raises(asyncio.CancelledError):
        await _run_consumer_loop(
            topic="finagent_bronze_market", group_id="g1", max_records=10,
            batch_handler=AsyncMock(side_effect=RuntimeError("ClickHouse down")),
            producer=AsyncMock(), consumer_name="ErrConsumer",
        )
    mock_consumer.commit.assert_not_awaited()
    mock_consumer.seek.assert_called_once_with(tp, 100)
    mock_consumer.stop.assert_awaited_once()


@pytest.mark.anyio
async def test_process_market_batch_preserves_batches_larger_than_window(mocker):
    cache = _offline_cache()
    cache._in_memory_cache["SOL"] = [
        {"timestamp": f"2026-07-18 10:00:{i:02d}.000000", "symbol": "SOL", "price": 150.0 + i, "volume": 1.0}
        for i in range(5)
    ]
    mocker.patch("src.consumer.price_cache", cache)
    mock_ingest = mocker.patch.object(db_manager, "ingest_df")

    msgs = [
        _make_record(
            "finagent_bronze_market",
            json.dumps({
                "ingest_timestamp": f"2026-07-18 10:01:{i:02d}.000000",
                "payload": {"symbol": "SOL", "price": 160.0 + i, "volume": 2.0},
            }).encode("utf-8"),
            offset=200 + i,
        )
        for i in range(45)
    ]

    await process_market_batch(msgs, AsyncMock())

    mock_ingest.assert_called_once()
    ingested_df = mock_ingest.call_args.kwargs["dataframe"]
    assert len(ingested_df) == 45
    assert "_is_new" not in ingested_df.columns
    assert "RSI" in ingested_df.columns
    assert len(cache._in_memory_cache["SOL"]) == 30


@pytest.mark.anyio
async def test_process_news_batch_offloads_embedding_and_routes_malformed_to_dlq(mocker):
    mock_ingest = mocker.patch("src.consumer.vector_db_manager.ingest_data")
    spy_to_thread = mocker.spy(asyncio, "to_thread")

    good_raw = json.dumps({
        "ingest_timestamp": "2026-07-18 11:00:00.000000",
        "payload": {
            "title": "Lãi suất ngân hàng ổn định",
            "summary": "Ngân hàng Nhà nước giữ nguyên định hướng điều hành trong quý mới.",
            "link": "https://example.com/news/1",
        },
    }).encode("utf-8")
    await process_news_batch([_make_record("finagent_bronze_news", good_raw, offset=10)], AsyncMock())
    mock_ingest.assert_called_once()
    assert any(call.args and call.args[0] == mock_ingest for call in spy_to_thread.call_args_list)

    mock_ingest.reset_mock()
    mock_dlq_producer = AsyncMock()
    bad_msgs = [
        _make_record("finagent_bronze_news", b"bad-json", offset=11),
        _make_record("finagent_bronze_news", json.dumps({"payload": {"title": "only title"}}).encode("utf-8"), offset=12),
    ]
    await process_news_batch(bad_msgs, mock_dlq_producer)
    mock_ingest.assert_not_called()
    assert mock_dlq_producer.send_and_wait.await_count == 2
    assert all(call.args[0] == settings.topic_news_dlq for call in mock_dlq_producer.send_and_wait.call_args_list)


def test_producer_vnstock_price_normalization_and_rss_timeout(monkeypatch):
    if "feedparser" not in sys.modules:
        monkeypatch.setitem(
            sys.modules,
            "feedparser",
            types.SimpleNamespace(parse=lambda raw: {"raw": raw, "entries": []}),
        )

    producer = importlib.import_module("src.producer")
    assert producer.normalize_vnstock_price(28.5) == 28500.0
    assert producer.normalize_vnstock_price(28500.0) == 28500.0

    captured = {}

    class DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"<rss></rss>"

    def fake_urlopen(req, timeout=None):
        captured["timeout"] = timeout
        return DummyResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    parsed = producer._fetch_rss_feed("https://example.com/rss")
    assert captured["timeout"] == producer.RSS_REQUEST_TIMEOUT_SECONDS
    assert parsed["raw"] == b"<rss></rss>"
