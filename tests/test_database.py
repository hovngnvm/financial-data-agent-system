from unittest.mock import MagicMock
import pandas as pd
from src.database import DatabaseManager


def test_database_manager_ingest_df_append_maps_columns_and_timestamps(mocker):
    mock_client = MagicMock()
    mocker.patch("clickhouse_connect.get_client", return_value=mock_client)

    db_mgr = DatabaseManager()
    df = pd.DataFrame({
        "timestamp": ["2026-07-18 10:00:00"],
        "symbol": ["HPG"],
        "price": [28000.0],
        "sma_5": [27500.0],
        "rsi": [55.0],
        "macd": [10.0],
        "macd_signal": [8.0],
    })
    db_mgr.ingest_df(df, table_name="prices", mode="append")

    mock_client.insert_df.assert_called_once()
    table_arg, inserted_df = mock_client.insert_df.call_args.args
    assert table_arg == "prices"
    assert pd.api.types.is_datetime64_any_dtype(inserted_df["timestamp"])
    for col in ("SMA_5", "RSI", "MACD", "MACD_Signal"):
        assert col in inserted_df.columns


def test_database_manager_ingest_df_replace(mocker):
    mock_client = MagicMock()
    mocker.patch("clickhouse_connect.get_client", return_value=mock_client)

    db_mgr = DatabaseManager()
    df = pd.DataFrame({"symbol": ["HPG"], "price": [28000.0]})
    db_mgr.ingest_df(df, table_name="prices", mode="replace")

    mock_client.command.assert_called_once_with("TRUNCATE TABLE prices")
    mock_client.insert_df.assert_called_once()


def test_database_manager_ingest_df_empty(mocker):
    mock_client = MagicMock()
    mocker.patch("clickhouse_connect.get_client", return_value=mock_client)

    db_mgr = DatabaseManager()
    db_mgr.ingest_df(pd.DataFrame(), table_name="prices")
    mock_client.insert_df.assert_not_called()


def test_database_init_uses_datetime64_microseconds(mocker):
    mock_client = MagicMock()
    mocker.patch("clickhouse_connect.get_client", return_value=mock_client)

    db_mgr = DatabaseManager()
    db_mgr.init_db()

    commands = [call.args[0] for call in mock_client.command.call_args_list if call.args]
    assert any("timestamp DateTime64(6)" in cmd for cmd in commands)
