from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use('Agg')  # Headless backend for server environments
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from qdrant_client.models import Prefetch, FusionQuery, Fusion

from src.database import db_manager
from src.vector_db import vector_db_manager
from src.config import settings
from src.utils.logger import get_logger

DEFAULT_PRICES_LIMIT: int = settings.default_prices_limit
RAG_PREFETCH_LIMIT: int = 10
RERANK_SCORE_THRESHOLD: float = 0.1
MAX_RETRIEVED_DOCS: int = 2
SMA_FAST_PERIOD: int = 5
SMA_SLOW_PERIOD: int = 20
RSI_PERIOD: int = 14
MACD_FAST_SPAN: int = 12
MACD_SLOW_SPAN: int = 26
MACD_SIGNAL_SPAN: int = 9

logger = get_logger(__name__)

CRYPTO_TICKER_ALIASES: dict[str, tuple[str, ...]] = {
    "BTC": ("BTC", "BTCUSDT"),
    "BTCUSDT": ("BTC", "BTCUSDT"),
    "ETH": ("ETH", "ETHUSDT"),
    "ETHUSDT": ("ETH", "ETHUSDT"),
}


def _query_ticker_data(ticker: str, columns: str, limit: int) -> tuple[list[dict[str, Any]], str | None]:
    try:
        upper_ticker = ticker.upper().strip()
        symbols = CRYPTO_TICKER_ALIASES.get(upper_ticker, (upper_ticker,))
        df = db_manager.client.query_df(
            f"SELECT {columns} FROM {settings.table_prices} FINAL WHERE upper(symbol) IN %(symbols)s ORDER BY timestamp DESC LIMIT %(limit)s",
            parameters={"symbols": symbols, "limit": limit},
        )
        if df.empty:
            return [], None
        df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        return df.to_dict(orient='records'), None
    except Exception as e:
        logger.error(f"Error in ticker query ({columns}): {e}")
        return [], str(e)

def tool_get_ticker_prices(ticker: str, limit: int = DEFAULT_PRICES_LIMIT) -> tuple[list[dict[str, Any]], str | None]:
    """Return recent price and volume rows for a ticker from ClickHouse."""
    return _query_ticker_data(ticker, "timestamp, symbol, price, volume", limit)

def tool_get_ticker_indicators(ticker: str, limit: int = DEFAULT_PRICES_LIMIT) -> tuple[list[dict[str, Any]], str | None]:
    """Return recent price, volume, and technical indicators for a ticker from ClickHouse."""
    return _query_ticker_data(ticker, "timestamp, symbol, price, volume, SMA_5, SMA_20, RSI, MACD, MACD_Signal", limit)

def tool_semantic_rag_search(processed_query: str) -> tuple[str, str | None]:
    """Search Qdrant with dense and sparse vectors, then rerank results with a cross-encoder."""
    try:
        dense_vector = vector_db_manager.get_embedding_model().encode(processed_query).tolist()
        sparse_vector = vector_db_manager.text_to_sparse_vector(processed_query)
        
        prefetch_dense = Prefetch(query=dense_vector, limit=RAG_PREFETCH_LIMIT)
        prefetch_sparse = Prefetch(query=sparse_vector, using="text-sparse", limit=RAG_PREFETCH_LIMIT)
        
        hybrid_response = vector_db_manager.client.query_points(
            collection_name=vector_db_manager.collection_name,
            prefetch=[prefetch_dense, prefetch_sparse],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=RAG_PREFETCH_LIMIT
        )
        search_results = hybrid_response.points if hybrid_response else []
        
        if not search_results:
            return "", None
            
        rerank_pairs = [(processed_query, res.payload.get('text', '')) for res in search_results]
        scores = vector_db_manager.get_reranking_model().predict(rerank_pairs)
        
        ranked_docs = []
        for idx, score in enumerate(scores):
            ranked_docs.append({
                "parent_context": search_results[idx].payload.get('parent_text', search_results[idx].payload.get('text', '')),
                "source": search_results[idx].payload.get('source', 'N/A'),
                "rerank_score": float(score)
            })
        ranked_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        seen_contexts = set()
        final_context_list = []
        
        for doc in ranked_docs:
            if doc["rerank_score"] < RERANK_SCORE_THRESHOLD: 
                continue
            context_hash = doc["parent_context"][:150]
            if context_hash not in seen_contexts:
                seen_contexts.add(context_hash)
                final_context_list.append(
                    f"Context: {doc['parent_context']} (Source: {doc['source']} | Score: {doc['rerank_score']:.2f})"
                )
            if len(final_context_list) >= MAX_RETRIEVED_DOCS:
                break

        return "\n\n".join(final_context_list), None
    except Exception as e:
        logger.error(f"Error during hybrid RAG retrieval: {e}")
        return "", str(e)

OUTPUT_CHART_PATH = settings.chart_file_path

CRYPTO_USD_TICKERS: set[str] = {
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "DOT", "LINK", "LTC", "TON", "SUI"
}
VN_STOCK_TICKERS: set[str] = {s.upper() for s in settings.tracked_stock_symbols} | {
    "HPG", "SSI", "VND", "FPT", "VIC", "VNM", "MWG", "VCB", "MBB", "TCB", "ACB", "STB",
    "VPB", "VHM", "VRE", "GAS", "MSN", "PLX", "SAB", "BID", "CTG", "POW", "GVR", "SHB",
    "EIB", "TPB", "KDH", "KBC", "DGC", "VHC", "PVD", "PVS", "HSG", "NKG"
}

CHART_PALETTE: dict[str, str] = {
    "paper": "#FFFFFF",
    "surface": "#F8FAFC",
    "ink": "#0F172A",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "grid": "#E2E8F0",
    "amber": "#D97706",
    "teal": "#0D9488",
    "indigo": "#4F46E5",
    "bull": "#059669",
    "bear": "#DC2626",
}

CHART_RC_PARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Liberation Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": CHART_PALETTE["paper"],
    "axes.facecolor": CHART_PALETTE["surface"],
    "axes.edgecolor": CHART_PALETTE["border"],
    "axes.linewidth": 0.8,
    "text.color": CHART_PALETTE["ink"],
    "xtick.color": CHART_PALETTE["muted"],
    "ytick.color": CHART_PALETTE["muted"],
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
}


def _infer_price_unit(ticker: str) -> tuple[str, str]:
    """Return (axis_label, short_unit) truthful to the ticker's market."""
    upper = ticker.upper().strip()
    if upper in CRYPTO_USD_TICKERS or upper.endswith(("USD", "USDT")):
        return "Giá (USD)", "USD"
    if upper in VN_STOCK_TICKERS:
        return "Giá (VND)", "VND"
    return "Giá", ""


def _format_price_value(value: float, unit: str) -> str:
    """Format price concisely for chart header callouts and tick labels."""
    if unit == "VND" or abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _compute_bar_width_days(timestamps: pd.Series) -> float:
    """Derive a clean bar width in Matplotlib date units from median bar spacing."""
    deltas = timestamps.sort_values().diff().dt.total_seconds().dropna()
    positive_deltas = deltas[deltas > 0]
    if positive_deltas.empty:
        return 0.6
    median_days = float(positive_deltas.median()) / 86400.0
    return max(median_days * 0.62, 1e-4)


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean editorial-finance spines, grid, and number formatting."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHART_PALETTE["border"])
    ax.spines["bottom"].set_color(CHART_PALETTE["border"])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.7, color=CHART_PALETTE["grid"], alpha=0.9)
    ax.xaxis.grid(False)
    ax.tick_params(axis="both", which="major", length=3, color=CHART_PALETTE["border"])


def _place_top_legend(ax: plt.Axes, ncol: int = 3) -> None:
    """Place a borderless legend above the plot frame so it never overlaps data."""
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles,
            labels,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            ncol=ncol,
            frameon=False,
            fontsize=9.0,
            handlelength=1.8,
            columnspacing=1.2,
            borderaxespad=0.0,
        )


def _format_date_axis(ax: plt.Axes) -> None:
    """Format date ticks without label collisions on mobile widths."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _setup_price_axis(ax: plt.Axes, df: pd.DataFrame, ylabel: str, unit: str) -> None:
    _style_axis(ax)
    marker_style = "o" if len(df) <= 12 else None
    ax.plot(
        df["timestamp"],
        df["price"],
        marker=marker_style,
        markersize=4.0,
        color=CHART_PALETTE["ink"],
        linewidth=2.0,
        label="Giá",
        zorder=4,
    )
    latest_price = float(df["price"].iloc[-1])
    ax.axhline(latest_price, color=CHART_PALETTE["muted"], linestyle=":", linewidth=0.9, alpha=0.7, zorder=2)
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: _format_price_value(x, unit)))
    ax.margins(x=0.03, y=0.10)


def _setup_rsi_axis(ax: plt.Axes, df: pd.DataFrame) -> None:
    _style_axis(ax)
    ax.plot(df["timestamp"], df["RSI"], color=CHART_PALETTE["indigo"], linewidth=1.8, label="RSI (14)", zorder=4)
    ax.axhline(70, color=CHART_PALETTE["bear"], linestyle="--", linewidth=1.1, alpha=0.8, label="Quá mua (70)")
    ax.axhline(30, color=CHART_PALETTE["bull"], linestyle="--", linewidth=1.1, alpha=0.8, label="Quá bán (30)")
    ax.axhspan(30, 70, color=CHART_PALETTE["indigo"], alpha=0.06, zorder=1)
    ax.set_ylabel("RSI", fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 30, 50, 70, 100])
    _place_top_legend(ax, ncol=3)


def _render_empty_subpanel(ax: plt.Axes, ylabel: str, message: str) -> None:
    """Show a clear Vietnamese empty state instead of an unlabeled blank box."""
    _style_axis(ax)
    ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
    ax.set_yticks([])
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.0,
        color=CHART_PALETTE["muted"],
    )


def tool_generate_market_chart(
    ticker: str,
    chart_type: str = "comprehensive",
    limit: int = 30,
    output_path: str | None = None,
    prefetched_data: list[dict[str, Any]] | None = None
) -> str:
    """
    Render a technical analysis chart to an image file.

    Supported chart_type values:
    - 'price_sma': Price with 5-period and 20-period moving averages
    - 'rsi': Price and RSI oscillator (30/70 thresholds)
    - 'macd': Price with MACD, signal line, and histogram
    - 'volume': Price and trading volume bars
    - 'comprehensive': Two-panel chart with price, SMAs, and RSI (or volume)
    """
    if not ticker or ticker in ["UNKNOWN", "NONE"]:
        return "No valid ticker specified for chart generation."

    clean_ticker = ticker.upper().strip()
    chart_type = chart_type.lower() if chart_type else "comprehensive"
    target_path = output_path or OUTPUT_CHART_PATH
    fig = None

    try:
        if prefetched_data is not None:
            data_records, err = prefetched_data, None
        else:
            data_records, err = tool_get_ticker_indicators(ticker=ticker, limit=limit)
        if err or not data_records:
            return f"Failed to retrieve data for {ticker}: {err or 'Empty recordset'}"

        df = pd.DataFrame(data_records)
        if df.empty or 'price' not in df.columns or 'timestamp' not in df.columns:
            return f"No price data available in database to render chart for {ticker}."

        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df = df.dropna(subset=['timestamp', 'price']).sort_values('timestamp').reset_index(drop=True)

        if df.empty:
            return f"Invalid timestamp records for {ticker}."

        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        ylabel, unit = _infer_price_unit(clean_ticker)
        bar_width = _compute_bar_width_days(df['timestamp'])
        latest_price = float(df['price'].iloc[-1])
        first_price = float(df['price'].iloc[0])
        pct_change = ((latest_price - first_price) / first_price * 100.0) if first_price else 0.0
        unit_suffix = f" {unit}" if unit else ""

        title_map = {
            "rsi": f"[{clean_ticker}] Giá & Chỉ báo RSI",
            "macd": f"[{clean_ticker}] Giá & Động lượng MACD",
            "volume": f"[{clean_ticker}] Giá & Khối lượng giao dịch",
            "price_sma": f"[{clean_ticker}] Xu hướng giá & Đường SMA",
            "comprehensive": f"[{clean_ticker}] Phân tích kỹ thuật tổng hợp",
        }
        chart_title = title_map.get(chart_type, title_map["comprehensive"])
        subtitle = (
            f"Gần nhất: {_format_price_value(latest_price, unit)}{unit_suffix} "
            f"({pct_change:+.2f}% qua {len(df)} phiên)"
        )

        with plt.rc_context(CHART_RC_PARAMS):
            if chart_type == "rsi":
                fig, (ax_price, ax_rsi) = plt.subplots(
                    2, 1, figsize=(8.6, 5.8), sharex=True, gridspec_kw={'height_ratios': [2.1, 1.0], 'hspace': 0.28}
                )
                _setup_price_axis(ax_price, df, ylabel, unit)
                _place_top_legend(ax_price, ncol=1)
                if 'RSI' in df.columns and not df['RSI'].isna().all():
                    _setup_rsi_axis(ax_rsi, df)
                else:
                    _render_empty_subpanel(ax_rsi, "RSI", "Chưa có dữ liệu RSI cho mã này")
                ax_bottom = ax_rsi

            elif chart_type == "macd":
                fig, (ax_price, ax_macd) = plt.subplots(
                    2, 1, figsize=(8.6, 5.8), sharex=True, gridspec_kw={'height_ratios': [2.1, 1.0], 'hspace': 0.28}
                )
                _setup_price_axis(ax_price, df, ylabel, unit)
                _place_top_legend(ax_price, ncol=1)
                if 'MACD' in df.columns and 'MACD_Signal' in df.columns and not df['MACD'].isna().all():
                    _style_axis(ax_macd)
                    ax_macd.plot(df['timestamp'], df['MACD'], color=CHART_PALETTE["ink"], linewidth=1.6, label='MACD', zorder=4)
                    ax_macd.plot(
                        df['timestamp'],
                        df['MACD_Signal'],
                        color=CHART_PALETTE["amber"],
                        linewidth=1.5,
                        linestyle='--',
                        label='Tín hiệu',
                        zorder=4,
                    )
                    macd_hist = df['MACD'] - df['MACD_Signal']
                    colors = [CHART_PALETTE["bull"] if val >= 0 else CHART_PALETTE["bear"] for val in macd_hist]
                    ax_macd.bar(df['timestamp'], macd_hist, color=colors, alpha=0.55, label='Histogram', width=bar_width, zorder=3)
                    ax_macd.axhline(0, color=CHART_PALETTE["muted"], linestyle='-', linewidth=0.9, zorder=2)
                    ax_macd.set_ylabel("MACD", fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
                    _place_top_legend(ax_macd, ncol=3)
                else:
                    _render_empty_subpanel(ax_macd, "MACD", "Chưa có dữ liệu MACD cho mã này")
                ax_bottom = ax_macd

            elif chart_type == "volume":
                fig, (ax_price, ax_vol) = plt.subplots(
                    2, 1, figsize=(8.6, 5.6), sharex=True, gridspec_kw={'height_ratios': [2.1, 1.0], 'hspace': 0.28}
                )
                _setup_price_axis(ax_price, df, ylabel, unit)
                _place_top_legend(ax_price, ncol=1)
                if 'volume' in df.columns and not df['volume'].isna().all():
                    _style_axis(ax_vol)
                    ax_vol.bar(
                        df['timestamp'], df['volume'], color=CHART_PALETTE["teal"], alpha=0.65, width=bar_width, label='Khối lượng'
                    )
                    ax_vol.set_ylabel("Khối lượng", fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
                    ax_vol.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: f"{x:,.0f}"))
                    _place_top_legend(ax_vol, ncol=1)
                else:
                    _render_empty_subpanel(ax_vol, "Khối lượng", "Chưa có dữ liệu khối lượng cho mã này")
                ax_bottom = ax_vol

            elif chart_type == "price_sma":
                fig, ax = plt.subplots(figsize=(8.6, 4.6))
                _setup_price_axis(ax, df, ylabel, unit)
                if 'SMA_5' in df.columns and not df['SMA_5'].isna().all():
                    ax.plot(df['timestamp'], df['SMA_5'], color=CHART_PALETTE["amber"], linestyle='--', linewidth=1.6, label='SMA-5', zorder=3)
                if 'SMA_20' in df.columns and not df['SMA_20'].isna().all():
                    ax.plot(df['timestamp'], df['SMA_20'], color=CHART_PALETTE["teal"], linestyle='-.', linewidth=1.6, label='SMA-20', zorder=3)
                _place_top_legend(ax, ncol=3)
                ax_bottom = ax

            else:
                fig, (ax_price, ax_lower) = plt.subplots(
                    2, 1, figsize=(8.6, 5.8), sharex=True, gridspec_kw={'height_ratios': [2.1, 1.0], 'hspace': 0.28}
                )
                _setup_price_axis(ax_price, df, ylabel, unit)
                if 'SMA_5' in df.columns and not df['SMA_5'].isna().all():
                    ax_price.plot(df['timestamp'], df['SMA_5'], color=CHART_PALETTE["amber"], linestyle='--', linewidth=1.6, label='SMA-5', zorder=3)
                if 'SMA_20' in df.columns and not df['SMA_20'].isna().all():
                    ax_price.plot(df['timestamp'], df['SMA_20'], color=CHART_PALETTE["teal"], linestyle='-.', linewidth=1.6, label='SMA-20', zorder=3)
                _place_top_legend(ax_price, ncol=3)

                if 'RSI' in df.columns and not df['RSI'].isna().all():
                    _setup_rsi_axis(ax_lower, df)
                elif 'volume' in df.columns and not df['volume'].isna().all():
                    _style_axis(ax_lower)
                    ax_lower.bar(
                        df['timestamp'], df['volume'], color=CHART_PALETTE["teal"], alpha=0.65, width=bar_width, label='Khối lượng'
                    )
                    ax_lower.set_ylabel("Khối lượng", fontsize=10.5, fontweight="bold", color=CHART_PALETTE["ink"], labelpad=8)
                    ax_lower.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _pos: f"{x:,.0f}"))
                    _place_top_legend(ax_lower, ncol=1)
                else:
                    _render_empty_subpanel(ax_lower, "Chỉ báo", "Chưa có dữ liệu chỉ báo bổ sung")
                ax_bottom = ax_lower

            _format_date_axis(ax_bottom)
            ax_bottom.set_xlabel("Thời gian", fontsize=10.0, color=CHART_PALETTE["muted"], labelpad=6)

            fig.suptitle(chart_title, x=0.08, y=0.99, ha="left", fontsize=13.5, fontweight="bold", color=CHART_PALETTE["ink"])
            fig.text(0.08, 0.925, subtitle, ha="left", fontsize=10.0, color=CHART_PALETTE["muted"])
            fig.subplots_adjust(top=0.835, bottom=0.11, left=0.12, right=0.96)
            fig.savefig(target_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
            return f"Rendered {chart_type} chart successfully at '{target_path}'."

    except Exception as e:
        logger.error(f"Failed to render chart for {ticker}: {e}")
        return f"Error during chart rendering: {e}"
    finally:
        if fig is not None:
            plt.close(fig)

def tool_calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute SMA, RSI, and MACD indicators per symbol."""
    if df.empty: 
        return df
        
    df = df.copy()
    df['price'] = pd.to_numeric(df['price'], errors='coerce').astype(float)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'symbol', 'price'])
    
    df = df.sort_values(['symbol', 'timestamp']).reset_index(drop=True)

    df['SMA_5'] = df.groupby('symbol')['price'].transform(lambda x: x.rolling(SMA_FAST_PERIOD, min_periods=1).mean())
    df['SMA_20'] = df.groupby('symbol')['price'].transform(lambda x: x.rolling(SMA_SLOW_PERIOD, min_periods=1).mean())
    
    def calc_rsi(series: pd.Series) -> pd.Series:
        if len(series) < RSI_PERIOD:
            return pd.Series(50.0, index=series.index)
        delta = series.diff()
        gain = delta.clip(lower=0.0).rolling(RSI_PERIOD, min_periods=1).mean()
        loss = (-delta.clip(upper=0.0)).rolling(RSI_PERIOD, min_periods=1).mean()
        rs = gain / loss.replace(0.0, float("nan"))
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi = rsi.where(loss != 0.0, 100.0)
        rsi = rsi.where(~((gain == 0.0) & (loss == 0.0)), 50.0)
        rsi.iloc[0] = 50.0
        return rsi

    df['RSI'] = df.groupby('symbol')['price'].transform(calc_rsi)
    
    df['MACD'] = df.groupby('symbol')['price'].transform(
        lambda x: x.ewm(span=MACD_FAST_SPAN, adjust=False).mean() - x.ewm(span=MACD_SLOW_SPAN, adjust=False).mean()
    )
    df['MACD_Signal'] = df.groupby('symbol')['MACD'].transform(
        lambda x: x.ewm(span=MACD_SIGNAL_SPAN, adjust=False).mean()
    )
    df = df.bfill().ffill()
    return df