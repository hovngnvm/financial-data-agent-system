import functools
import re
from typing import Any
import numpy as np
from src.vector_db import vector_db_manager
from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Known ticker symbols for fast regex matching
TICKER_REGEX = re.compile(
    r"\b(BTC|ETH|HPG|SSI|VND|FPT|VIC|VNM|MWG|VCB|MBB|TCB|ACB|STB|VPB|VHM|VRE|GAS|MSN|PLX|SAB|BID|CTG|POW|GVR|SHB|EIB|TPB|KDH|KBC|DGC|VHC|PVD|PVS|HSG|NKG)\b",
    re.IGNORECASE
)

# Conjunctions used to split compound queries into clauses
SPLIT_CONJUNCTIONS_REGEX = re.compile(r"\s*(?:và|đồng thời|cùng với)\s*", re.IGNORECASE)

# Sample utterances used to build intent centroids
INTENT_UTTERANCES: dict[str, list[str]] = {
    "FETCH_PRICE": [
        "Lịch sử giá và khối lượng giao dịch cổ phiếu SSI",
        "Tra cứu bảng giá khớp lệnh và diễn biến giá",
        "Xem giá đóng cửa hôm nay",
        "Biến động giá và thanh khoản thị trường"
    ],
    "FETCH_INDICATOR": [
        "Chỉ số kỹ thuật RSI và đường trung bình SMA của BTC",
        "Tín hiệu kỹ thuật MACD, quá mua quá bán và phân kỳ",
        "Tính toán đường trung bình động MA20 và MA50",
        "Phân tích chỉ báo động lượng và sức mạnh xu hướng"
    ],
    "FETCH_NEWS": [
        "Tin tức kinh tế vĩ mô và tài chính mới nhất",
        "Cập nhật sự kiện doanh nghiệp và báo cáo tài chính",
        "Thông tin thị trường, lãi suất ngân hàng và chính sách tiền tệ",
        "Tin vĩ mô và phân tích cơ bản ngành"
    ],
    "RENDER_CHART": [
        "vẽ biểu đồ giá",
        "vẽ đồ thị rsi",
        "vẽ hình kỹ thuật macd",
        "hiển thị chart phân tích",
        "plot chart visualize graph",
        "vẽ đồ thị phân tích kỹ thuật"
    ],
    "CHITCHAT": [
        "Xin chào bạn, hôm nay thời tiết thế nào?",
        "Bạn là ai và có thể giúp gì cho tôi?",
        "Cảm ơn bạn rất nhiều, tạm biệt nhé",
        "Trò chuyện phiếm hoặc hỏi thăm thông thường"
    ]
}

SECONDARY_INTENT_DELTA: float = settings.router_secondary_delta
ROUTER_FALLBACK_MARGIN: float = settings.router_fallback_margin

class SemanticVectorRouter:
    """Routes queries to intents using cosine similarity against precomputed embedding centroids."""
    def __init__(self, model: Any | None = None):
        if model is not None:
            self.__dict__["model"] = model

    @functools.cached_property
    def model(self):
        return vector_db_manager.get_embedding_model()

    @functools.cached_property
    def intent_centroids(self) -> dict[str, np.ndarray]:
        """Compute normalized embedding centroids for each intent."""
        centroids = {}
        for intent_name, utterances in INTENT_UTTERANCES.items():
            embeddings = self.model.encode(utterances, convert_to_numpy=True, normalize_embeddings=True)
            centroid = np.mean(embeddings, axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            centroids[intent_name] = centroid
        return centroids

    def extract_ticker(self, text: str) -> str:
        """Extract the first matching ticker symbol in uppercase, or return UNKNOWN."""
        match = TICKER_REGEX.search(text)
        return match.group(1).upper() if match else "UNKNOWN"

    def detect_chart_mode(self, text: str) -> str:
        """Infer the chart mode from keywords in the query."""
        lower_text = text.lower()
        if any(kw in lower_text for kw in ["rsi", "quá mua", "quá bán", "overbought", "oversold"]):
            return "rsi"
        if any(kw in lower_text for kw in ["macd", "phân kỳ", "divergence", "động lượng", "momentum"]):
            return "macd"
        if any(kw in lower_text for kw in ["volume", "khối lượng", "thanh khoản"]):
            return "volume"
        if any(kw in lower_text for kw in ["sma", "đường trung bình", "moving average", "ma5", "ma20"]):
            return "price_sma"
        return "comprehensive"

    def split_clauses(self, query: str) -> list[str]:
        """Split a compound query on conjunctions into separate clauses."""
        clauses = [c.strip() for c in SPLIT_CONJUNCTIONS_REGEX.split(query) if len(c.strip()) > 2]
        return clauses if clauses else [query.strip()]

    def fast_route(self, query: str, threshold: float | None = None) -> dict[str, Any] | None:
        """Score query clauses against intent centroids and return a route dict, or None to fall back to the LLM."""
        active_threshold = threshold if threshold is not None else settings.semantic_router_threshold
        target_ticker = self.extract_ticker(query)
        clauses = self.split_clauses(query)
        
        detected_intents: set[str] = set()
        max_overall_score = 0.0
        all_clause_scores: list[dict[str, float]] = []
        
        for clause in clauses:
            clause_vector = self.model.encode(clause, convert_to_numpy=True, normalize_embeddings=True)
            clause_scores = {
                intent_name: float(np.dot(clause_vector, centroid))
                for intent_name, centroid in self.intent_centroids.items()
            }
            all_clause_scores.append(clause_scores)
            best_intent = max(clause_scores, key=clause_scores.get)
            best_score = clause_scores[best_intent]
            max_overall_score = max(max_overall_score, best_score)
            
            if best_score >= active_threshold:
                detected_intents.add(best_intent)
                
            for intent_name, score in clause_scores.items():
                if intent_name != best_intent and intent_name != "CHITCHAT" and score >= max(active_threshold, best_score - SECONDARY_INTENT_DELTA):
                    detected_intents.add(intent_name)

        if not detected_intents or max_overall_score < (active_threshold - ROUTER_FALLBACK_MARGIN):
            return None

        if "CHITCHAT" in detected_intents:
            if target_ticker == "UNKNOWN" and any(
                scores.get("CHITCHAT", 0.0) >= max(scores.get("FETCH_PRICE", 0.0), scores.get("FETCH_NEWS", 0.0))
                for scores in all_clause_scores
            ):
                detected_intents = {"CHITCHAT"}
            elif len(detected_intents) > 1:
                detected_intents.remove("CHITCHAT")

        is_chitchat = "CHITCHAT" in detected_intents and len(detected_intents) == 1
        has_chart = "RENDER_CHART" in detected_intents
        chart_mode = self.detect_chart_mode(query) if has_chart else None

        if has_chart and not any(i in detected_intents for i in ["FETCH_PRICE", "FETCH_INDICATOR"]):
            detected_intents.add("FETCH_INDICATOR" if chart_mode in ["rsi", "macd", "price_sma"] else "FETCH_PRICE")

        # Fall back to the LLM when asset data is requested without a recognized ticker
        if detected_intents & {"FETCH_PRICE", "FETCH_INDICATOR", "RENDER_CHART"} and target_ticker == "UNKNOWN":
            return None

        activated_list = sorted(list(detected_intents))

        return {
            "current_target": target_ticker,
            "activated_intents": activated_list,
            "chart_mode": chart_mode,
            "chat": is_chitchat,
            "next_worker": "FINAL_ANALYST" if is_chitchat else "PARALLEL_EXECUTE"
        }

semantic_router = SemanticVectorRouter()
