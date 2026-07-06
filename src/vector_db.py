import uuid
import zlib
from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, SparseIndexParams, PointStruct
from sentence_transformers import SentenceTransformer, CrossEncoder
from src.config import settings
from src.utils.logger import get_logger

DENSE_VECTOR_DIM: int = 384
SPARSE_BUCKET_SIZE: int = 1_000_000
DEFAULT_EMBEDDING_BATCH_SIZE: int = 32

logger = get_logger(__name__)

class VectorDBManager:
    """Qdrant client wrapper for hybrid vector setup and chunk writes."""

    def __init__(self) -> None:
        self.client = QdrantClient(
            host=settings.qdrant_host, port=settings.qdrant_port, check_compatibility=False
        )
        self.collection_name = settings.qdrant_collection
        self._embedding_model: SentenceTransformer | None = None
        self._reranking_model: CrossEncoder | None = None

    def get_embedding_model(self) -> SentenceTransformer:
        """Return the dense embedding model, loading it on first use."""
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(settings.embedding_model_name)
        return self._embedding_model

    def get_reranking_model(self) -> CrossEncoder:
        """Return the cross-encoder reranker, loading it on first use."""
        if self._reranking_model is None:
            self._reranking_model = CrossEncoder(settings.rerank_model_name)
        return self._reranking_model

    def init_db(self) -> None:
        """Create the Qdrant collection with dense and sparse vector configs if missing."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=DENSE_VECTOR_DIM, 
                    distance=Distance.COSINE
                ),
                sparse_vectors_config={
                    "text-sparse": SparseVectorParams(
                        index=SparseIndexParams(
                            on_disk=True  # Keep sparse HNSW index on disk to save RAM
                        )
                    )
                }
            )
            logger.info(f"Successfully initialized Qdrant Hybrid Collection: {self.collection_name}")
        else:
            logger.info(f"Qdrant Hybrid Collection '{self.collection_name}' already exists.")

    def text_to_sparse_vector(self, text_content: str) -> dict[str, list]:
        """
        Convert text into a Qdrant sparse term-frequency vector using CRC32 token hashes.
        Counts are summed when different tokens hash to the same bucket.
        """
        words = text_content.lower().split()
        frequency = {}
        for word in words:
            clean_word = "".join(ch for ch in word if ch.isalnum())
            if clean_word:
                frequency[clean_word] = frequency.get(clean_word, 0.0) + 1.0
                
        sparse_map = {}
        for word, count in frequency.items():
            idx = zlib.crc32(word.encode('utf-8')) % SPARSE_BUCKET_SIZE
            sparse_map[idx] = sparse_map.get(idx, 0.0) + float(count)
            
        return {
            "indices": list(sparse_map.keys()),
            "values": list(sparse_map.values())
        }

    def ingest_data(self, chunks_data: list[dict]) -> None:
        """Encode parent-child text chunks in batches and upsert them into Qdrant."""
        if not chunks_data:
            return
            
        texts = [chunk["text"] for chunk in chunks_data]
        dense_embeddings = self.get_embedding_model().encode(texts, batch_size=DEFAULT_EMBEDDING_BATCH_SIZE).tolist()
        
        points = []
        for idx, (chunk, dense_emb) in enumerate(zip(chunks_data, dense_embeddings)):
            text_block = chunk["text"]
            sparse_emb = self.text_to_sparse_vector(text_block)
            
            # Deterministic UUID v5 avoids duplicate points on re-ingestion
            unique_str = f"{chunk['source']}_{chunk['chunk_hierarchy']}_{idx}_{text_block}"
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_str))
            
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector={
                        "": dense_emb,
                        "text-sparse": sparse_emb
                    },
                    payload={
                        "text": text_block,
                        "parent_text": chunk.get("parent_text", text_block),
                        "source": chunk["source"],
                        "timestamp": chunk.get("timestamp", ""),
                        "hierarchy": chunk["chunk_hierarchy"]
                    }
                )
            )
            
        self.client.upsert(collection_name=self.collection_name, points=points)
        logger.info(f"Successfully ingested {len(points)} Parent-Child chunks to Qdrant.")

# Shared instance
vector_db_manager = VectorDBManager()