from unittest.mock import MagicMock
from src.vector_db import VectorDBManager


def test_vector_db_manager_sparse_vector(mocker):
    mocker.patch("src.vector_db.QdrantClient")
    vdb_mgr = VectorDBManager()

    sparse1 = vdb_mgr.text_to_sparse_vector("HPG")
    sparse2 = vdb_mgr.text_to_sparse_vector("HPG")

    assert sparse1 == sparse2
    assert "indices" in sparse1 and "values" in sparse1
    assert len(sparse1["indices"]) == 1 and sparse1["values"][0] == 1.0


def test_vector_db_manager_sparse_vector_collision_deduplication(mocker):
    mocker.patch("src.vector_db.QdrantClient")
    vdb_mgr = VectorDBManager()

    mocker.patch("zlib.crc32", return_value=42)
    sparse = vdb_mgr.text_to_sparse_vector("apple orange banana")
    assert sparse["indices"] == [42]
    assert sparse["values"] == [3.0]


def test_vector_db_manager_ingest_data_batch(mocker):
    mock_qdrant_instance = MagicMock()
    mocker.patch("src.vector_db.QdrantClient", return_value=mock_qdrant_instance)

    mock_encoder = MagicMock()
    mock_encoder.encode.return_value.tolist.return_value = [[0.1] * 384]

    vdb_mgr = VectorDBManager()
    mocker.patch.object(vdb_mgr, "get_embedding_model", return_value=mock_encoder)

    chunks = [{
        "text": "Ngành thép tăng trưởng mạnh HPG.",
        "source": "Báo cáo 2026",
        "chunk_hierarchy": "p0-c0",
    }]
    vdb_mgr.ingest_data(chunks)

    mock_encoder.encode.assert_called_once_with(["Ngành thép tăng trưởng mạnh HPG."], batch_size=32)
    mock_qdrant_instance.upsert.assert_called_once()
    call_kwargs = mock_qdrant_instance.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == vdb_mgr.collection_name
    points = call_kwargs["points"]
    assert len(points) == 1
    assert points[0].payload["source"] == "Báo cáo 2026"
    assert points[0].payload["hierarchy"] == "p0-c0"
