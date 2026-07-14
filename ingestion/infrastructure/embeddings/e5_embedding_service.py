from __future__ import annotations

from sentence_transformers import SentenceTransformer

from ingestion.application.ports.embedding_service import EmbeddingService

_PASSAGE_PREFIX = "passage: "  # обязательный префикс для e5-моделей при индексации
_QUERY_PREFIX = "query: " 

class E5EmbeddingService(EmbeddingService):
    """Генерирует эмбеддинги через multilingual-e5-small."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        """Загружает модель эмбеддингов.

        Args:
            model_name: Имя модели на HuggingFace. По умолчанию используется
                multilingual-e5-small (384 измерения), совпадающая со схемой БД.
        """
        self._model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Генерирует эмбеддинги для текстов чанков.

        Args:
            texts: Список текстов чанков.

        Returns:
            Список векторов в том же порядке, что и входные тексты.
        """
        prefixed_texts = [f"{_PASSAGE_PREFIX}{text}" for text in texts]
        embeddings = self._model.encode(prefixed_texts, normalize_embeddings=True)
        return [embedding.tolist() for embedding in embeddings]
    
    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode(f"{_QUERY_PREFIX}{text}", normalize_embeddings=True)
        return embedding.tolist()
 