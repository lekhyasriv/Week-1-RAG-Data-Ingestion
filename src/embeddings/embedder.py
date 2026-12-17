
from sentence_transformers import SentenceTransformer


class TextEmbedder:

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        model=None
    ):

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    def _load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Convert a list of texts into embedding vectors.
        """

        if not texts:
            return []

        if not all(isinstance(text, str) for text in texts):
            raise TypeError("All inputs must be strings.")

        if any(not text.strip() for text in texts):
            raise ValueError("Input texts cannot be empty.")

        model = self._load_model()

        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        if hasattr(vectors, "tolist"):
            return vectors.tolist()

        return vectors
