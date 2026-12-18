"""Keep portal saves and their real DuckDB reindexing independent of GGUF files."""

import pytest


@pytest.fixture
def local_embeddings(monkeypatch):
    """Exercise the whole save path with deterministic local model output."""
    from esdc import embedders

    class Model:
        def embed(self, text):
            if isinstance(text, list):
                return [self.embed(item) for item in text]
            return [1.0, float(len(text)), 0.5]

    model = Model()
    monkeypatch.setattr(embedders, "_get_model", lambda: model)
