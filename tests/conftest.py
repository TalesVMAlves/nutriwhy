import pytest

from bench.config import ROOT

DATA_BUILT = (ROOT / "data" / "personas" / "p01" / "records").exists()
WIKIS_BUILT = (ROOT / "wikis" / "p01" / ".git").exists()
INDEX_BUILT = (ROOT / "results" / "index" / "mock").exists()

needs_data = pytest.mark.skipif(not DATA_BUILT, reason="run bench.datagen.build --mock first")
needs_wikis = pytest.mark.skipif(not WIKIS_BUILT, reason="run bench.wiki.ingest --mock first")
needs_index = pytest.mark.skipif(not INDEX_BUILT, reason="run bench.methods.rag --mock first")
