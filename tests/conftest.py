"""Force offline modes for all tests (no model download, no network, no services)."""

import os

os.environ.setdefault("HYBRIDRAG_FAKE_EMBED", "1")
os.environ.setdefault("HYBRIDRAG_FAKE_LLM", "1")
