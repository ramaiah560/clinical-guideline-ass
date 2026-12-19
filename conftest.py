"""Test setup: repo root on sys.path, offline LLM mode, test JWT secret."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("LLM_MODE", "offline")   # tests never call a real LLM
os.environ.setdefault("JWT_SECRET", "test-secret-that-is-at-least-32-bytes-long")
