from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional


class TranslationCache:
    """Simple JSON-backed cache for source_text -> translated_text."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, str] = {}
        self._load()

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if not self.cache_path.exists():
            self._data = {}
            return
        try:
            self._data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self._data = {}

    def save(self) -> None:
        self.cache_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get(self, text: str) -> Optional[str]:
        return self._data.get(self._key(text))

    def set(self, text: str, translated: str) -> None:
        self._data[self._key(text)] = translated
