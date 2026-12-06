
import hashlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
load_dotenv()  

import requests


class TranslationService:
    """Translate and cache educational content using DeepL."""

    CACHE_VERSION = "v1"
    SUPPORTED_TARGETS = {"fr", "en"}
    MAX_CHARS_PER_CHUNK = 8000

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        cache_path: Optional[str] = None,
        timeout: int = 30,
    ):
        self.api_key = api_key or os.getenv("DEEPL_API_KEY")
        self.api_url = (
            api_url
            or os.getenv(
                "DEEPL_API_URL"
            )
        )
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                "DEEPL_API_KEY is missing from environment variables."
            )

        default_cache = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "translation_cache.sqlite3"
        )
        self.cache_path = Path(cache_path or default_cache)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        self._initialize_cache()

    def _connect(self):
        connection = sqlite3.connect(
            str(self.cache_path),
            timeout=15,
        )
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    def _initialize_cache(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS translations (
                    cache_key TEXT PRIMARY KEY,
                    source_hash TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    translated_text TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    cache_version TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    def _cache_key(self, text: str, target_lang: str) -> str:
        payload = (
            f"{self.CACHE_VERSION}|deepl|"
            f"{target_lang}|{self._hash(text)}"
        )
        return self._hash(payload)

    def _get_cached(
        self,
        text: str,
        target_lang: str,
    ) -> Optional[str]:
        key = self._cache_key(text, target_lang)

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT translated_text
                FROM translations
                WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()

        return row[0] if row else None

    def _save_cached(
        self,
        text: str,
        target_lang: str,
        translated_text: str,
    ):
        key = self._cache_key(text, target_lang)

        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO translations (
                    cache_key,
                    source_hash,
                    source_text,
                    target_lang,
                    translated_text,
                    provider,
                    cache_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    self._hash(text),
                    text,
                    target_lang,
                    translated_text,
                    "DeepL",
                    self.CACHE_VERSION,
                ),
            )

    def _translate_api(
        self,
        text: str,
        target_lang: str,
    ) -> str:
        response = requests.post(
            self.api_url,
            headers={
                "Authorization": f"DeepL-Auth-Key {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "text": [text],
                "target_lang": target_lang.upper(),
                "preserve_formatting": True,
                "split_sentences": "nonewlines",
            },
            timeout=self.timeout,
        )

        if response.status_code == 429 or response.status_code >= 500:
            response.raise_for_status()

        response.raise_for_status()
        payload = response.json()
        translations = payload.get("translations", [])

        if not translations:
            raise RuntimeError(
                "DeepL returned no translation."
            )

        translated = translations[0].get("text")

        if not isinstance(translated, str) or not translated.strip():
            raise RuntimeError(
                "DeepL returned an empty translation."
            )

        return translated.strip()

    def _split_text(self, text: str) -> list[str]:
        """Split long content at paragraph/sentence boundaries when possible."""
        chunks = []
        current = ""

        # Preserve paragraph boundaries where possible.
        parts = text.splitlines(keepends=True)

        for part in parts:
            if len(part) > self.MAX_CHARS_PER_CHUNK:
                if current:
                    chunks.append(current)
                    current = ""

                # Hard-split exceptionally long lines.
                for start in range(
                    0, len(part), self.MAX_CHARS_PER_CHUNK
                ):
                    chunks.append(
                        part[start:start + self.MAX_CHARS_PER_CHUNK]
                    )
                continue

            if (
                current
                and len(current) + len(part) > self.MAX_CHARS_PER_CHUNK
            ):
                chunks.append(current)
                current = ""

            current += part

        if current:
            chunks.append(current)

        return chunks or [text]

    def translate(
        self,
        text: Optional[str],
        target_lang: str,
    ) -> Optional[str]:
        if text is None:
            return None

        if not isinstance(text, str):
            text = str(text)

        if not text.strip():
            return text

        target_lang = target_lang.lower()

        if target_lang not in self.SUPPORTED_TARGETS:
            raise ValueError(
                f"Unsupported target language: {target_lang}"
            )

        # Avoid API calls for content that is already in the cache.
        cached = self._get_cached(text, target_lang)
        if cached is not None:
            return cached

        chunks = self._split_text(text)
        translated_chunks = []

        for chunk in chunks:
            if not chunk.strip():
                translated_chunks.append(chunk)
                continue

            cached_chunk = self._get_cached(chunk, target_lang)

            if cached_chunk is not None:
                translated_chunks.append(cached_chunk)
                continue

            last_error = None

            for attempt in range(3):
                try:
                    translated = self._translate_api(
                        chunk,
                        target_lang,
                    )
                    self._save_cached(
                        chunk,
                        target_lang,
                        translated,
                    )
                    translated_chunks.append(translated)
                    last_error = None
                    break

                except requests.RequestException as exc:
                    last_error = exc

                    if attempt < 2:
                        time.sleep(2 ** attempt)

            if last_error is not None:
                raise RuntimeError(
                    "Translation API failed after retries."
                ) from last_error

        result = "".join(translated_chunks)

        # Cache the complete text as well as individual chunks.
        self._save_cached(text, target_lang, result)
        return result

    def translate_bilingual(self, text: Optional[str]) -> dict:
        """Return the original plus French and English versions."""
        return {
            "original": text,
            "fr": self.translate(text, "fr"),
            "en": self.translate(text, "en"),
        }
