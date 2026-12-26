"""Shared lexical identity used by both the legacy Text graph and Stage A."""
from urllib.parse import quote

NORMALIZED_WORD_SQL = "lower(nfc_normalize(coalesce(nullif(trim(o.lemma), ''), trim(o.surface))))"


def lexeme_uri(word: str) -> str:
    return "urn:semmap:lexeme:" + quote(word, safe="")
