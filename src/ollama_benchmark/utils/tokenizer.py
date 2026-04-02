from __future__ import annotations

import tiktoken

_ENCODING = None


def _get_encoding() -> tiktoken.Encoding:
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def count_tokens(text: str) -> int:
    """Return approximate token count using cl100k_base encoding."""
    return len(_get_encoding().encode(text))


_FILLER = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump. "
    "The five boxing wizards jump quickly. "
)


def pad_to_token_count(base_text: str, target_tokens: int) -> str:
    """Append filler sentences to base_text until it reaches target_tokens."""
    text = base_text
    while count_tokens(text) < target_tokens:
        text += _FILLER
    return text
