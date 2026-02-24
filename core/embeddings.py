"""Эмбеддинги через OpenAI."""
from openai import OpenAI
from config import OPENAI_API_KEY, EMBEDDING_MODEL
from log_helper import get_log

log = get_log()
_openai_client: OpenAI | None = None


def _client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client


def get_embedding(text: str) -> list[float]:
    """Один вектор для текста. text обрезается до ~8k символов."""
    if not text or not text.strip():
        text = "(пусто)"
    text = text.strip()[:8000]
    log.info("Получение эмбеддинга для текста (%s символов)", len(text))
    r = _client().embeddings.create(model=EMBEDDING_MODEL, input=text)
    return r.data[0].embedding
