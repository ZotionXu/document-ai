"""Settings come from environment variables (or a .env file), so no secret lives in the code."""
import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    # Tiny .env reader: KEY=VALUE lines. Real env vars win over the file.
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    provider: str
    openai_api_key: str | None
    chat_model: str
    embed_model: str
    reasoning_effort: str = "none"  # sent to models that think before answering; "" = don't send
    data_dir: Path
    web_search: str = "none"   # none | fake | tavily
    tavily_api_key: str | None = None
    chunk_size: int = 800       # characters per chunk
    chunk_overlap: int = 150    # characters shared by neighbouring chunks
    top_k: int = 4              # chunks sent to the model per question
    min_score: float = 0.0      # drop chunks less similar than this (0 = keep all; tune per embedding model)
    max_upload_mb: int = 20


def load_settings() -> Settings:
    _load_dotenv()
    return Settings(
        provider=os.getenv("PROVIDER", "fake"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        # Default chosen from OpenAI's model list on 2026-12-27; models get retired,
        # so set OPENAI_CHAT_MODEL to override without touching code.
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna"),
        reasoning_effort=os.getenv("OPENAI_REASONING_EFFORT", "none"),
        embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        min_score=float(os.getenv("MIN_SCORE", "0")),
        web_search=os.getenv("WEB_SEARCH", "none"),
        tavily_api_key=os.getenv("TAVILY_API_KEY"),
    )
