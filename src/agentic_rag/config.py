"""Configuration dataclasses and YAML loader for agentic_rag."""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar, get_args

import yaml

logger = logging.getLogger(__name__)

EmbedBackend = Literal["ollama", "sentence_transformers"]

# Package root is two levels up from this file: src/agentic_rag/config.py
_PACKAGE_ROOT = Path(__file__).parent.parent.parent
_DEFAULT_CONFIG_PATH = _PACKAGE_ROOT / "config" / "default.yaml"


@dataclass
class LLMConfig:
    model: str = "llama3.2"
    embed_model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434"
    request_timeout: float = 30.0  # seconds; applied to Ollama + OpenAI-compat clients


@dataclass
class RetrieverConfig:
    min_similarity: float = 0.35
    top_n: int = 20
    rrf_k: int = 60
    bm25_top_k: int = 10
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-2-v2"
    reranker_top_k: int = 5
    # Cross-encoder logit gate: candidates scoring below are dropped, letting
    # off-topic queries fall through to the next source (web). None disables.
    reranker_min_score: Optional[float] = -8.0


def _bare_id(page_id: str) -> str:
    """Notion shows ids with and without dashes."""
    return page_id.replace("-", "").lower()


@dataclass
class IngestionConfig:
    chunk_size: int = 800
    chunk_overlap: int = 100
    vision_model: str = "llava"
    # Notion pages whose PDFs may be read. PDFs anywhere else are never opened,
    # so a personal document stays private unless its page is added here.
    pdf_page_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pdf_page_ids is None:  # YAML key left empty
            self.pdf_page_ids = []
        if not isinstance(self.pdf_page_ids, list) or not all(
            isinstance(i, str) for i in self.pdf_page_ids
        ):
            raise ValueError("ingestion.pdf_page_ids must be a list of page id strings")

    def allows_pdfs(self, page_id: str) -> bool:
        allowed = {_bare_id(i) for i in self.pdf_page_ids}
        return _bare_id(page_id) in allowed


@dataclass
class GroqConfig:
    model: str = "openai/gpt-oss-20b"
    api_key: Optional[str] = None

    def is_configured(self) -> bool:
        return bool(self.api_key or os.environ.get("GROQ_API_KEY"))


@dataclass
class AzureOpenAIConfig:
    endpoint: str = ""
    api_key: Optional[str] = None
    deployment: str = "gpt-4o-mini"
    api_version: str = "2024-02-01"

    def is_configured(self) -> bool:
        return bool(
            self.endpoint and (self.api_key or os.environ.get("AZURE_OPENAI_API_KEY"))
        )


@dataclass
class RedisConfig:
    url: str = "redis://localhost:6379"
    ttl_seconds: int = 3600
    similarity_threshold: float = 0.95


@dataclass
class CatalogConfig:
    max_prompt_tokens: int = 4000
    prefilter_top_n: int = 30
    focus_top_k: int = 20
    history_turns: int = 3
    max_page_chars: int = 16000
    card_delay_seconds: float = 30.0
    max_consecutive_card_failures: int = 3


@dataclass
class RAGConfig:
    # Relative paths are resolved against the project root by load_config().
    chroma_path: Path = Path("./chroma_db")
    bm25_path: Path = Path("./bm25_index")
    feedback_db_path: Path = Path("data/feedback.db")
    catalog_path: Path = Path("data/catalog.json")
    collection_name: str = "notion_kb"
    max_tool_calls: int = 5
    embed_backend: EmbedBackend = "ollama"
    llm: LLMConfig = field(default_factory=LLMConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    groq: GroqConfig = field(default_factory=GroqConfig)
    azure_openai: AzureOpenAIConfig = field(default_factory=AzureOpenAIConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)


_DC = TypeVar("_DC")


def _parse_sub(cls: type[_DC], data: dict[str, Any]) -> _DC:
    """Construct a dataclass from a dict, ignoring unknown keys."""
    known = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in data.items() if k in known})


def resolve_config_path(path: Path | None = None) -> Path:
    """The YAML file load_config() reads: ``path``, else RAG_CONFIG_PATH, else default."""
    if path is not None:
        return path
    env_path = os.environ.get("RAG_CONFIG_PATH")
    return Path(env_path) if env_path else _DEFAULT_CONFIG_PATH


_PATH_FIELDS = (
    "chroma_path",
    "bm25_path",
    "feedback_db_path",
    "catalog_path",
)


def _anchor(p: Path) -> Path:
    return p if p.is_absolute() else _PACKAGE_ROOT / p


def _resolve_paths(cfg: RAGConfig) -> RAGConfig:
    """Anchor relative data paths at the project root, not the process CWD."""
    return dataclasses.replace(
        cfg,
        chroma_path=_anchor(cfg.chroma_path),
        bm25_path=_anchor(cfg.bm25_path),
        feedback_db_path=_anchor(cfg.feedback_db_path),
        catalog_path=_anchor(cfg.catalog_path),
    )


def load_config(path: Path | None = None) -> RAGConfig:
    """Load RAGConfig from YAML (see _load_unresolved) with data paths resolved."""
    return _resolve_paths(_load_unresolved(path))


def _load_unresolved(path: Path | None = None) -> RAGConfig:
    """Load RAGConfig from YAML, falling back to defaults for missing keys.

    Args:
        path: Path to a YAML config file. If None, checks the
              ``RAG_CONFIG_PATH`` env var, then falls back to
              ``config/default.yaml`` relative to the package root.

    Returns:
        A fully populated RAGConfig instance.
    """
    resolved = resolve_config_path(path)

    if not resolved.exists():
        logger.warning("Config file not found at %s; using all defaults.", resolved)
        return RAGConfig()

    try:
        raw: dict[str, Any] = yaml.safe_load(resolved.read_text()) or {}
    except yaml.YAMLError as exc:
        logger.warning(
            "Failed to parse config file %s: %s; using defaults.", resolved, exc
        )
        return RAGConfig()

    llm_cfg = _parse_sub(LLMConfig, raw.get("llm") or {})
    retriever_cfg = _parse_sub(RetrieverConfig, raw.get("retriever") or {})
    ingestion_cfg = _parse_sub(IngestionConfig, raw.get("ingestion") or {})
    groq_cfg = _parse_sub(GroqConfig, raw.get("groq") or {})
    azure_openai_cfg = _parse_sub(AzureOpenAIConfig, raw.get("azure_openai") or {})
    redis_cfg = _parse_sub(RedisConfig, raw.get("redis") or {})
    catalog_cfg = _parse_sub(CatalogConfig, raw.get("catalog") or {})

    top_level_keys = {
        *_PATH_FIELDS,
        "collection_name",
        "max_tool_calls",
        "embed_backend",
    }
    top_level = {k: v for k, v in raw.items() if k in top_level_keys}
    backend = top_level.get("embed_backend", "ollama")
    if backend not in get_args(EmbedBackend):
        # Fail fast: a typo here used to fall back to Ollama without any message.
        raise ValueError(
            f"{resolved}: embed_backend must be one of {get_args(EmbedBackend)}, "
            f"got {backend!r}"
        )
    for key in _PATH_FIELDS:
        if isinstance(top_level.get(key), str):
            top_level[key] = Path(top_level[key])

    try:
        return RAGConfig(
            **top_level,
            llm=llm_cfg,
            retriever=retriever_cfg,
            ingestion=ingestion_cfg,
            groq=groq_cfg,
            azure_openai=azure_openai_cfg,
            redis=redis_cfg,
            catalog=catalog_cfg,
        )
    except TypeError as exc:
        logger.warning(
            "Invalid top-level config values in %s: %s; using defaults.", resolved, exc
        )
        return RAGConfig(
            llm=llm_cfg,
            retriever=retriever_cfg,
            ingestion=ingestion_cfg,
            groq=groq_cfg,
            azure_openai=azure_openai_cfg,
            redis=redis_cfg,
            catalog=catalog_cfg,
        )
