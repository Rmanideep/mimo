"""Application configuration loaded from environment variables."""

import sys
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Memory Palace backend."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Memory Palace"
    database_url: str = "sqlite:///./memory_palace_dev.db"
    vault_dir: Path = Path("./vault")
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "auto"
    auto_transcribe: bool = True
    keep_voice_audio: bool = False

    # Local AI (Ollama) and optional hosted providers
    llm_provider: str = "auto"  # auto | openrouter | gemini | ollama
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    openrouter_api_key: str = ""
    openrouter_model: str = "qwen/qwen4-35b-a3b"
    openrouter_embed_model: str = "google/gemini-embedding-2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"
    ollama_extract_model: str = "qwen3.5:4b"
    ollama_embed_model: str = "nomic-embed-text"
    auto_extract: bool = True

    default_user_id: str = "00000000-0000-0000-0000-000000000001"
    default_user_email: str = "founder@memorypalace.local"
    auth_secret: str = "memory-palace-local-dev-secret"


def _dotenv_value(name: str) -> str:
    """Read one value from backend/.env. A shell variable must not replace it."""
    path = Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'")
    return ""


settings = Settings()
# Hosted keys and model choices live only in backend/.env.
# Tests keep empty keys so a local key is never sent from pytest.
if "pytest" in sys.modules:
    settings.gemini_api_key = ""
    settings.openrouter_api_key = ""
else:
    settings.gemini_api_key = _dotenv_value("GEMINI_API_KEY")
    _chosen_model = _dotenv_value("GEMINI_MODEL")
    if _chosen_model:
        settings.gemini_model = _chosen_model
    settings.openrouter_api_key = _dotenv_value("OPENROUTER_API_KEY") or _dotenv_value("LLM_API_KEY")
    _openrouter_model = _dotenv_value("OPENROUTER_MODEL")
    if _openrouter_model:
        settings.openrouter_model = _openrouter_model
    _openrouter_embed_model = _dotenv_value("OPENROUTER_EMBED_MODEL")
    if _openrouter_embed_model:
        settings.openrouter_embed_model = _openrouter_embed_model
    _provider = _dotenv_value("LLM_PROVIDER")
    if _provider:
        settings.llm_provider = _provider
