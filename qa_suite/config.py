"""
Configuration for Nebula QA Suite.
"""

import os
from pathlib import Path
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QA_MODELS = ["claude-sonnet-5-5", "gpt-5.5"]


def _resolve_data_dir() -> Path:
    return Path(os.environ.get("NEBULA_DATA_DIR") or BASE_DIR)


def _resolve_candidate_models() -> list[str]:
    raw = ",".join(
        part
        for part in (
            os.environ.get("NEBULA_QA_MODEL", ""),
            os.environ.get("NEBULA_ARTIST_MODEL", ""),
            os.environ.get("NEBULA_SORTER_MODEL", ""),
            os.environ.get("NEBULA_MODEL", ""),
        )
        if part.strip()
    )
    configured = [m.strip() for m in raw.split(",") if m.strip()]
    return list(dict.fromkeys(configured + DEFAULT_QA_MODELS))


class QASettings(BaseModel):
    data_dir: Path = Field(default_factory=_resolve_data_dir)
    db_path: Path = Field(
        default_factory=lambda: Path(
            os.environ.get("NEBULA_QA_DB") or (_resolve_data_dir() / "nebula_qa.db")
        )
    )
    model_name: str = Field(default_factory=lambda: _resolve_candidate_models()[0])
    candidate_models: list[str] = Field(default_factory=_resolve_candidate_models)
    llm_base_url: str = Field(
        default_factory=lambda: os.environ.get("NEBULA_LLM_BASE_URL", "https://www.routeapi.ai/v1")
    )
    sheet_webapp_url: str = Field(
        default_factory=lambda: os.environ.get("QA_SHEET_WEBAPP_URL", "").strip()
    )
    sheet_token: str = Field(
        default_factory=lambda: os.environ.get("QA_SHEET_TOKEN", "").strip()
    )
    max_retries: int = Field(default=3, ge=1, le=10)
    max_exploratory_steps: int = Field(default=25, ge=1, le=100)
    max_doc_bytes: int = Field(default=25 * 1024 * 1024)

    @classmethod
    def from_env(cls) -> "QASettings":
        data_dir = _resolve_data_dir()
        db_path = Path(os.environ.get("NEBULA_QA_DB") or (data_dir / "nebula_qa.db"))
        return cls(data_dir=data_dir, db_path=db_path)


QA_SETTINGS = QASettings.from_env()
