"""Configuration and filesystem paths for the campaign allocation agent."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


def _default_repo_root() -> Path:
    """Resolve the challenge root that holds the supplied dataset/ directory.

    Supports both packaged layouts: the kickoff layout (solution in a `code/`
    directory beside `dataset/`) and the flat layout used by code.zip (solution
    files extracted beside or above `dataset/`). Falls back to the kickoff
    behaviour (parent of the code directory) when no dataset/ is found.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent.parent, Path.cwd(), Path.cwd().parent):
        if (candidate / "dataset").is_dir():
            return candidate
    return here.parent


class AppConfig(BaseModel):
    """Runtime paths and model configuration (free-tier defaults, no paid APIs)."""

    repo_root: Path = Field(default_factory=_default_repo_root)
    dataset_dir: Path | None = None
    code_dir: Path | None = None
    output_csv_path: Path | None = None
    gemini_api_key_env: str = "GEMINI_API_KEY"
    default_model: str = "gemini-2.5-flash"
    fast_model: str = "gemini-2.5-flash-lite"

    def model_post_init(self, __context: object) -> None:
        if self.dataset_dir is None:
            self.dataset_dir = self.repo_root / "dataset"
        if self.code_dir is None:
            self.code_dir = self.repo_root / "code"
        if self.output_csv_path is None:
            self.output_csv_path = self.repo_root / "output.csv"

    @property
    def campaign_briefs_dir(self) -> Path:
        assert self.dataset_dir is not None
        return self.dataset_dir / "campaign_briefs"

    @property
    def media_dir(self) -> Path:
        assert self.dataset_dir is not None
        return self.dataset_dir / "media"

    @property
    def scored_requests_csv(self) -> Path:
        assert self.dataset_dir is not None
        return self.dataset_dir / "marketing_requests.csv"

    @property
    def sample_requests_csv(self) -> Path:
        assert self.dataset_dir is not None
        return self.dataset_dir / "sample_marketing_requests.csv"

    @property
    def sample_output_csv(self) -> Path:
        assert self.dataset_dir is not None
        return self.dataset_dir / "sample_output.csv"

    @property
    def sqlite_paths(self) -> dict[str, Path]:
        assert self.dataset_dir is not None
        names = [
            "ab_tests",
            "ad_limits",
            "ads",
            "case_scopes",
            "delivery_report",
            "outcome_reports",
            "secondary_reports",
            "video_segment_metrics",
        ]
        return {name: self.dataset_dir / f"{name}.sqlite" for name in names}

    def has_free_gemini_key(self) -> bool:
        return bool(os.environ.get(self.gemini_api_key_env, "").strip())


DEFAULT_CONFIG = AppConfig()
