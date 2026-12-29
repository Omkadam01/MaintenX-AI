"""Environment-driven backend configuration (no hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Settings:
    app_name: str = "MaintenX AI"
    app_title: str = "MaintenX AI — Industrial Asset Intelligence & Predictive Maintenance API"
    version: str = "2.1.0"
    environment: str = os.getenv("MAINTENX_ENV", "development")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/maintenx.db")
    raw_data_dir: Path = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
    registry_dir: Path = Path(os.getenv("MODEL_REGISTRY_DIR", "models/registry"))
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    benchmarks_dir: Path = Path(os.getenv("BENCHMARKS_DIR", "benchmarks"))
    frontend_dist_dir: Path = Path(os.getenv("FRONTEND_DIST_DIR", "frontend/dist"))
    primary_subset: str = os.getenv("PRIMARY_SUBSET", "FD001")
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "500"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
    max_request_bytes: int = int(os.getenv("MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))
    rate_limit_rpm: int = int(os.getenv("RATE_LIMIT_RPM", "120"))
    # Optional API key for deployment boundary (if set, mutating/protected routes require X-API-Key)
    api_key: str = os.getenv("MAINTENX_API_KEY", "")
    # Bounded public recruiter demo mode: blocks ALL persistent mutation routes (promote, ack, maintenance)
    demo_mode: bool = os.getenv("MAINTENX_DEMO_MODE", "false").lower() in ("1", "true", "yes")
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
            ).split(",")
            if o.strip()
        ]
    )


settings = Settings()
