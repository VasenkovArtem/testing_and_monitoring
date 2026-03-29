from __future__ import annotations

import re

from fastapi import HTTPException

from ml_service.schemas import PredictRequest

_RUN_ID_PATTERN = re.compile(r'^[0-9a-fA-F\-]{8,128}$')


def validate_run_id(run_id: str) -> str:
    if not run_id or not str(run_id).strip():
        raise HTTPException(status_code=422, detail='run_id must be a non-empty string')
    rid = str(run_id).strip()
    if len(rid) > 128:
        raise HTTPException(status_code=422, detail='run_id is too long')
    if not _RUN_ID_PATTERN.match(rid):
        raise HTTPException(
            status_code=422,
            detail='run_id must look like an MLflow run id (UUID/hex, 8–128 chars)',
        )
    return rid


def ensure_required_features(req: PredictRequest, needed_columns: list[str]) -> None:
    missing: list[str] = []
    for col in needed_columns:
        attr = col.replace('.', '_')
        if not hasattr(req, attr):
            missing.append(col)
            continue
        val = getattr(req, attr)
        if val is None:
            missing.append(col)
    if missing:
        raise HTTPException(
            status_code=422,
            detail={'error': 'missing_required_features', 'features': missing},
        )
