"""Shared pytest fixtures for isolated SQLite database and FastAPI TestClient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.database import create_db_engine, get_db, init_db
from app.llm_provider import BaseLLMProvider, parse_json_payload
from app.main import app


class FakeLLMProvider(BaseLLMProvider):
    """Deterministic in-memory LLM stub returning queued raw text responses."""

    def __init__(
        self,
        responses: list[str | dict[str, Any]],
        *,
        provider_name: str = "groq",
        model_name: str = "fake-model",
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model,
        temperature: float = 0.1,
    ):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model.__name__,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLMProvider ran out of queued responses.")
        item = self._responses.pop(0)
        raw = json.dumps(item) if isinstance(item, dict) else item
        return parse_json_payload(raw, response_model)


@pytest.fixture()
def temp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_leads.db"


@pytest.fixture()
def db_session_factory(temp_db_path: Path):
    db_url = f"sqlite:///{temp_db_path.as_posix()}"
    test_engine = create_db_engine(db_url)
    init_db(test_engine)
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine, future=True
    )
    yield TestingSessionLocal, test_engine
    test_engine.dispose()


@pytest.fixture()
def client(db_session_factory):
    TestingSessionLocal, _engine = db_session_factory

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
