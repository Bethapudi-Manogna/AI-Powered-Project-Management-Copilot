"""Shared pytest fixtures including a lightweight async MongoDB fake."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.main import create_app


@dataclass
class _InsertOneResult:
    inserted_id: ObjectId


@dataclass
class _InsertManyResult:
    inserted_ids: list[ObjectId]


@dataclass
class _DeleteResult:
    deleted_count: int


@dataclass
class _UpdateResult:
    matched_count: int
    modified_count: int


def _matches(doc: dict[str, Any], query: dict[str, Any]) -> bool:
    for key, expected in query.items():
        if doc.get(key) != expected:
            return False
    return True


class FakeCursor:
    """Async-compatible cursor supporting sort() and to_list()."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, field: str, direction: int) -> "FakeCursor":
        reverse = direction < 0
        self._docs.sort(
            key=lambda item: item.get(field) if item.get(field) is not None else "",
            reverse=reverse,
        )
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        if length is None:
            return [deepcopy(d) for d in self._docs]
        return [deepcopy(d) for d in self._docs[:length]]


class FakeCollection:
    """Minimal async MongoDB collection mock for fast deterministic unit tests."""

    def __init__(self, unique_field: str | None = None) -> None:
        self.docs: list[dict[str, Any]] = []
        self.unique_field = unique_field

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if _matches(doc, query):
                return deepcopy(doc)
        return None

    def find(self, query: dict[str, Any] | None = None) -> FakeCursor:
        q = query or {}
        matched = [deepcopy(doc) for doc in self.docs if _matches(doc, q)]
        return FakeCursor(matched)

    async def insert_one(self, doc: dict[str, Any]) -> _InsertOneResult:
        copy_doc = deepcopy(doc)
        if self.unique_field:
            val = copy_doc.get(self.unique_field)
            if any(d.get(self.unique_field) == val for d in self.docs):
                raise DuplicateKeyError(f"Duplicate key on {self.unique_field}")
        if "_id" not in copy_doc:
            copy_doc["_id"] = ObjectId()
        self.docs.append(copy_doc)
        return _InsertOneResult(inserted_id=copy_doc["_id"])

    async def insert_many(self, docs: list[dict[str, Any]]) -> _InsertManyResult:
        ids: list[ObjectId] = []
        for doc in docs:
            res = await self.insert_one(doc)
            ids.append(res.inserted_id)
        return _InsertManyResult(inserted_ids=ids)

    async def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        upsert: bool = False,
    ) -> _UpdateResult:
        set_data = update.get("$set", {})
        for doc in self.docs:
            if _matches(doc, query):
                doc.update(deepcopy(set_data))
                return _UpdateResult(matched_count=1, modified_count=1)
        if upsert:
            new_doc = deepcopy(query)
            new_doc.update(deepcopy(set_data))
            await self.insert_one(new_doc)
            return _UpdateResult(matched_count=0, modified_count=1)
        return _UpdateResult(matched_count=0, modified_count=0)

    async def delete_one(self, query: dict[str, Any]) -> _DeleteResult:
        for idx, doc in enumerate(self.docs):
            if _matches(doc, query):
                self.docs.pop(idx)
                return _DeleteResult(deleted_count=1)
        return _DeleteResult(deleted_count=0)

    async def delete_many(self, query: dict[str, Any]) -> _DeleteResult:
        before = len(self.docs)
        self.docs = [doc for doc in self.docs if not _matches(doc, query)]
        return _DeleteResult(deleted_count=before - len(self.docs))


class FakeDatabase:
    """Minimal dictionary-like database providing named collections."""

    def __init__(self) -> None:
        self._collections: dict[str, FakeCollection] = {
            "users": FakeCollection(unique_field="email"),
            "revoked_tokens": FakeCollection(unique_field="jti"),
            "projects": FakeCollection(),
            "tasks": FakeCollection(),
        }

    def __getitem__(self, name: str) -> FakeCollection:
        if name not in self._collections:
            self._collections[name] = FakeCollection()
        return self._collections[name]


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        MONGODB_URI="",
        GEMINI_API_KEY="",
        JWT_SECRET_KEY="test-secret-key-for-unit-tests-at-least-32-chars",
        ENVIRONMENT="test",
    )


@pytest.fixture()
def fake_db() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture()
def client(test_settings: Settings, fake_db: FakeDatabase) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = lambda: fake_db
    with TestClient(app) as test_client:
        yield test_client
