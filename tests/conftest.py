"""Prepare an explicitly authorized dedicated PostgreSQL database from empty state."""

import os

import pytest
from sqlalchemy import create_engine

from analytics_agent.schema import metadata
from analytics_agent.seed import generate, seed_database


@pytest.fixture(scope="session", autouse=True)
def prepare_dedicated_database():
    if os.getenv("EAA_RUN_DB_TESTS") != "1":
        return
    engine = create_engine(os.environ["EAA_TEST_ADMIN_DATABASE_URL"])
    try:
        metadata.create_all(engine)
        seed_database(engine, generate())
    finally:
        engine.dispose()
