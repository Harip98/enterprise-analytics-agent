"""Run all checks against the dedicated local synthetic PostgreSQL database."""

import os
import subprocess
import sys

from analytics_agent.settings import Settings

settings = Settings()
if settings.admin_database_url is None or settings.database_url is None:
    raise SystemExit("Set dedicated test database URLs in .env")
os.environ["EAA_RUN_DB_TESTS"] = "1"
os.environ["EAA_TEST_ADMIN_DATABASE_URL"] = settings.admin_database_url.get_secret_value()
os.environ["EAA_TEST_DATABASE_URL"] = settings.database_url.get_secret_value()
raise SystemExit(
    subprocess.call(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--cov=analytics_agent",
            "--cov-report=term-missing",
            "--cov-fail-under=80",
        ]
    )
)
