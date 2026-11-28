"""Generate a fresh local .env only when it does not already exist."""

import secrets
from pathlib import Path

path = Path(".env")
if path.exists():
    raise SystemExit(".env exists; preserve its credentials or edit it explicitly")
admin, ingest, reader, chat, operator = [secrets.token_hex(24) for _ in range(5)]
path.write_text(
    f"POSTGRES_PASSWORD={admin}\nINGEST_PASSWORD={ingest}\nANALYTICS_PASSWORD={reader}\n"
    f"EAA_ADMIN_DATABASE_URL=postgresql+psycopg://analytics_ingest:{ingest}@localhost:5433/enterprise_analytics\n"
    f"EAA_DATABASE_URL=postgresql+psycopg://analytics_reader:{reader}@localhost:5433/enterprise_analytics\n"
    f"EAA_API_KEY={chat}\nEAA_ADMIN_API_KEY={operator}\nEAA_ENABLE_INFERENCE=false\n"
)
print("Generated .env with local-only credentials; no values are displayed.")
