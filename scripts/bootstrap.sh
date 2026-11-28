#!/bin/sh
set -eu
# psql identifier/literal quoting prevents password interpolation into SQL.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
  --set=ingest_password="$INGEST_PASSWORD" \
  --set=analytics_password="$ANALYTICS_PASSWORD" <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
REVOKE ALL ON DATABASE enterprise_analytics FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
CREATE ROLE analytics_ingest LOGIN PASSWORD :'ingest_password' NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE ROLE analytics_reader LOGIN PASSWORD :'analytics_password' NOSUPERUSER NOCREATEDB NOCREATEROLE;
GRANT CONNECT ON DATABASE enterprise_analytics TO analytics_ingest, analytics_reader;
GRANT USAGE, CREATE ON SCHEMA public TO analytics_ingest;
GRANT USAGE ON SCHEMA public TO analytics_reader;
ALTER ROLE analytics_reader SET default_transaction_read_only = on;
ALTER ROLE analytics_reader SET statement_timeout = '5s';
ALTER ROLE analytics_reader SET search_path = public;
ALTER DEFAULT PRIVILEGES FOR ROLE analytics_ingest IN SCHEMA public
  GRANT SELECT ON TABLES TO analytics_reader;
SQL
