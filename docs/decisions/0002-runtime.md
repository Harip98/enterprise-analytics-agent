# ADR 0002: bounded frameworks and explicit evidence

Status: accepted.

Use current create_agent / ToolStrategy and StateGraph APIs instead of a custom
agent loop. Consolidate period comparison and trend calculations into one typed
metric tool. The agent may propose SQL directly; the standalone LCEL SQL pipeline
remains an independently callable baseline. Both execute through one SQL policy.

Use SQLite for durable single-process graph checkpoints and session capability
hashes. This satisfies restart persistence without adding distributed infrastructure.
Session identifiers alone authorize nothing; capabilities are checked by the API
service before graph access. The admin ingestion key is independent of chat.

Use immutable pgvector tables and atomic manifest activation for corpus updates.
This trades extra storage for clear failure behavior and avoids partially replaced
active documents. Old tables need explicit offline maintenance. Embedding identity
and dimensions prevent mixing configurations; updates include metadata changes.

A targeted retry is allowed once when generated evidence references fail validation,
sharing the total request budget. Unsupported facts stop with insufficient evidence.
No semantic judge is added without evidence and budget for its cost and reliability.

Offline model scripts are separate developer fixtures. They exercise actual
framework control paths but do not implement natural-language routing or provide
model-quality estimates. Default embeddings are explicitly lexical fixtures;
semantic retrieval requires an intentionally enabled integration and reindex.
