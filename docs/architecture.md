# Architecture

The CLI and FastAPI share the same component implementations. The plain LangChain
agent remains usable independently of the outer workflow and evaluation harness.

| Module | Responsibility / framework primitives |
|---|---|
| settings.py / models.py | Pydantic Settings, SecretStr and independent chat/embedding factories |
| sql.py | SQLDatabase discovery, SQLGlot scope/AST policy, SQLAlchemy bounded execution |
| chains.py | ChatPromptTemplate / LCEL / Pydantic SQLPlan and grounded Answer |
| rag.py | TextLoader / PyPDFLoader / RecursiveCharacterTextSplitter / PGVectorStore / retrievers |
| agent.py | create_agent / @tool / ToolStrategy / model and tool limit middleware |
| contracts.py | Immutable-source records, citation membership and numeric-cell checks |
| runtime.py | Shared tool/model/time budgets and repeated-call detection |
| workflow.py | StateGraph / SqliteSaver / interrupt / Command resume / bounded verification retry |
| service.py / api.py | Persistent session capabilities, authorization, request limits and resource ownership |
| evaluation.py | Versioned cases, reference SQL, scored denominators and actual exports |
| fixtures.py | Explicit scripted model and lexical embeddings for offline tests only |

## Data model

`customers -> orders <- regions`; `orders -> order_items <- products`;
`order_items -> returns`; `regions -> sales_targets`. Keys and monetary/refund
checks are enforced by PostgreSQL. Returns copy the sale basis through a composite
foreign key so their refund check can independently enforce proportional amounts.
Discount is a line total; refunds are recognized in the original order's period.

## SQL and tools

Every execution path uses the same SQLExecutor and SQLGlot policy. Accepted AST
nodes, tables and functions are allowlisted. A scope-aware check distinguishes
CTE aliases from real tables. Every query must read a business table, and a selected
number cannot be a constant. Joins need conditions on columns; cross joins, writes, locks,
qualified functions, system tables and unknown syntax are denied. Execution also
uses the SELECT-only role, read-only transactions, timeout and fetched-row cap.

The agent emits SQL directly; the standalone chain provides typed SQL planning and
bounded correction. The metrics tool consolidates sum, mean, return rate, period
comparison and ordered first-to-last trend. It operates on result-cell references,
not arbitrary ungrounded numbers. This avoids nested planning calls and several
near-identical tool wrappers while preserving all required capabilities.

## Retrieval updates

Documents carry document ID, version, category, department, page, filename, chunk ID
and content hash. Snapshot identity includes content and metadata. A changed corpus
builds a new vector table and then atomically updates the active manifest. Failed
builds cannot replace the old index. Removed/changed documents disappear from the
active snapshot. Readers use the same configured embedding identity/dimension;
changes require explicit reindex. Old snapshots remain for in-flight readers and
are maintenance artifacts, not active retrieval sources.

## Workflow and evidence

Scope checks catch bare ambiguous requests; the model can also request clarification.
Interrupt/resume preserves state in SQLite. Each run has at most 8 model calls and
12 tools; one targeted evidence retry shares those total budgets. Missing knowledge
is terminal. Retrieved text is untrusted data. Structured claims resolve to actual
cells; completed answers need observed sources. Truncated evidence, or a prose figure
absent from the evidence, downgrades completion to partial. If a model stops in plain
text after collecting evidence, one extra call requests the structured answer. Conversational context is bounded and scoped to its thread.

SQLite checkpoints and session tokens are durable across local restarts. This is
single-process persistence, not a multi-node production session architecture.

## Official references

- https://docs.langchain.com/oss/python/langchain/structured-output
- https://docs.langchain.com/oss/python/langchain/middleware/built-in
- https://docs.langchain.com/oss/python/integrations/vectorstores/pgvectorstore
- https://docs.langchain.com/oss/python/langgraph/interrupts
- https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- https://www.postgresql.org/docs/17/sql-grant.html

`SQLDatabase` and the document loaders come from langchain-community, whose current
release emits a deprecation warning. Their use is confined to `sql.py` and `rag.py`.
