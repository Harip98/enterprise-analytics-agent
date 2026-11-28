# Providers and the tested local profile

Chat and embedding models are configured independently. Inference is off by default.
Hosted OpenAI and Gemini integrations have configuration tests, but no live hosted calls
have been run. LangSmith tracing was not enabled.

| Integration | Verified scope |
|---|---|
| ScriptedChatModel | Real LangChain agent/tool loop, structured responses, errors and budgets using fixed scripts |
| Fixture keyword embeddings | 32-dimensional lexical hashing; in-memory and PostgreSQL retrieval |
| Ollama `nomic-embed-text` | Live 768-dimensional embeddings and pgvector retrieval; embeddings run on CPU |
| Ollama `qwen3:4b` | Live local workflow exercised; task results and failures are reported in [evaluation](evaluation.md) |
| OpenAI / Gemini | Factory and client configuration tests; no live model-quality or embedding-quality result |
| LangSmith | Explicit tracing context and default-off controls; no hosted tracing run |

## Reproduce the local evaluation profile

The holdout run uses Qwen3 4B on an NVIDIA RTX 3050 Ti laptop GPU with 4 GB VRAM.
It uses the following overrides, rather than the smaller defaults in `.env.example`:

```dotenv
EAA_ENABLE_INFERENCE=true
EAA_PROVIDER=ollama
EAA_MODEL=qwen3:4b
EAA_OLLAMA_URL=http://localhost:11434
EAA_OLLAMA_REASONING=true
EAA_OLLAMA_CONTEXT_TOKENS=8192
EAA_MAX_OUTPUT_TOKENS=4000
EAA_MODEL_TIMEOUT=240
EAA_REQUEST_TIMEOUT=480
EAA_OLLAMA_NUM_GPU=99
EAA_EMBEDDING_PROVIDER=ollama
EAA_EMBEDDING_MODEL=nomic-embed-text
EAA_EMBEDDING_DIMENSIONS=768
EAA_EMBEDDING_NUM_GPU=0
EAA_TRACING=false
```

Put these in the ignored `.env`, preserving the existing database and API credentials.
Pull both models, then reindex after changing embedding configuration:

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text
uv run analytics-agent ingest --reindex
uv run analytics-agent evaluate --live --postgres --mode workflow --split holdout --output data/generated/live-holdout
```

GPU value `99` requests all model layers; use it only if the model and context fit the
GPU. An empty value retains automatic placement. CPU embeddings avoid competing with
the chat model for GPU memory. For Docker, use the separate
`EAA_CONTAINER_OLLAMA_URL=http://host.docker.internal:11434` address.

Thinking models need room for both generation and the final structured answer. Earlier
local runs hit the output limit; that is an incomplete response, not evidence that a
business question has been answered. Increasing the limit prevents that particular
failure but does not establish answer quality. Cold loading and long tool sequences
also make this profile slow. Deadlines are checked between work steps; an in-flight
synchronous generation can finish later, as described in [security](security.md).

## Hosted providers and embeddings

Hosted chat requires `EAA_MODEL_API_KEY`. Hosted embeddings require their independent
`EAA_EMBEDDING_API_KEY`, provider, model and dimensions. Use a chat model that supports
tool calling and structured output. Availability and capabilities vary by model; client
construction does not establish successful inference.

Embedding dimensions must match the selected model. Changing provider/model/dimensions
requires `analytics-agent ingest --reindex`. The fixture model always has 32 dimensions;
its lexical retrieval scores are not semantic embedding results.

Set `EAA_TRACING=true` only when external uploads are intended and LangSmith is configured.
Traces may include synthetic rows and document passages. Future real-data use needs a
reviewed redaction and consent policy before tracing. CI enables neither hosted inference
nor hosted tracing.
