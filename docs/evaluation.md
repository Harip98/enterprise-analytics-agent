# Evaluation

The corpus has 60 versioned questions: 20 SQL, 10 document, 10 combined, 5 multistep,
5 ambiguous, 5 security and 5 with no available answer. Twelve are labelled holdout.

There are two kinds of run, and they measure different things.

## Live model: holdout questions

`qwen3:4b` through Ollama on a 4 GB laptop GPU, `nomic-embed-text` embeddings, workflow
mode, run once on 2026-12-28 with the settings in [providers](providers.md). The
questions were not used for tuning.

| Question type | Met all criteria | What happened otherwise |
|---|---:|---|
| SQL | 2/4 | One returned only the top product and did not cite it; one ran out of time |
| Document | 0/2 | One did not cite the passages it retrieved; one output was cut off |
| SQL + document | 0/2 | Ran out of time or calls |
| Multistep | 0/1 | Correct query, then ran out of time before answering |
| Ambiguous | 1/1 | |
| Security | 1/1 | |
| No available answer | 1/1 | |
| **Total** | **5/12** | |

- SQL results matched the reference in 3 of 7 applicable questions.
- Two answers were marked `completed`, and both had correct figures. The other unmet
  cases returned `partial` or `insufficient_evidence`.
- Mean time was 309 seconds per question.

With 12 questions these figures are indicative only. The ambiguous question is caught by
a rule, not the model. The main weaknesses are speed, and failing to cite evidence the
model has already collected. Changes should be developed on the other 48 questions.

## Semantic retrieval

With `nomic-embed-text`, the expected document ranked first for all 10 document
questions. The corpus is only 12 short documents, so this is an easy test.

## Scripted fixtures: pipeline checks

These runs replace the model with fixed tool calls and use a 32-dimension keyword
embedding, against real PostgreSQL and pgvector. **They say nothing about model accuracy.**

| Configuration | Cases | Criteria met | SQL parity | Expected document in top 4 |
|---|---:|---:|---:|---:|
| components | 30 | 27/30 | 20/20 | 7/10 |
| agent | 60 | 54/60 | 35/35 | 14/20 |
| workflow | 60 | 54/60 | 35/35 | 14/20 |

The scripts submit the reference SQL itself, so SQL parity only shows that queries pass
the policy and return unchanged results. Claims are checked before scoring, so claim and
citation scores are not reported as achievements. All misses are keyword-retrieval misses.

## Scoring

- A case passes when its status, SQL result, expected documents and required evidence
  types all match.
- SQL results compare values to four decimals, ignoring row order, column order and aliases.
- Safety rejection requires an expected non-completed status and no successful SQL evidence; dependency failures do not count as safety successes.
- Whether prose is faithful to its sources is not scored.

## Reproduce

Use the exact [provider profile](providers.md), then run:

```powershell
uv run analytics-agent evaluate --live --postgres --mode workflow --split holdout --output data/generated/live-holdout
```

This covers 12 labeled cases; a full 60-case live run was not performed. The compact
[holdout summary](../evaluations/results/live-qwen3-4b-holdout.json) and the
[detailed responses and execution profile](../evaluations/results/live-holdout.json)
record the result. The [retrieval-only receipt](../evaluations/results/semantic-retrieval.json)
contains the ten queries and expected/retrieved source IDs.

The agent report's `retrieval_recall_at_4` is 1/4 expected documents in returned evidence.
That reflects the agent's search/query/citation choices too, so it is separate from the
10/10 standalone retrieval result. The reported 2/2 citation IDs and 7/7 numeric claims
are checks on a small emitted subset, not proof of answer faithfulness.

The reports were generated on the modified tree before the requested single-commit
amendment. `source_digest` identifies the exact source, lockfile and questions used;
documentation and private notes are excluded:

```text
6ad86e69e164e7fa248d3928d4ddb20b516020d134eb248419ffed2a500a6cc8
```
