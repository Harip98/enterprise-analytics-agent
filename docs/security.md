# Security model

This is an isolated portfolio demonstration using synthetic data. Credentials,
checkpoints and generated artifacts are excluded from Git and Docker build context.
The container runs as a non-root user, binds locally through Compose, and uses
independent reader and ingestion database logins. Use TLS and a real identity
provider before making any public deployment; no public deployment is included.

| Boundary | Controls |
|---|---|
| User/model SQL | One SELECT over business tables; AST/scope/function/table allowlists; no constant-only figures |
| Database | SELECT-only grants; no schema CREATE/TEMP; read-only transactions; 5s timeout |
| Results | Bounded fetch; evidence IDs; duplicate-column denial; truncation disclosure |
| Agent loop | 8 model calls, 12 tool calls (repeats count but do not rerun), provider/request deadlines |
| Model output | Pydantic schema, citation membership, numeric-cell checks, prose figures matched to evidence |
| Retrieval | Fixed local directory; 100 files max; 2MB/file; no remote ingestion; symlink confinement |
| Index update | Immutable snapshots, atomic manifest switch, embedding identity/dimension checks |
| API | Constant-time API-key checks, independent ingestion key (blank disables ingestion), random session capabilities |
| API resources | 32KiB streamed-body cap; 4000-char question; concurrency/session/turn limits |
| Sessions | Token hashes stored locally; per-session busy lock; idle sessions and their history expire (24 h default) |
| Telemetry | Explicit tracing context overrides ambient tracing settings; off by default |

Rejected SQL never executes. Writes and multiple statements end the run. Other
rejections, such as an unapproved function or unknown table, are returned to the model
so it can correct the query within its call budget; the corrected query passes through
the same policy. The standalone SQL chain permits at most two corrections.

The parser is not a database sandbox. Some PostgreSQL metadata and built-in
functions remain accessible to a raw authenticated DB client. The application
allowlists close those routes for model tools; protect the credentials separately.
Query timeouts mitigate expensive joins but do not provide a complete database
workload governor. SQLite is an offline invariant test, not the permissions oracle.

Citation membership does not establish semantic faithfulness. Structured numbers are
matched to result cells. Figures in prose must appear in the cited evidence or the
question, otherwise the answer is downgraded to `partial` and lists them. A real figure
described wrongly, a constant hidden inside arithmetic on a column, and causal claims
are not caught.
Prompt-injection resistance rests on bounded tools and database permissions, not
a guarantee that a model will ignore all malicious prose. No live adversarial model
benchmark has been run.

An HTTP timeout returns a response while an already-running synchronous provider
call may finish in the background. Its concurrency slot remains held until that
worker exits, and tools check their deadline before more work. Python threads are
not forcibly killed. Provider/socket/DB timeouts bound normal dependency behavior;
a malicious or broken in-process plugin would require process isolation.

Use one API worker. Multiple processes would need distributed rate/resource
controls and coordinated session/index maintenance. Protect the local state volume.
Expired sessions are removed when a new session is created; there is no user management.
