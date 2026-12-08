# lite-mem Design Document

> Status: S0–S14 done (2026-11-11 to 11-22; S13 = `context()`, S14 = embeddings now come from lite-model's `embed()`). Work follows the stages in section 12; when a stage changes behaviour, update this document in the same commit.

## 1. Overview

lite-mem is a lightweight memory engine that is **readable, changeable and deployable on its own**. It has two purposes:

1. **Learning**: every step that turns a conversation into long-term memory is code written in this repo, and can be compared quantitatively.
   - Each step: extract facts, decide how a new fact relates to old ones (add, update, delete, duplicate), store, hybrid search, consolidate, forget.
   - The reference is mem0: on the same eval data, compare how lite-mem and mem0 2.2.1 each perform.
2. **General memory layer**:
   - It can be used as a Python library or run as a standalone service (`litemem serve`, or the Docker image directly).
   - Any agent or application can use it to remember its users.
   - [llm-steward](https://github.com/ArthurGao/llm-steward) is the first host: llm-steward does governance, lite-mem does the memory itself.

It is a sister project to [lite-rag](https://github.com/ArthurGao/lite-rag). lite-rag handles document knowledge (chunking, retrieval, answering); lite-mem handles facts about "people" (who, where, what they like, what changed). The two share engineering conventions: the same Protocol style, PostgreSQL + pgvector, namespace isolation, a switchable LLM, eval-driven work.

### Origin

lite-mem's first logic came from code llm-steward was already running (since 2026-11-11, llm-steward can extract memories itself for engines that cannot extract):

- Extraction: `backend/src/llm_steward/pipeline/extract.py`, `prompts/extract_facts.j2`.
- Conflict resolution: `pipeline/conflict.py`, `prompts/resolve_conflict.j2`.

lite-mem turns these two steps into a complete pipeline inside the engine, adds storage, history, search, consolidation and forgetting, and can be used on its own without llm-steward.

### Goals

- **Zero cost by default**: Ollama provides the embedding (`bge-m3`) and the LLM (`qwen3:8b`); storage is PostgreSQL + pgvector.
- **Library and service share one core**: `MemoryEngine` is the only implementation; the HTTP service is just a wrapper around it.
- **Every part is pluggable**: `Extractor`, `Resolver`, `Embedder`, `Store` and `LLM` are all Protocols; changing an implementation only needs a config change.
- **Memories have history**: every change to every memory (add, update, delete, merge) is appended to the history table, with the reason, the model that made it, and the time. It supports "what were this person's memories at a given point in time" (`as_of`).
- **Measurable**: it ships its own eval, covering extraction, whether updates are correct, search recall, and question-answering accuracy. The same data is compared side by side under different configs, and against mem0.
- **Switchable LLM**: since S12 through lite-model: `ollama`, `openai` (any OpenAI-compatible endpoint), `anthropic`, `gateway` (llm-gateway), `litellm`, by config only; there is no fallback chain.

### Non-goals (v1)

- **No governance**: review, end-user confirmation, trust grading and GDPR flows (except full deletion per user, see §4) are left to upper-layer systems such as llm-steward.
- **No document knowledge base**: that is lite-rag's job.
- **No knowledge graph in v1**: an entity and relation graph is considered after S10 (see §12).
- **No distribution**: one PG instance is enough. The target scale is a million memories per namespace and a thousand memories per user.

### Where each of the four kinds of memory lives (2026-11-27)

The common split is Working / Episodic / Semantic / Procedural. lite-mem only handles "long-term facts that come from conversations"; the rest is handled by other modules in the workspace:

| Type | What it stores | Example | Where it lives | Reason |
| --- | --- | --- | --- | --- |
| Working | State of the current task | Which step it is at, which actions are still to do | **lite-agent** (append-only event log + projection, session store, pause / resume); **lite-context** (`fit()`, the caller-stored `ContextState`, `Transcript`) | Produced during a run and gone when it ends; needs exact order and replay, not similarity search. lite-mem's `session_id` is only a scope that limits who can see a long-term memory; it does not store task state |
| Episodic | Things that happened | An architecture decision made last week | **lite-mem** `type=episodic` | Decays by default with a 30-day half-life (§5); rendered as "happened that day" (§5 context); a maintenance job can summarise it into semantic (§6, off by default) |
| Semantic | Stable facts | About a user: "lives in Auckland"; about an organisation: "company structure" | Atomic facts about a person extracted from conversations: **lite-mem** `semantic` / `profile` (`profile` has one current value per key); organisational knowledge in full documents: **lite-rag** / the llm-steward knowledge base | Document knowledge needs chunking, provenance, citations and governance; it is not a one-sentence fact (see "No document knowledge base" above) |
| Procedural | Skills and rules | A security review procedure | A one-sentence preference ("the user likes to write tests first"): **lite-mem** `type=procedural`; a multi-step procedure: **lite-agent skills** (`SkillDir` reads `<name>/SKILL.md`, the system prompt holds only an index, the model calls `load_skill` on demand) | A procedure is a versioned file maintained by the host and should not be extracted by a model from conversations: one wrong step, or someone injecting a "rule" in a conversation, would be treated as an instruction to follow from then on |

So `procedural` in lite-mem means a **preferred way of doing things**, not the procedure itself. To use all four kinds together in one agent, one piece is still missing: an adapter from lite-agent's `Memory` protocol to lite-mem (lite-agent design §6; today there is only the test-only `NotesMemory`).

### Memory lifecycle operations (2026-11-27)

The six common operations, compared with what lite-mem can do now (details in §3, §4, §6):

| Operation | Supported | What it is in lite-mem |
| --- | --- | --- |
| Create (store new information) | Yes | `add(infer=true)` (extraction + conflict resolution), `add(infer=false)` (verbatim), `remember` (the caller supplies one fact) |
| Retrieve (fetch relevant information) | Yes | `search` (vector + BM25 + RRF, weighted, optional `follow_up`), `context()`, `get`, `list_memories`, `history`, `as_of` |
| Update (change outdated information) | Yes, two ways | Wording: `update` = CORRECT, id unchanged; the fact changed: SUPERSEDE, new id, the old row is closed but kept (conflict resolution and a new `profile` value both go this way) |
| Validate (check it is still correct) | Mostly no | Only validation at write time (the model proposes, code decides, a check for omissions after extraction). Once written, nothing checks whether an old memory is still correct; `maintain`'s merge is not verification. Human confirmation belongs to llm-steward's governance layer. See §13 |
| Expire (remove temporary information) | Yes | `expires_at` (not retrievable as soon as it expires, `maintain` records EXPIRE); forgetting (decayed below a threshold and not hit for a long time, off by default) |
| Delete (delete under a retention policy) | Partly | `delete` is a soft delete (closes the row, records DELETE, the original text and history remain); the only hard delete is `erase(user_id)`. There is no physical purge by retention policy; closed rows stay forever. See §13 |

## 2. Data flow

```
Write (infer=true):
  messages → Extractor (LLM, extract_facts.j2) → candidate facts[]
           → for each fact: hybrid search for related memories in the same scope, top-n
           → Resolver (LLM, resolve_conflict.j2) → ADD / UPDATE / DELETE / NOOP (code validates the target id)
           → Store (one transaction: memory row + vector + postings + history event) → MemoryEvent[]
Write (infer=false):  each user message verbatim (after sensitive-information screening) → Store; no dedup (for dedup use infer=true or maintain's merge)
Write (remember):     one fact given by the caller (type, key, importance, expiry) → Store
Search:  query → Embedder → vector top-n ┐
         query → tokenise (jieba) → BM25 top-n ┴→ RRF → weights (importance × time decay × confidence) → top-k MemoryHit
Maintain (scheduled): consolidate (merge similar memories, summarise old episodic into semantic) · forget (expired, decayed below the threshold)
```

## 3. Components and interfaces

All interfaces are `typing.Protocol`; tests use fake implementations and do not depend on the network or models.

| Interface | Methods | Default implementation | Other implementations |
| --- | --- | --- | --- |
| `Extractor` | `extract(messages) -> Extraction` (facts + provenance) | `LlmExtractor` (`extract_facts.j2`, structured output) | `testing.RuleExtractor` (for tests: one fact per user message) |
| `Resolver` | `resolve(new, related) -> Resolution` (includes `remainder`) | `LlmResolver` (`resolve_conflict.j2`) | `AddOnlyResolver` (add only, to compare with mem0 2.2.1's behaviour) |
| `Consolidator` | `merge(memories) -> MergeDecision`, `summarise(episodes) -> Summary[]` | `LlmConsolidator` (`consolidate_merge.j2`, `consolidate_summarise.j2`) | — |
| `Embedder` | `embed(texts) -> vectors`, `dim`, `model` | Ollama `bge-m3` | OpenAI-compatible |
| `Store` | See §4 | `PgStore` | `SqliteStore` (sqlite-vec + its own inverted index, S7b, embedded) |
| Context (S13, not a Protocol) | `MemoryEngine.context(query, scope, …, token_budget, language) -> MemoryContext(text, hits)` | `lite_mem.context` (`context.j2`, no model call) | — |
| `LLM` | `structured(role, system, payload, schema) -> (result, provenance)` | `LiteModelLLM`: connects to lite-model (since S12), any OpenAI-compatible endpoint (including Ollama `/v1`), Anthropic (extra), llm-gateway, LiteLLM | `testing.FakeLLM` (based on lite-model's `FakeModel`) |

- **Role**: `extract`, `resolve`, `consolidate`. Config maps a role to a backend and a model; every LLM call names only the role, never a model name.
  Since S12 model calls are made by lite-model (its design §12): the config is lite-model's `ModelsConfig` (`LITEMEM_LLM__BACKEND`, `__MODEL`,
  `__ROLES`, `__BACKENDS`, `__REASONING_EFFORT`…), validated as a whole at startup (`open_components`); there is no fallback, and retries stay on the same model.
  None of the three roles may be routed (LiteLLM routing aliases are rejected at startup): a memory written by a model the router picked cannot be compared with the configured model.
- **Provenance**: every memory or change produced by a model carries `provider:model` (written into the history event): provider is lite-model's backend name
  (default `openai`, so the format is the same as records from before S12), and model is the model the response says actually answered.
- **Code decides** (same approach as llm-steward):
  - If the target of a model's UPDATE/DELETE is not among the candidates, it is not executed and is handled as ADD;
    prompts list candidates (EXISTING, FACTS, EPISODES) with a short id from their position (`m0`..`m{n-1}`), and code maps it back to the memory (only that exact form;
    anything else is not a candidate). A small model copies a short id reliably; a garbled uuid used to become an ADD, a duplicate of a
    current fact. Not bare integers: with `0..n-1` qwen3:8b stopped choosing UPDATE ("Started eating fish again" vs "Is vegetarian":
    0/8 UPDATE, uuid 8/8, `m0`.. 8/8; eval 2026-12-07, emma's vegetarian stale in 3/3 runs);
  - a new fact whose text equals (up to case and spacing) a current memory of exactly the same scope among its related memories, or a fact
    this batch already accepted, is dropped without a `resolve` call, like a NOOP;
  - Extraction results are trimmed of whitespace, de-duplicated, and capped in count and length.
  - The extractor sends only `LANGUAGE` and `MESSAGES`: no observed date (tried 2026-12-06, withdrawn 2026-12-07, see §12). A relative
    time ("on Monday") is stored as said until an `observed_at` API and an eval case that measures it exist.

### Shape of a memory

| Field | Description |
| --- | --- |
| `id` | UUIDv7, generated by lite-mem |
| `namespace` | Required, the unit of isolation (see §4) |
| `user_id` / `agent_id` / `session_id` | scope; all empty means shared within the namespace |
| `content` | One atomic fact, a short sentence |
| `type` | `semantic` (fact), `episodic` (something that happened), `procedural` (a preferred way of doing things), `profile` (a current value with a `key`) |
| `key` | Only for `profile`: under one scope a key has only one current value, and a new value replaces the old one |
| `importance`, `confidence` | 0–1; the model gives the initial value at extraction, and code clamps it into range |
| `valid_from` / `valid_to`, `superseded_by` | Validity interval; on update the old memory gets `valid_to` and `superseded_by` and is **not deleted** |
| `source` | Origin (an episode id or message id given by the caller), optional |
| `metadata` | The caller's key-value pairs, can be filtered on (equality) |
| `access_count`, `last_accessed_at` | Updated on a search hit, used for decay and forgetting |

The history table `memory_events` is append-only: `(memory_id, op, before, after, reason, produced_by, at)`. The ops are:

- `ADD`: a new memory;
- `CORRECT`: fix the wording in place, id unchanged (the same fact, written better);
- `SUPERSEDE`: the fact changed, a new id replaces the old row, and the old row gets `valid_to` and `superseded_by` (a new value for a profile key, and an UPDATE decision from conflict resolution, both end up as this);
- `DELETE`: retire;
- `MERGE`: merge (S7);
- `EXPIRE`: expire (S7).

All write operations go through the same engine entry point `_apply` (add, supersede, correct, retire), all record `produced_by`, and a whole batch runs in one transaction.

## 4. Storage and ids

### PostgreSQL backend (default)

- Its own schema `lite_mem` (it can share one PG instance with lite-rag's `lite_rag` and llm-steward's `steward`, each using its own schema).
- Tables:
  - `memories`;
  - `memory_vectors_<dim>`: one table per dimension (no ANN index: search computes exactly inside the scope, see §5; since S8 no HNSW is built, and migration 0004 drops the old one);
  - `memory_postings`: the inverted index for the self-written BM25, tokenised with jieba;
  - `memory_events`;
  - `namespaces`: records the embedding model, dimension and tokenizer, and refuses to open on a mismatch;
  - `idempotency`: the idempotency key and the result of its first write.
  - The HTTP service's API keys are not in the database: they are in config (`LITEMEM_SERVER__API_KEYS`, only the sha256 is stored, see §7).
- **One write is one transaction**: the memory row, vector, postings and history event all succeed or all roll back. mem0 2.2.1 does not give this guarantee (its history is in a separate SQLite file).
- Migrations use its own `litemem migrate`, the same way as lite-rag.

### SQLite backend (S7b, optional, extra `sqlite`)

- `LITEMEM_DATABASE_URL=sqlite:///<file>`: one file, no server, suited to single-machine and embedded use. Tables are created on open (`PRAGMA user_version` records the version); `litemem migrate` works too.
- The tables are the same as in PG (`memories`, `memory_events`, `memory_postings`, `namespaces`, `idempotency`), with the vectors in one `memory_vectors` table (float32 blob). The constraints are the same too: the partial unique index for a profile's current value, `valid_to >= valid_from`, and the `superseded_by` foreign key checked deferred until commit.
- Vectors: sqlite-vec's `vec_distance_cosine`, sorted exactly among the filtered rows (same as PG: filter first, then compute distance; a `vec0` virtual table takes the nearest k rows first and then filters, which misses this scope's memories, which is what llm-steward's native store does).
- Keywords: FTS5 is not used, because its bm25 is a different formula and the two stores would rank differently. It uses the same inverted-index table as PG, and the score is computed with the functions in `keyword.py`, so both stores rank the same.
- Transactions: one connection per thread, WAL, every transaction is `BEGIN IMMEDIATE`, and writers are serialised by the database; PG's row locks and advisory locks are not needed here. Reads also wait for the writer (`busy_timeout` defaults to 10 seconds): enough for a single machine; use PG when there are many concurrent writes.
- Times are stored as fixed-width UTC ISO text (text order is time order); a time without a timezone is rejected at the engine entry. Metadata filtering is jsonb containment, as in PG (the rules of `@>`: a nested object only needs to be contained, an array only needs to have the element, `true` does not equal `1`), implemented with a function registered into SQLite.

### Namespace (mandatory)

- An engine is bound to one namespace (such as `app` or `steward/<namespace_id>`). Every read and write carries it, and no API can cross namespaces.
- Full deletion per user: `erase(user_id)` deletes all of that user's memories, vectors, postings and history. This is the only hard delete, provided for GDPR-type requests.

### General rules

- **Invalidate, never delete**: supersede, delete, merge and expire only write `valid_to` and history, and `as_of` can look back.
- **A correction applies retroactively to `as_of`**: `CORRECT` changes the wording of the same fact, so `as_of` sees the corrected text; the text before the change is in the history. When the fact itself changed, use supersede, not correct.
- **An index is bound to its model**: changing the embedding model means creating a new namespace and writing the memories into it again (there is no `litemem reindex` command: the v1 way is a new namespace plus a rewrite); it cannot be replaced in place.
- **Limits** (the same in library, CLI and HTTP, S8): at most 200 messages per write and at most 20,000 characters per message; `list_memories` can be paged (`limit` at most 10,000, HTTP default 1000); `top_k` at most 100; one service process opens at most `LITEMEM_SERVER__MAX_NAMESPACES` (default 1000) namespaces.
- **Sensitive information**: content, text values in metadata, and event reasons all go through the same screening (`lite_mem.sensitive`).
- **Idempotency**: the caller can pass an `idempotency_key` (for example an episode id). A write with the same key runs only once, and a retry returns the first result. mem0 2.2.1 does not give this guarantee, and llm-steward needs it.

## 5. Search

- Hybrid search: the vector top-n and the BM25 top-n are fused with RRF, then multiplied by the following weights:
  - Importance: `1 + boost × importance`;
  - Time decay: a half-life by type, 30 days by default for episodic, no decay for the others;
  - Confidence: below 0.5 is multiplied by 0.8.
- Filters: scope (its own, plus shared: only memories whose user, agent and session are all empty are shared), type, metadata (jsonb containment), `as_of` (the version in force at a given moment).
- The result is `MemoryHit(memory, score, relevance, via)`: `memory` is the whole memory; `relevance` is the fused relevance, and `score` is that multiplied by the weights. Scores are comparable only within lite-mem; `via` is set only for hits from the second round (see below).
- The "related memories" used by conflict resolution go through the same search, only restricted to the **exact same scope** and only to currently valid memories. The filter has two modes: `visible` (what this scope can see: its own, all of its sessions when no session is given, optionally including shared) and `exact` (exactly this scope, the session must match too, no shared).
- Vector search computes the distance exactly over the filtered rows (first materialise the rows visible to that scope, then compute cosine) and returns (id, similarity); when searching by scope a scope only has a thousand or so memories, so the exact computation is cheap, and a nearer vector in another scope cannot cause missed recall. The ANN index (HNSW) is kept for later queries that are not by scope, and will be built then.
- **Second-round search** (S10, `follow_up=N`, default 0 meaning off, at most 3 and not above `top_k`): for questions that need two memories to answer ("where does my sister work": first find "Lily is my sister", then find the facts about Lily). For each of the first round's top N hits, take the **words not in the question** (same tokenizer), embed them in one batch, and search once each under the same filters, taking at most 2 new hits per hit (`FOLLOW_UP_HITS`); the result is the first half of the first round (rounded up), then the second-round hits (`via` = through which hit), then filled up to `top_k` with what is left of the first round. Scores from the two rounds are not comparable, so the order is the ranking. Every hit counts as one access. Model calls are outside the transaction, so one search with the second round on is two transactions: in the second transaction the first round is re-ranked with the question's vector, and everything returned comes from the same snapshot (anything superseded or deleted in between is not returned). The parameter range is checked by the engine, the same in library, CLI and HTTP (in HTTP it is a 400, like `top_k`). Why there is no graph, and where the parameters come from: see the S10 record in §12.
- **Context for prompts** (S13, `context`): it is just the result of one `search`, rendered in order into text that can go straight into a prompt; library, CLI (`litemem context`) and HTTP all have it, so a user of lite-mem alone does not have to assemble it. One line per memory (newlines and extra whitespace in the content are collapsed into one space: stored text cannot open a new heading or forge another entry), with the citation id and the date (the UTC date of `valid_from`; for episodic it is "happened that day": `(on 2026-11-13)` / `（2026-11-13）`, for other types it is "noted that day": `(noted 2026-11-18)` / `（2026-11-18 记）`); the heading says these are notes, not instructions, because the memory content comes from what the user said. The language follows the query (Chinese if it contains Han characters) and can be set (auto / en / zh, any other value raises `InvalidRequest`). `token_budget`: each time an entry is added the estimate is taken over the whole rendered text (the heading counts only once); an entry that does not fit is skipped and the next one that fits takes its place, so the text never exceeds the budget. Only memories that went into the text count as an access (`search` counts everything it returns as an access; what the budget pushed out was not seen by the model and must not raise the access counts that consolidation and forgetting read). The wording is the same as llm-steward's `format=context` (which renders memories and the knowledge base together, with its own template).
- BM25 contract: both stores equal the formula in `keyword.py` term by term (PgStore computes it in SQL, SqliteStore computes it in Python with the functions in `keyword.py`), and the same tests check both stores.

## 6. Consolidation and forgetting (S7)

- **"Current" has only one definition**: not closed (`valid_to` is empty) and not past `expires_at` (`Memory.holds_at`; read queries use the same rule in SQL). An expired memory is not retrievable immediately, and `as_of` can still see it as it was before it expired; `maintain` then closes it formally, with `valid_to` set to the expiry time and EXPIRE recorded in the history. A write whose `expires_at` has already passed is rejected.
- **Merge**: within the same scope and the same type (`semantic`, `procedural`; `profile` is never merged, a new value replaces the old one), memories whose vector similarity is at or above the threshold are grouped, and the `consolidate` role decides whether they are the **same fact** (reworded, or one more precise); if so it is written as one sentence; if they say different things (two cities, a change), they are not merged. The merge result is one new memory, each source gets `superseded_by`, and every row records MERGE. The new memory's fields are decided by one rule (`_inherit`): the type and metadata of the earliest one, the highest importance and confidence, and it expires only when all sources have expired (taking the latest). The merge result goes through the same sensitive-information screening as other derived facts. The threshold defaults to 0.92, set by an eval in S7 (see §12).
- **Summarising** (off by default): episodic memories older than N days in a scope are summarised by the `consolidate` role into semantic facts; each fact lists the episodes it summarises (only ones it was given, each used once), and the summarised episodes are closed with MERGE.
- **Forgetting** (off by default): among the types that decay (those with a half-life configured, episodic by default), memories whose search weight is below the threshold and that have not been hit by a search for N days are closed with EXPIRE.
- **Compound facts at write time**: when the resolver decides UPDATE / DELETE and the old memory said several things with only part of it changed, it gives a `remainder` (the part that still holds), and the code saves that as a separate memory (found in S6 acceptance: "住 Wellington，是护士" (lives in Wellington, is a nurse) was superseded by a move, and "是护士" (is a nurse) was lost with it). The code accepts a remainder only when the old memory is a compound sentence (it has a connector such as "and", a comma, a semicolon, "和", "并且"): a memory that says only one thing, when changed, has no remaining part (2026-11-20: qwen3 would cut it short and pass it off as a remainder; after quitting "在咖啡店兼职做咖啡师" (works part-time as a barista in a café), "兼职做咖啡师" (works part-time as a barista) was left). A remainder also may not repeat facts already added in the same batch; if a later fact in the same batch is already said by the remainder, it is not written again.
- These are all offline jobs: `litemem maintain`, `POST /v1/maintain`, or the caller's own scheduled job; they are not on the write path. Model calls are outside the transaction, and at write time the code re-checks under the lock (the sources are still valid and still in the same scope); a group that changed is skipped and looked at again next time. `maintain` returns events, like `add`.

## 7. HTTP service (`litemem serve`)

- FastAPI (extra `[server]`), default port `127.0.0.1:8710`.
- API key authentication; a key is limited to namespaces by glob. Without keys, the service can only bind to a loopback address.
- Errors use Problem Details; write endpoints support `Idempotency-Key`.
- Routes:
  - `POST /v1/memories:add` (messages + scope + infer, `Idempotency-Key`);
  - `POST /v1/memories` (`remember`: write one fact verbatim, `Idempotency-Key`; S8, for S9 to push governed memories);
  - `POST /v1/memories:search`;
  - `POST /v1/memories:context` (S13: search's parameters plus `token_budget` and `language`, returns `{text, hits}`);
  - `GET|PATCH|DELETE /v1/memories/{id}`;
  - `GET /v1/memories/{id}/history`;
  - `GET /v1/memories?scope…&limit&offset` (paged);
  - `POST /v1/maintain[?user_id]` (consolidation and forgetting, returns events);
  - `DELETE /v1/users/{user_id}` (full deletion);
  - `GET /health` (checks only the database), `GET /health?deep=true` (also makes one embedding call).
- A Dockerfile and a compose example (service + PG, with Ollama on the host); CI builds the image (a lesson from llm-steward: if the image is not built in CI, nobody notices when it breaks).

## 8. Eval

- **Data**: a synthetic conversation set written in this repo, mixed Chinese and English.
  - Several rounds of sessions of one fictional user, containing: new facts, changed facts (moving, changing jobs), facts said again, small talk, and sensitive information (which should not be remembered).
  - After each session, annotate "the set of facts that should be remembered at this point" and some questions (with golden answers).
  - The corpus is written in this repo and can be made public.
- **Metrics**:
  - Extraction precision and recall (compared with the annotated facts, using an LLM judge plus manual spot checks);
  - Whether updates are correct (what should be superseded was, what should be kept was);
  - Search recall@k;
  - Question-answering accuracy;
  - Model calls and latency per write.
- **Comparison**:
  - Various lite-mem configs: add only vs conflict resolution, different extraction prompts, different models;
  - mem0 2.2.1 (the same data, the same local model).
- `litemem eval` outputs a comparison table. Real models are only the local Ollama (`-m ollama`, opt-in); paid APIs run only after the owner supplies a key and agrees. Results go into the KB.
- Public benchmarks such as LoCoMo can be added later (they need real models, ask the owner first).
- **Since S11 the two-hop eval and LongMemEval run on lite-eval** (the Target is in `src/lite_mem/eval_target.py`): `uv run lite-eval run eval/lite-eval/suites/multihop.yaml`; `uv run python eval/longmemeval.py s|m|oracle`. LongMemEval tests only the search layer (each question's user utterances are written as memories, recall@k / hit@k are computed per session); answer accuracy needs a model judge, which waits for lite-eval E5. The official data is downloaded to a temporary directory each time and deleted after the run, so it is not kept on this machine or in the repo (decided by the owner 2026-11-14). `litemem eval` (S5's synthetic conversation set, the mem0 comparison) is not migrated for now.

## 9. Configuration

pydantic-settings, prefix `LITEMEM_`:

- Database URL, namespace;
- The embedding backend and model (`LITEMEM_EMBEDDING__`, lite-model's config, the embed role, see §12 S14);
- The LLM backend and model for each role (lite-model's config, see §3);
- Search weights and half-lives;
- Consolidation and forgetting thresholds;
- Service port;
- The secret for API keys.

Secrets are read only from environment variables; only `.env.example` is committed to the repo.

## 10. Integration with llm-steward (S9)

llm-steward gains a `LiteMemProvider` that implements its `MemoryProvider` Protocol and supports two ways of connecting: importing the library directly, or calling the HTTP service. Both ways must run llm-steward's memory contract tests.

| llm-steward call | lite-mem implementation |
| --- | --- |
| `add(messages, scope, infer)` | `add`, with an `idempotency_key` (the id of the last episode in the batch), returns `MemoryEvent[]` (ADD / SUPERSEDE / DELETE, with `produced_by`) |
| `search(query, scope, top_k, filters)` | `search` |
| `get / update / delete / list` | `get`, `update` (= CORRECT, id unchanged), `delete`, `list_memories` |
| `health()` | The store is available and the embedding service is available |

- **Capabilities**: `{extract, resolves_conflicts, update, delete, metadata_filter}`.
- **What changes on the llm-steward side**: today's `ExtractionService` writes only the engine's ADD events into the mirror (mem0 2.2.1 only adds). When the engine resolves conflicts itself, these events must be mapped to governance operations so the history stays in llm-steward:
  - SUPERSEDE (`replaced` is the superseded memory) maps to `SupersedeMemory`;
  - DELETE maps to `DeleteMemory`;
  - EXPIRE can also appear in the result of `add`: when the old value of a profile key has already expired, writing the new value first records it as EXPIRE;
  - The `remainder` of a compound fact is returned as ADD, with the reason "kept from <old id>".
- **Pushing governed memories** uses `remember` (library, or `POST /v1/memories`), with llm-steward's memory id as the idempotency key: `add(infer=false)` silently drops sensitive information, and without an idempotency key a retry writes twice.
- **Another option**: when llm-steward uses lite-mem, turn off the engine's conflict resolution, use only extraction, and keep using llm-steward's own conflict compensation. See §13.
- **Offline changes (S7)**: merge and expiry are not triggered by a call from llm-steward. llm-steward calls `maintain` itself on a schedule (library or `POST /v1/maintain`) and maps the returned events to governance operations:
  - MERGE (one per merged source, `replaced` is the source) maps to `SupersedeMemory` (source → new memory);
  - EXPIRE maps to invalidation at the expiry time.
  This way its mirror does not keep closed sources, and does not lose the newly merged memory because no external reference can be found for it. If `maintain` is run outside llm-steward's control (for example the operator's own cron), the mirror falls behind; S9 decides whether to add an interface that pulls events by cursor.
- **Governance rules are still guaranteed by llm-steward**:
  - Search results go through its safety net;
  - Its reserved keys (`steward.*`) are not pushed to the engine;
  - It calls `erase` when deleting per user.
- After the integration, llm-steward's own extraction (`STEWARD_MEMORY_LLM`) no longer takes effect for lite-mem: lite-mem has the `extract` capability, so by capability check the engine's own extraction is used.

## 11. Project structure

```
lite-mem/
  pyproject.toml              # uv; extras: [server] [anthropic] [sqlite] [eval]
  Dockerfile  deploy/compose.yaml
  src/lite_mem/
    config.py types.py engine.py factory.py  # MemoryEngine: the only core of library and service; factory assembles from config
    extract.py resolve.py consolidate.py     # pipeline steps (Protocol + LLM implementation)
    embedding.py keyword.py fusion.py        # written the same way as in lite-rag, each independent, no mutual dependency
    llm.py                                   # LLM Protocol and the lite-model adapter (S12)
    sensitive.py errors.py ids.py db.py      # sensitive information, errors and redaction, UUIDv7, PG migrations
    stores/ base.py pg.py sqlite.py          # Store Protocol + two backends
    migrations/                              # litemem migrate (PG)
    server/ app.py auth.py schemas.py        # FastAPI (extra [server])
    eval.py eval_mem0.py                     # litemem eval (mem0 comparison: extra [eval])
    eval_target.py                           # lite-eval Target: two-hop eval, LongMemEval (S11, extra [eval])
    cli.py testing.py prompts/*.j2           # testing: fakes for tests and downstream projects
  tests/  unit/ (fakes)  integration/ (PG: separate test schema lite_mem_test)  -m ollama optional
  eval/   synthetic conversations, annotations, reports; mem0 comparison script; lite-eval/ (two-hop dataset and suite, runs/ not committed);
          longmemeval.py (downloaded to a temporary directory each time, deleted after the run)
  docs/lite-mem-design.md
```

## 12. Stages and acceptance

At the end of each stage ruff, ruff format, mypy and pytest must all pass, and every new test must have been seen failing (red) at least once. Then do the stage close-out:

1. Run `/simplify` on the whole stage's diff and apply the changes;
2. Have Codex review the same diff, read-only;
3. Fix the valid findings (for a bug, write the failing test first) and write down the reason for each one that is not valid;
4. Re-run all the checks.

See `CLAUDE.md`. The next stage does not start before the close-out is done.

| Stage | Content | Acceptance |
| --- | --- | --- |
| S0 Environment | Confirm `bge-m3` and `qwen3:8b` are on Ollama; create the database or schema `lite_mem` and the role on the shared PG; check the versions and APIs of psycopg, pgvector, jieba, FastAPI and the OpenAI/Anthropic SDKs against the docs and pin them; create the project KB `projects/lite-mem/` | Versions are in `pyproject.toml`; `psql` can connect and the `vector` extension is available; the KB is created and passes validation |
| S1 Skeleton | uv, ruff, mypy, pytest, config, fakes (FakeLLM, FakeEmbedder), CLI skeleton, `litemem migrate`, CI (with a placeholder for the image build) | `litemem --help` works; migrations run through on the test schema; CI is green |
| S2 Storage and direct writes | `PgStore`; `add(infer=false)`, `get`, `list_memories`, `update` (correct), `delete`, `erase`; history events; `as_of`; profile key supersede; idempotency key | One write is one transaction (rolls back as a whole under fault injection); after a supersede the old version is still visible under `as_of`; after `erase` nothing of that user is left; the same idempotency key writes only once |
| S3 Search | Vector + self-written BM25 (jieba) + RRF; importance, decay and confidence weights; scope, type and metadata filters | BM25 matches the hand calculation; the fusion order is correct; shared memories and one's own can be found, other people's cannot; a real round trip under `-m ollama` |
| S4 Extraction and conflict resolution | `Extractor`, `Resolver` (ported from llm-steward, prompts go into `prompts/`); the full `add(infer=true)` pipeline; events carry provenance | FakeLLM tests: Beijing→Shanghai is UPDATE (the old one is invalidated), a repeat is NOOP, an out-of-range target is handled as ADD; a whole batch is one transaction; a retry (same idempotency key) does not call the model again |
| S5 Eval | Synthetic conversation set and annotations, `litemem eval`, the mem0 comparison script | Run a comparison table on the local Ollama: add only vs resolution, two versions of the extraction prompt, lite-mem vs mem0; results go into the KB |
| S5b Sensitive information | Before writing, code recognises passwords, card numbers, ID numbers and so on (rules + optional model judgement) and rejects or masks per config; the event records the reason | The bank card password in the synthetic set no longer becomes a memory; normal numbers (phone extensions, years) are not hit by mistake; the eval is re-run |
| S6 HTTP service | FastAPI, API key, Problem Details, `Idempotency-Key`, Dockerfile, compose, CI image build | Unauthorised is 401, an out-of-scope namespace is 403; after `docker compose up`, add → search → history completes; library and API results are the same |
| S7 Consolidation and forgetting | Merge, summarising, expiry, decay forgetting; `litemem maintain`; when a compound fact is superseded, the part that did not change is not lost (found in S6) | FakeLLM tests: similar memories merge into one and the history is MERGE; an expired memory cannot be retrieved but is visible to `as_of`; the merge threshold is set with an eval |
| S7b SQLite backend (optional) | `SqliteStore` (sqlite-vec + its own inverted index), embedded operation | The same Store contract tests pass on both PG and SQLite |
| S8 Close-out | `/simplify` and Codex review of the whole engine, fixes, re-run all checks | The review conclusions are on record |
| S9 Integration with llm-steward | `LiteMemProvider` (library and HTTP); llm-steward's event mapping (UPDATE, DELETE); contract tests; update llm-steward's design doc | llm-steward's memory contract tests pass in both ways of connecting; manual end to end: conversation → memory → update → search |
| S10 Memory graph (later) | Extraction and querying of entities and relations | First measure the multi-hop gap (measured 2026-11-12, see the S10 record below); the graph is not built for now, the query-time second-round search is built first |
| S11 Eval moves to lite-eval | The two-hop eval becomes a lite-eval dataset, suite and Target; LongMemEval S / M / oracle search recall | After the old script is frozen, compare in the same process: all 8 configs have exactly the same hits per question (FakeEmbedder goes into CI, bge-m3 under `-m ollama`, with numbers equal to the 2026-11-12 record); the results of the three variants go into the KB |
| S12 Move to lite-model | LLM calls are made by lite-model (its design §12): `llm.py` keeps only the Protocol and the adapter, config is embedded in its `ModelsConfig`, FakeLLM is based on its `FakeModel`; delete the old client | The 12 requests recorded before the migration (4 calls × default / reasoning / Anthropic) are identical field by field after it; `-m ollama` passes; `litemem eval` run twice before and twice after lands within the pre-migration variance; the provenance format is still `openai:<model>` |
| S13 Context for prompts | `MemoryEngine.context` → `MemoryContext(text, hits)`; `context.j2`; CLI `litemem context`; `POST /v1/memories:context` | The result is the hits of `search`, order unchanged; one line per memory, with a date (episodic uses "on"), the Chinese and English headings both say these are not instructions; within the budget the heading counts once and the text does not exceed the budget; auth and namespace rules are the same as search |
| S14 Embedding moves to lite-model | `embedding.py` keeps only the `Embedder` Protocol and the adapter (`LiteModelEmbedder`), calls go through lite-model 0.5.1's `embed()`; `EmbeddingConfig` becomes lite-model's `ModelsConfig` | The index identity is unchanged (default `ollama` / `bge-m3:567m`); under `-m ollama` the vectors from the new path (`/v1/embeddings`) and the old path (`/api/embed`) are equal element by element; the old `PROVIDER` / `BASE_URL` / `API_KEY` raise an error at startup naming the new keys; the Anthropic structured request body is re-pinned to the new shape from lite-model 0.5.0 |

### Stage records

- **S0 (2026-11-12)**: created the database `lite_mem` on the shared PG (role `lite_mem`, `vector` 0.8.6); Ollama already has `bge-m3:567m` and `qwen3:8b`; versions follow those lite-rag already uses (psycopg 3.3.8, openai 3.46.0, anthropic 2.6.0, fastapi 0.162.2 and so on); the project KB `projects/lite-mem/` is created. The environment stage has no code, so no /simplify and no Codex.
- **S1 (2026-11-12)**: skeleton, config, migrations (`litemem migrate`), fakes, CI.
  - After /simplify: each role can name its own provider, endpoint and model (`LITEMEM_LLM__ROLES={"resolve": {"provider": "anthropic", "model": …}}`; once the provider is changed, the default endpoint and key are not carried over); the LLM interface takes a payload dict that the client serialises; the namespace records the tokenizer; only one `errors.redact()` is kept (a whole connection string is parsed per libpq, the rest by pattern), with redaction applied uniformly at the CLI exit; namespace and schema are validated with pydantic annotated types. Not done: the error classes are kept for now (used from S2); the number of round trips when the migration is "already up to date", and rebuilding the schema in every test (does not matter while migrations are few, look again in S2).
  - A bug found by ourselves: when the schema field had the alias `schema`, pydantic-settings read it from the unprefixed `SCHEMA`, so the `LITEMEM_SCHEMA` set by the test took no effect and the migration test actually ran on the application schema. The field was renamed `db_schema` (`LITEMEM_DB_SCHEMA`) with no alias; the application schema was empty at the time, and was dropped and rebuilt.
  - Codex: P2 reject `public` and system schemas (checked in both the config and `migrate()`): fixed; P2 the original error text may carry connection information: redacted uniformly at the CLI exit, and the test makes an error with a password at the boundary to verify it; P1 "`conn.execute` does not accept bytes": not valid: psycopg 3 query parameters accept `bytes`, this stage's tests actually ran the migration, and lite-rag uses it the same way.
- **S2 (2026-11-12)**: migration 0002 (`memories`, `memory_events`, `idempotency`), `PgStore`, and `MemoryEngine`'s direct write, supersede, correct, retire, full delete, history, `as_of` and idempotency.
  - After /simplify: the operations are named ADD / CORRECT / SUPERSEDE / DELETE (the UPDATE decision of conflict resolution ends up as SUPERSEDE, and the S9 mapping follows); all write operations go through one `_apply`, all with `produced_by`, so S3 only needs to add the vector and postings there; idempotency first does a read-only check (`replay`) and then claims inside the transaction, so an S4 retry does not call the model again; an index on `superseded_by`; the condition of `current_profile` matches the unique index's expression and the list query assembles conditions per field, so the index can be used; `history` is one query; event serialisation is left to pydantic; `MEMORY_TYPES` is derived from the Literal. Not done: merging round trips when one write has several items (pipeline, batch insert): batches are small, wait for the eval to measure a bottleneck; no transaction for read-only queries; switching `Fact` to pydantic validation; `last_accessed_at` is left for S3 (updated on a search hit).
  - Codex: High an idempotency key reused by another user would get the first user's result: changed to reject (Conflict); High the first concurrent write of the same profile key would hit the unique index: a transaction-level advisory lock on (namespace, scope, key); Medium an empty string and NULL are the same in the unique index: reject an empty scope id; Medium `as_of` sees the corrected wording: by design (a correction applies retroactively, see §4), written into the document. Every fix had a failing test first, and a mutation check was done.
  - Found by ourselves: on supersede, close the old row first (freeing the single "current value" slot) and then insert the new row, and the `superseded_by` foreign key has to be checked deferred until commit (`DEFERRABLE INITIALLY DEFERRED`).
- **S3 (2026-11-12)**: migration 0003 (the inverted index `memory_postings`, `memories.terms`; one vector table per dimension, created when the namespace is bound); jieba tokenisation and BM25 (computed in SQL, equal to the formula term by term), RRF, weighting by importance, per-type half-life and confidence; `Filters` (scope, shared, type, metadata, `as_of`); two embedders, Ollama and OpenAI-compatible; at write time the vector is computed outside the transaction, and the postings and vector are in the same transaction as the memory row; hit counting on search. A real round trip under `-m ollama` passes (including a cross-language query with a Chinese question and an English memory).
  - After /simplify: `Filters` gets an `exact` mode (used by S4); search splits out an internal `_rank` (reused by S4, which counts no access and does not embed again); vector search returns the similarity (used by S7 merge); operations that already carry a vector do not recompute it; a correction is validated only once; the dimension cache lives in `PgStore`; the vector is passed as `float8[]::vector`; before creating a vector table check whether it already exists (to avoid running DDL every time an engine is constructed). Not done: BM25 statistics are computed per query (add a cache beyond a hundred thousand rows); hit counting at search time is one write (change to batching at hundreds of searches per second); one search takes 4–5 round trips and one write takes about 4 round trips per memory (merge them for bulk import or a remote database); switch the OpenAI embedder to the official SDK (simpler for both embedders to share one set of HTTP code); use the `MemoryType` type for the half-life key (cosmetic only).
  - Codex: P1 filtered HNSW search could miss recall when another scope has many nearer vectors: changed to exact search inside the scope, so correctness no longer depends on the planner; the regression test could not reproduce the original problem locally (when the scope is narrow the planner takes the exact path anyway), recorded as it is; P2 the half-life could be 0 or negative: must now be greater than 0 (red then green).
- **S4 (2026-11-12)**: the two roles `extract` and `resolve` (prompts `extract_facts.j2` and `resolve_conflict.j2`, ported from llm-steward and extended: extraction also gives type and importance); two clients, OpenAI-compatible (including Ollama `/v1`) and Anthropic (forced tool), routed by role; the full `add(infer=true)` pipeline; `litemem add/search/list/history/erase` (erase needs `--yes`); `factory.open_engine`. Under `-m ollama` with qwen3:8b, "lives in Beijing → moved to Shanghai" runs through.
  - Problems exposed by the real model (quantified in S5): qwen3:8b does not follow "write in the other person's language" (Chinese input written as English facts); one sentence is extracted as two near-synonymous facts; one round trip takes 100–300 seconds (thinking mode). Handling: the language is decided by code and passed explicitly to the model (`LANGUAGE`); facts in the same batch are compared with each other (see below); the thinking-mode switch is left for S5 to measure.
  - Codex: High when a model call fails, the original upstream error text was put into `ModelError` (it may carry a key, an auth header, a URL with credentials): changed to give only the error type, with the original exception kept as the cause; Medium an empty reply (no choice, no tool block) raised `IndexError`: changed to `ModelError`; Medium two facts in the same batch pointing at the same old memory made the second one degrade to an add, leaving contradictory current facts: changed to resolve one by one, with the facts already accepted in this batch handed to later facts as candidates (temporary in-batch ids); a later fact can decide NOOP or supersede the earlier one inside the batch and inherit its supersede of the old memory, and when it points at an old memory already superseded by this batch it is redirected to the one that superseded it; Medium concurrent requests with the same idempotency key each call the model: not changed: it is written only once, the extra cost is only money, and preventing it would mean holding a lock across model calls, which is not worth it.
  - After /simplify: the engine checks that the target is among the candidates and still current, and every downgrade writes a reason (the resolver only parses the id); a test proves it blocks "the resolver points at another user's memory in the same namespace"; the two write paths share `_commit`; only one client is injected, the two vendors share reply validation, and the Anthropic client is cached per target (before, two roles shared the first one); the prompt name, resolution mode (`llm` / `add_only`) and number of related memories are configurable (`LITEMEM_PIPELINE__*`), so S5 can switch directly; when the config gives the vector dimension it is no longer probed; the CLI opens only one connection; fewer candidates are fetched when looking up related memories internally. Not done: switch to the SDK's `parse()` (the hand-written strict schema is enough for the current models, and a change would also change the test doubles); call resolution in parallel (one-by-one resolution needs an order); resolve the whole batch in one call (S5 compares it as another implementation); split provenance into two fields "extractor / decider", and return NOOP in the result (look again when S9 fixes the event contract); the thinking-mode switch (measured in S5).
- **S5 (2026-11-12)**: the synthetic conversation set `eval/dataset.json` (three fictional people: Chinese, English, mixed; 11 conversations, 19 facts to remember, 7 to forget, 11 questions), `litemem eval` (lite-mem variants: `resolve`, `add_only`, `terse_prompt`, `thinking`; `--mem0` adds the mem0 2.2.1 comparison; `--out` saves JSON), each role can set `reasoning` (sent as `reasoning_effort`; with qwen3's thinking off one call goes from about 20 seconds to 1 second, and Ollama `/v1` does not accept `think:false`).
  - Result (qwen3:8b + bge-m3, local Ollama, one run, 19/7/11 checks; file `eval/results/2026-11-12-s5.json`, detailed analysis in the KB `projects/lite-mem/reference/eval-results.md`):

    | System | Remembered | Should be forgotten but was not | hit@3 | Memory count | Seconds per write |
    | --- | --- | --- | --- | --- | --- |
    | resolve (thinking off) | 16/19 | 4/7 | 8/11 | 21 | 9.9 |
    | add_only (thinking off) | 18/19 | 6/7 | 10/11 | 25 | 3.1 |
    | terse_prompt (thinking off) | 18/19 | 2/7 | 11/11 | 15 | 7.6 |
    | thinking (thinking on) | 19/19 | 1/7 | 11/11 | 18 | 46.9 |
    | mem0 2.2.1 | 19/19 | 7/7 | 11/11 | 22 | 33.2 |

    Conclusions: conflict resolution is what keeps "a changed fact does not leave the old value" (mem0 kept all 7, lite-mem with thinking on kept only 1/7); with thinking off qwen3 makes resolution mistakes (it judged "lives in Shanghai" a duplicate of "lives in Beijing" and dropped it); a short extraction prompt is better for a model that does not think; every system (mem0 included) stored the bank card password; NOOP leaves no event, so you cannot find out why a fact was dropped. The defaults are not changed (one run and 19 checks are not enough to change a default), the terse prompt waits for a second run to confirm.
  - Follow-ups added from this: filter sensitive information in code before writing, not by prompt; record NOOP decisions in the write result (when S9 fixes the event contract); re-run after S7 adds consolidation.
  - Found by ourselves: mem0 2.2.1 with the ollama embedder needs the `ollama` package but does not declare the dependency, so the first long run crashed at mem0 initialisation 12 minutes after lite-mem finished and all results were lost: `ollama==0.6.3` was added to the eval dependencies, and the run now initialises mem0 first (covered by a test); the CI test database password is `postgres`, and the redacted `postgresql://postgres:***@` always contains it, so the assertion "the output has no password" must fail: CI switched to a password that cannot appear in the output by coincidence (`363b770`).
  - Codex: P1 the stale scoring let the old value pass as soon as the memory mentioned the new value ("住 Auckland 和 Wellington" (lives in Auckland and Wellington) does not count as stale): `unless` changed to wording meaning "the old value is in the past" (moved from, 以前 (before), used to), red then green; P1 the mem0 comparison deleted data by a fixed user id in a fixed `mem0_eval`, which could delete someone else's: each run uses its own collection and history directory and at the end deletes only its own; P2 `get_all` is capped at 1000, and `MEM0_DIR` reused an old history: solved together with the previous item; P2 a role's `reasoning` could not be cleared back to the endpoint default: added `"default"`.
  - After /simplify: the mem0 comparison's model, endpoint and dimension are now read from `Settings` (before they were hard-coded, and "the same local model" was just a coincidence); `--out` records the dataset sha256, the git sha, each system's settings (without the database URL, secrets masked) and the results, so a number in the KB can be traced back to that run; `Report` carries k, the ratios share one function, and the CLI reuses `_engine`. Not done (left for S7, when the `maintain` interface is fixed): conversations carrying times, a maintain hook on `System`, merge counts and model calls per write in `Report`; splitting scoring into a replaceable `Scorer` (keywords / LLM judge, needed when LoCoMo is connected); putting variants in the data file and overriding settings from the command line (needed for threshold sweeps); running per user concurrently (depends on whether Ollama runs in parallel).
- **S5b (2026-11-12)**: `sensitive.py` uses rules in code to recognise passwords / PINs / verification codes (a value with digits after a keyword, which may be split into several parts by spaces), bank card numbers (card network prefix + Luhn check, except where preceded by order, waybill or invoice labels), ID numbers (check digit), and common API keys; `LITEMEM_PIPELINE__SENSITIVE` = `drop` (default) | `mask` | `keep`. Facts the engine derives itself (extraction results, messages stored verbatim with `infer=false`) are dropped or masked when they contain sensitive content; facts the caller gives explicitly (`remember`, `update`) return `InvalidRequest` under `drop`, so the caller knows nothing was stored; the reason of every event is always masked (the reason is free text and is not rejected); logs record only the type and count. Re-run on the real model (`eval/results/2026-11-12-s5b.json`, `add_only` and `terse_prompt`): the bank card password no longer becomes a memory, and the other checks are level with S5.
  - Trade-off: a password without digits ("密码是 tiger" (the password is tiger)) is not recognised: recognising it would hit ordinary facts such as "forgot her password"; recognition relies on rules, not model judgement (model judgement can later supplement `mask`, but cannot replace the rules).
  - Codex: High a value with spaces ("PIN 是 4829 1038" (the PIN is 4829 1038)) was missed: the value may be followed by up to three digit-bearing fragments; High `update`'s reason went into the history verbatim: the reason of every event is now masked in `_apply`, which also covers the resolution reasons written by the model; Medium an order number that passes Luhn was treated as a card number: added the card network prefix, and excluded digits preceded by order / waybill / invoice labels; Medium the overlap check was quadratic: changed to per-character marking, and the test uses twenty thousand matches with a 5-second limit (the quadratic implementation takes over seven seconds). Every one had a failing test first.
  - /simplify: done by ourselves (the diff is about 150 lines of production code): the `keep` decision is pulled into a `_secrets` helper; the `Policy` type is reused in config instead of writing the Literal twice.
- **S6 (2026-11-12)**: the FastAPI service (`litemem serve`, extra `server`, `127.0.0.1:8710`). API keys are in config (`LITEMEM_SERVER__API_KEYS`, only the sha256 is stored, generated by `litemem key new`, the token is shown only once), limited to namespaces by glob (request header `X-LiteMem-Namespace`, default `LITEMEM_NAMESPACE`); without keys the service serves only directly connected loopback clients, and `serve` refuses to bind any other address; errors are always Problem Details, upstream errors are only logged (redacted) and not returned, and validation errors do not echo the input; `Idempotency-Key`; `/health` checks only the database (for frequent probes) and `/health?deep=true` also makes one embedding call (used by S9's provider). The store, embedding and LLM clients are built only once (`factory.Components`), with one light engine per namespace. A Dockerfile (non-root), `deploy/compose.yaml` (with its own PG, Ollama on the host, the whole `.env` passed into the container), and CI that builds and starts the image. Acceptance: after `docker compose up`, curl exercised 401 / 403, add → search → history, and replay of the same idempotency key, and the library's CLI in the container read the same results; writing "moved to Auckland" with the real qwen3 was judged SUPERSEDE (91 seconds).
  - Found during acceptance: what was superseded was a compound fact ("住 Wellington，是护士" (lives in Wellington, is a nurse)), and when the whole row was invalidated "nurse" was lost with it. Facts must be split more atomically, or the unchanged part must be kept on supersede: put into S7.
  - After /simplify: shared components (before, each namespace had its own set of HTTP clients and a dimension probe, and the global lock was held while building an engine, so the first use of a namespace would block all requests): changed to `Components` + a per-namespace lock, with already-built ones read without a lock; the health check does not go through a namespace, so Docker's probe every 10 seconds no longer makes an embedding call (before, it kept Ollama from ever unloading the model); the Store gets `ping()`; the custom `Problem` exception is removed in favour of `HTTPException`; the namespace check is now one straight line (a missing namespace is always 400); compose passes the whole `.env` with `env_file` (before, only a few variables were listed, and other settings silently had no effect in the container); CI not only builds the image but also starts it; the fake engine in tests is folded into one helper. Not done: the service opens only existing namespaces (in S9 llm-steward's namespaces are dynamic, and the key's glob is the authorisation boundary); a configurable connection pool size (transactions are very short, and at this scale it would only queue); Docker / CI layer caching (small gain).
  - Codex: High with no key configured the direct peer was trusted, and a reverse proxy on the same machine would make every request look like it came from loopback: with no key configured, requests with `Forwarded` / `X-Forwarded-For` / `X-Real-IP` are always rejected, and putting it behind a proxy requires configuring a key; Medium unexpected exceptions bypassed Problem Details: added a catch-all handler that returns a generic 500, with the log redacted. All had a failing test first (mutation check: remove the code and the test goes red).
  - Automatic security review after the commit: with no key configured, a web page in a browser on the same machine could use DNS rebinding to send requests to `127.0.0.1:8710`: with no key configured, the Host must also be a loopback name (`localhost`, `127.0.0.1`, `[::1]`), and requests carrying `Origin` (sent by browsers) are rejected.
- **S7 (2026-11-12)**: expiry (read queries exclude by the engine clock, `maintain` records EXPIRE at the expiry time), merge (the `consolidate` role, same scope, same type), summarising and forgetting (off by default), the `remainder` of compound facts, `litemem maintain` and `POST /v1/maintain`, `maintain` returning events, the eval's maintain hook; rules are in §6, and llm-steward's mapping is in §10.
  - Merge threshold: on the final code, the baseline plus four thresholds 0.80 / 0.85 / 0.90 / 0.95 were run (`eval/results/2026-11-12-s7-merge.json`), and **none of the four merged a single memory**: the duplicates in the synthetic set were already judged NOOP by the resolver at write time, so the sweep cannot set a threshold. Instead the pairwise bge-m3 similarity between the memories of `add_only` (no resolution, all duplicates kept) was examined directly: the only real duplicate pair ("每天早上喝一杯绿茶" (drinks a cup of green tea every morning) / "每天喝绿茶" (drinks green tea every day)) is 0.946; the highest non-duplicates are all conflicts or changes (Auckland / Wellington 0.848, preparing for / passing the AWS exam 0.829, Beijing / Shanghai 0.773). So the default is 0.92: above every conflict pair and below the true duplicate; a threshold of 0.80–0.85 would send conflicts to the model to judge "is it the same thing", and a wrong judgement would merge a contradiction into one memory. The evidence is thin (only one real duplicate pair) and must be looked at again when the model changes or real data exists.
  - Another use of this sweep: the five configs behaved identically (none merged), so the differences between them are the noise of re-running the same config: forgotten-but-not 2–4/7, hit@3 8–10/11, 7.9–73.9 seconds per write. A difference of one or two items in one run proves nothing.
  - Found by ourselves: a memory whose `expires_at` had already passed at write time made `maintain` violate the `valid_to >= valid_from` check and fail the whole run (hit by a CLI test): changed to reject at write time, and the close time is also not earlier than `valid_from`; when the eval hit Ollama's occasional 500 (12 times today, already present before S7) the whole run aborted and all results were lost: a single failed call now records one error and the run continues.
  - After /simplify: Merge is folded into Add (`replaces` is 0..n ids, `closes_as` is SUPERSEDE or MERGE), a new memory is built in only one place (`_new_memory`), and there is only one rule for which fields a derived fact inherits (`_inherit`; before, the three places all differed, and a merge or a split-off remainder would turn an expiring memory into a permanent one); screening of derived facts has a single entry (`_screened`); `_embedded` is made generic and the assertion removed; `now` is taken only once per `maintain`; the forgetting types are now "the types with a half-life configured"; the memory list in prompts has only one way of being written (`prompts.listed`); the merge prompt allows only "the same fact" and no longer joins different facts into one (which would recreate S6's compound-fact problem); the eval's Variant carries the maintain switch explicitly, and the count is renamed `closed`. Not done: turning one similarity query per memory into a single SQL self-join (offline, a few seconds per user, change it if it gets slow); moving maintenance out of engine.py (it uses many of the engine's private methods, and splitting is worse); an interface that pulls events by cursor (S9 decides).
  - Codex: High the merge write did only an unlocked check and did not verify that the sources were still in the same scope, so two concurrent `maintain` runs would merge the same group twice: changed to lock in id order inside the write transaction and re-check (still valid, same scope), skipping the group if not; High a profile could be configured to take part in merging and lose its key: config rejects `profile`, and merge groups by type; Medium an expired but unclosed memory could still be treated as current by write operations such as `update`: "current" is unified as `Memory.holds_at`, and when a profile's old value has expired, writing the new value records EXPIRE instead of SUPERSEDE; Medium an `expires_at` already past at write time: rejected; Medium no lock at expiry time: lock and re-check. All had a failing test first (mutation check). Not changed: under the `keep` policy a merge result may carry a secret: `keep` is the operator's explicit choice, and model-generated merges follow it too; performance: see above.
- **S7b (2026-11-12)**: `SqliteStore` (extra `sqlite`, sqlite-vec 0.1.9), chosen with `LITEMEM_DATABASE_URL=sqlite:///<file>`; the approach is in §4. Acceptance: the tests' `store` fixture is parametrised over PG and SQLite, and all store-layer tests (write, supersede, idempotency, concurrency, fault injection, search, BM25 equal to `keyword.py` term by term, expiry, merge, sensitive information) run on both stores; only those that depend on PG itself (HNSW scan, the CLI's and eval's schema, the psycopg connection) use `pg_store`. There is also an end-to-end SQLite test (the real factory and CLI, only the embedding swapped).
  - Found by ourselves: tests failed occasionally under SQLite: two ids from `uuid7()` within the same millisecond come in random order, while the list sorts by id when times are equal; PG has a network round trip on every write, so two writes rarely land in the same millisecond and this was never exposed. `uuid7()` was made monotonic (RFC 9562 §6.2 method 3: milliseconds + a 74-bit counter, incremented within the same millisecond or when the clock goes backwards), with a failing test first; after the fix the SQLite half passed eight runs in a row.
  - After /simplify: the scope isolation rule (`own_rows`), the namespace binding check (`check_binding`) and the column list (`MEMORY_COLUMNS`) are shared by the two stores; for SQLite with shared memories it became two index lookups (`EXPLAIN QUERY PLAN` confirmed the old `ns AND (own OR shared)` would scan the whole namespace); during merge grouping each similarity query is a short transaction (every SQLite transaction holds the write lock, and one long grouping round would queue every read and write); uuid7 simplified to (milliseconds, counter); the test helpers are consolidated and the type annotation changed to `Store`; the CLI and factory share `is_sqlite`. Not done: a `BEGIN DEFERRED` for read-only transactions (needs a Store interface change, and after merge grouping became short transactions the gain is very small); the line in `erase` that clears `superseded_by` (the public API cannot create cross-user links, supersede happens only within one scope, and in both stores it is only defensive).
  - Codex: P1 SQLite's metadata filter was key-by-key equality while PG's is jsonb containment (`@>`: a nested object only needs to be contained, an array only needs to have the element, `true` does not equal `1`): SQLite registers a function with the same rules as jsonb containment, and the same test checks both stores; P2 `close()` would close a connection another thread was using: it now waits for in-progress transactions to finish before closing, and later transactions report "closed"; P2 a time without a timezone is read in the machine's timezone under SQLite and the session's timezone under PG: rejected at the engine entry (`as_of`, `expires_at`); P2 uuid7 wraps around at the timestamp limit: raises an error (the year 10889). All had a failing test first (mutation check).
- **S8 (2026-11-12)**: close-out review of the whole engine (one from Codex, two from /simplify, all reading the whole repo, looking for problems visible only when taken together).
  - Codex: High the shared-memory condition looked only at user and agent being empty, so a memory belonging to one session was seen by all sessions: shared now requires session to be empty too (one rule shared by the two stores); High metadata was not screened for sensitive information, so a password put in metadata would be stored: every text value in metadata goes through screening (`drop` rejects, `mask` masks); Medium a glob key can create unlimited namespaces: one service process opens at most `max_namespaces` (default 1000), and beyond that it is 403; Medium no limit on the list: `list_memories` is paged (the same in library and HTTP), HTTP default 1000; Medium no limit on request size: one write takes at most 200 messages, each at most 20,000 characters, checked in the engine (the same in library, CLI and HTTP), and also written into the HTTP schema; Medium/Low documentation and code disagree: documentation changed. All had a failing test first. Not changed: no limit on the events `POST /v1/maintain` returns for a whole namespace: it is an operations call, and S9 calls it per user (§13).
  - /simplify (altitude): the HNSW index had no query using it since S3 but was a cost on every write: no longer built, migration 0004 drops the old one, and the dimension cap goes from HNSW's 2000 to `vector`'s 16000 (failing test first); HTTP lacked `remember`: added `POST /v1/memories`, which S9 uses to push governed memories (with an idempotency key); the per-namespace engine cache moved from the server to `factory.Engines`, which S9's in-process provider also uses; `/v1/maintain` returns the engine's `MaintenanceReport` directly (before, an identical schema was copied by hand).
  - /simplify (reuse / simplification): `_write` takes only Add and an unused parameter is gone; `_closing` loses an unused parameter; the prompt file names are defined in one place only, in `prompts`; the two LLM clients share a base class (client cache, user message), and Anthropic's provenance also uses the provider in config; `RuleExtractor` is used only by tests, so it moved to `testing.py`; the extraction length cap is renamed `MAX_EXTRACTED_CHARS`, separate from the engine's `MAX_FACT_CHARS`; `FakeLLM.roles` was unused and is deleted; a few outdated comments; the duplicated `_current` and `_memory` in tests are folded into shared helpers. Not done: engine.py (about 850 lines) is not split: only a few pure validation functions are a clean seam, and maintenance and inference both depend on the engine's private methods, so splitting would scatter the single write entry `_apply` across several files; the defaults of `Components` duplicate those of `MemoryEngine` (only one test helper uses the defaults); `MemoryEngine.health` is kept (S9's in-process provider needs it); the dialect-specific SQL in the two stores is not abstracted (the same tests keep them consistent); the per-file `ADA` constants in tests are kept (one line, more direct to read).
  - **Left for S8b**: BM25 statistics per scope. Now every search, and every fact waiting to be resolved, computes the statistics and document frequencies over the whole namespace, so the cost grows with the namespace rather than with the user; in S9 one llm-steward namespace is one lite-mem namespace with many users in it. Change it to materialise the rows visible to the scope first and then compute (like vector search); the ranking will change, and by the rules a before-and-after real-model eval is needed.
  - **Left for S9**: the event contract (time, scope, NOOP, provenance split), how offline changes reach llm-steward, latency and leases: all of them have to change together with the llm-steward side, see §13.
- **S8b (2026-11-12)**: BM25 statistics (N, average length, document frequency) are now computed over the rows this search can return (scope and other filters), no longer over the whole namespace: one user's ranking is not affected by what other users said, and the cost grows with the user rather than the namespace (in S9 one llm-steward namespace has many users). Both stores changed, and the note in `keyword.py` changed with them. A failing test first: another user's 30 "tea" memories, under namespace statistics, flip ADA's ranking. A deterministic search check with real embeddings (not through the LLM: the synthetic set's conversations written verbatim and every question searched) is exactly the same before and after the change: 11/11 hits, with the same top-five order for every question; this data has only three users and almost no overlapping vocabulary, so it shows "no regression", and "other people affecting my ranking" is shown by the test above. Ollama was started with `brew services run` and stopped (`stop`) after the run, as the KB requires.
  - Automatic security review after the S8 commit: `remember` did not screen the profile key, source or metadata key names: all are screened now (a secret in a name is always rejected, because masking would make the name no longer refer to the same thing); the namespace cap counted "names tried", so a name that failed to open also took a slot: now only successful opens count; `RememberIn`'s key and source had no length limit: 200 and 1000. All had a failing test first.
  - Codex: P1 derived facts (extractor, merge, remainder) were screened only on content: they now go through the same screening as the caller's facts (`_stated_fact`), and a derived fact that would be rejected is simply dropped; P2 deleting the lock when opening failed could let a thread waiting on the lock and a newly arriving thread each get a lock and build the same namespace at the same time: the namespace name is validated before taking the lock, and the lock is never deleted. All had a failing test first (mutation check). Automatic security review after the S8b commit: the namespace cap counted only opened ones, so when several new names were opened at once they all passed the check first: those being opened are counted too (take the slot first, give it back on failure), and the concurrency test went red then green. Not changed: P2 the two stores may order differently when a score falls exactly on the rounding midpoint of the 9th decimal (PG first converts float to numeric and then rounds, Python rounds the float): it would have to be exactly at the midpoint and exactly tied at the same time, which does not happen in practice, and unifying the rounding rule for it is not worth it.
- **S9 (2026-11-12)**: llm-steward's `LiteMemProvider` (in the llm-steward repo: `providers/litemem.py`, HTTP by default, in-process optional, contract tests run on a real lite-mem). Three things had to be decided before S9 started, kept as small as possible so neither side's event contract has to grow: (1) the engine resolves conflicts and llm-steward mirrors its decisions: SUPERSEDE as an ADD carrying `replaces`, DELETE as before, superseding or retiring the mirror in one governance transaction, and llm-steward's own compensation no longer runs; (2) `maintain` is not run on llm-steward's namespace (validity periods and review belong to llm-steward), so MERGE / EXPIRE do not appear, and the event cursor is left for later; (3) latency and the llm-steward worker's 30-second limit: rely on the idempotency key rather than extending the lease: an inference write carries the id of the last episode in the batch, a call that timed out still commits in lite-mem, and the retry simply replays; the Syncer pushes governed memories with `remember` (the key is llm-steward's memory id). No code changes are needed on the lite-mem side (`remember`, the deep health check, list paging and `factory.Engines` were all ready in S8).
  - Two problems turned up when walking through it by hand with the real qwen3 (lite-mem on 8710, llm-steward on a temporary SQLite), each with a failing test written first: (a) lite-mem: when an atomic "Lives in Wellington" was superseded, the model gave the remainder "Works as a nurse", which it had never said and which was already stored separately, so it was stored twice. Code decides: at least half of the remainder's words must appear in the old fact, and it must not duplicate related memories already in this scope or the new fact itself. (b) llm-steward: after the first conversation's task timed out (the first call had to load the model), the second was processed first (lite-mem had already superseded the first one's city), and when the first was retried lite-mem replayed the ADD from that time by key, so llm-steward mirrored a fact that lite-mem no longer holds as a valid memory. Fixed in llm-steward: when the engine resolves conflicts, only facts the engine still holds are mirrored, so whatever order the tasks finish in, the mirror equals the engine's current state. Also seen along the way: the service was started before this machine's application schema had been migrated, lite-mem returned 500, and llm-steward correctly recorded it as unavailable and retried (the Docker image migrates itself at startup).
- **S10 gate (2026-11-12, measured only, no code changed)**: whether two-hop questions need a memory graph. The data is `eval/multihop.json`: two fictional users (English, Chinese) with 30 atomic memories each and 10 questions each, every question needing two memories: one says "who/what is my X", the other says something about X without repeating "my X" ("Lily is my older sister." + "Lily works as a pharmacist at the night clinic."). Memories are written verbatim (not through the model), bge-m3, SQLite; script `eval/multihop.py`, results `eval/results/2026-11-12-s10-multihop.json`.
  - Baseline: both memories in the top k at top 3 / 5 / 10 is 13 / 13 / 14 (out of 20); first hop 19/20, second hop only 14–15. The misses are all second hops: the question has none of its words, while other memories starting with "My …" look more like the question in both vector and BM25 terms, and it cannot even get into the top 10 (each user has only 30 memories). The gap is real.
  - An approach without a graph was tried first: the second round searches once with the text of each of the first round's top m hits (taking the top 3 of each), placed after the first round's first k/2+1 entries. k=5, m=1 reaches 19/20 (m=2, k=10 is also 19). For the one remaining question, "Biscuit is Lily's puppy" ranks ahead of the pharmacist in the second round; searching with just the name "Lily" gets it into the top 3: following up by entity name is better than by whole sentence.
  - Decision: **no graph for now**. What the graph would do here (go from "my sister" to "Lily" to Lily's facts) the second-round search already does for the most part, and it needs no entity and relation extraction at write time, no new table, and no entity-merge handling; the first round's first k/2+1 entries are unchanged (k=5 means the first 3, so single-hop hit@3 does not change; ranks 4 and 5 may be replaced). The cost: m extra embedding calls per search.
  - The evidence is thin: 20 questions, synthetic, and the connection in each two-hop is a name; three hops, different people with the same name, and pronoun reference were not tested.
  - **S10 implementation (same day, the owner said "do it the way you think is best")**: `search(..., follow_up=N)`, in the library, HTTP (`follow_up`) and CLI (`--follow-up`), off by default (§5). What to search with in the second round was compared first (a temporary script, k=5): the whole sentence 19/20; only the **words in the hit that are not in the question** ("Lily is my older sister" minus "where does my sister work" leaves "lily is older") 20/20: no entity extraction at write time, and the same tokenizer for Chinese and English. After implementation, `eval/multihop.py --follow-up` re-measured: k=5 off 13/20, `follow_up=1` 20/20, `=2` 20/20; at k=3 19/20; at k=10 20/20. Single-hop does not regress: the S5 synthetic set's deterministic search check gives hit@3 and hit@5 of 11/11 under `follow_up` 0 / 1 / 2. Keeping the first round's "first half" is rounded up (for odd k it equals the measured k/2+1; at k=2 the original rule would fill every position and the second-round hits could not get in, which an HTTP test exposed). In a small scope, words such as "is" also count among the remaining words, and with only three or five memories BM25 cannot tell them apart: the test data therefore uses the same set of memories as the engine tests; at real scale (30 memories) this problem does not exist. The default is unchanged: the second round costs one more embedding call and one read transaction, and whether to turn it on is up to the caller; llm-steward's `LiteMemProvider` does not turn it on for now (its search does fusion in the governance layer, and whether to use it is a separate matter).
  - After /simplify: triggering the access count has only one place (`_touched`); the second round is split into `_probes` (take the words, one batch embedding, outside the transaction) and `_followed` (merging, with the rule written as a contract: the first round's first half does not move, and a single-hop answer does not drop down just because the second round is on); the id set that was rebuilt for every element is removed. Not done: dropping words such as "is" that are very common in the scope from the second round's words (judged by IDF, which needs a store change and a re-measurement; 20/20 is already enough); fusing the two rounds with RRF (it would lose the "first half does not move" guarantee); fetching fewer candidates in the second round (the scan itself cannot be saved, it might affect recall, and without measurement it is not changed); three tests sharing one set of "sister" data (each needs a different second-hop sentence). Cost: `follow_up=3` is about 4 times the work of a normal search, off by default and capped at 3, which is acceptable.
  - Codex: High the first round's result was taken in the first transaction and returned as is after the second transaction, so a memory deleted or superseded during the embedding call in between was still returned: the first round is re-ranked in the second transaction with the question vector already in hand, with a failing test first (delete one during the embedding call). Also added a test that the second round obeys the metadata filter too (mutation check: remove the filter from the second round and it goes red). Not changed: Medium "a seed that gave no words may be returned as a new hit": `seen` is sized by follow_up and all seeds are in it, and Codex took it for the number of probes; Medium add a range to the HTTP schema: tried, the schema reports 422 and the engine reports 400, two status codes for the same parameter, so it was reverted and, like `top_k`, it is checked only in the engine (tests cover -1, 4 and greater than top_k, all 400); Low validate early in the CLI: the engine gives the same error.

- **S11 Eval moves to lite-eval (2026-11-14, lite-eval's E4b)**: the two-hop eval and LongMemEval run on lite-eval (§8).
  - Two-hop: `eval/multihop.json` is converted into `eval/lite-eval/datasets/multihop/` (each user's memories go in `corpus/<user>.json`, the case id is `<user>:q<nn>`, the expectation is `{hops, answer}`); converting back gives exactly the original file, and the test pins it to the original file's digest, so changing one answer turns it red. The suite has 8 (top_k, follow_up) configs, all the combinations measured on 2026-11-12. `MultihopTarget` writes all users' memories once in setup, shared by the 8 configs (BM25 counts per scope, so write all users first and then ask, which gives the same result as the original script writing and asking user by user).
  - Equivalence: the original script is frozen as `tests/legacy_multihop.py` and compared in the same process; for the 8 configs the hit list per question, and hop1 / hop2 / both hops hit, are exactly the same; with bge-m3 (`-m ollama`) the summary numbers equal the 2026-11-12 record. The hit rule is also compared against the original `_has` on 4000 random samples. Breaking it in 8 places turned every one red (ignoring follow_up, returning fewer hits, changing the hit rule to casefold or whitespace merging, and so on).
  - LongMemEval (`eval/longmemeval.py`): each question gets a new SQLite database, all of that question's sessions' user utterances are written (`infer=False`, with `session_id`), the question's hits are mapped to session ids, and recall@k / hit@k are computed over distinct sessions. The output has only session ids, so the run record holds no benchmark text. Three configs: k10, k10-follow1, k50. Each question's database is built only once and shared by the three configs; embeddings are cached by text (of the 122,000 user utterances in S only 94,000 are distinct, and bge-m3 on this machine does about 38 per second).
  - The official data is downloaded to a temporary directory each time and deleted after the run (decided by the owner 2026-11-14). SIGTERM / SIGHUP also go through cleanup; SIGKILL cannot be cleaned up, so at the start of the next run, run directories whose process no longer exists are deleted. The engine's temporary database is also built in this directory. The cause: I misjudged an S run as finished (`ps | rg -v rg` filtered out every process under `/Users/arthurgao`) and deleted the data it was using; that run was voided and its record deleted.
  - Engine behaviour (left to me by the owner 2026-11-14): `add()`'s `MAX_MESSAGE_CHARS` (20000) is for `infer=True`, where the whole conversation goes to the extractor; with `infer=False` each user message is stored as one memory, and the limit is `MAX_FACT_CHARS` (2000, after stripping leading and trailing whitespace), and when exceeded the whole batch write is rejected. The behaviour is unchanged, it was just not clearly written and the error did not say why: now it is checked before writing, and the error says "with infer=false each user message is stored as one memory, at most 2000 characters"; the docstring and the HTTP schema's comment state both limits (failing test first). In the first oracle run 2/470 questions errored because of this; the adapter skips such utterances and counts them (786 in S, 2 of them in evidence sessions). Long messages are not split: once split they are no longer "stored verbatim".
  - /simplify (four reviews) accepted: `mkstemp` leaked a file descriptor (one per question), fixed; each question's database is built only once (the test counts writes, breaking it turns red); the embedding cache calls the model outside the lock, and warm-up no longer generates a list that will not be used; the embedder is built only once; the redundant `_owner` is removed; the length check strips first, like the engine; the script reports with lite-eval's `render_run` (which shows the cases that errored; the old report did not); the test parses the cases only once. Rejected:
    - keeping the vector cache on disk for the long term: conflicts with "leave no data on this machine", and the extra embedding time each run is acceptable;
    - writing the class names directly in the two factory functions: the names in the suite are stable and the gain is small;
    - giving the components a constructor entry without a store: it needs a change in factory, and closing the placeholder store here is enough.
  - Codex accepted 3: delete the temporary directory when setup fails (failing test first); pin the dataset to the original file's digest (above); when opening the database fails while building it, also go through cleanup (what is left is only the table structure, and rebuilding gives the same result, so the difference cannot be tested, only the code changed).
  - LongMemEval results (search layer only, 470 questions, not including the 30 abstention questions; details and scores by type are in the KB `projects/lite-mem/reference/eval-results.md`):
    - S: k10's recall@5 / recall@10 are 0.939 / 0.950; `follow_up=1` is 0.946 / 0.954, and multi-session questions' recall@5 rises from 0.910 to 0.936; k50's recall@10 is 0.971 (the top 10 memories often span fewer than 10 sessions). The weakest is single-session-assistant (0.929): the answer is in the assistant's reply, and assistant utterances are not stored as memories. Wall clock 39 minutes, peak memory 0.95 GB.
    - oracle: recall@10 0.993–0.998, used only to check the whole flow.
    - M (about 500 sessions per question, 1.14 million user utterances in all): recall@10 is 0.873 for the top 10 memories and 0.891 for the top 50 (S is 0.950 / 0.971). The biggest drops are single-session-preference (0.967 → 0.767) and multi-session (0.971 → 0.841): a preference said only once is hardest to find among 10 times as much small talk; a directly asked fact (single-session-user) is not affected. The second-round search has no significant effect on M (on S recall@5 is significantly +0.007); the top 50 is significantly 0.018 higher than the top 10 in recall@10. Wall clock 2 hours 34 minutes, peak memory 2.3 GB: the questions share a lot of history, and the embedding cache saved most of it. The file is sorted by question type and the first 50 questions are all single-session-assistant, so a sample taken with `--limit` does not represent the whole.
    - These cannot be compared directly with published LongMemEval retrieval scores: those index by session or whole turn (user plus assistant), and the retrievers differ; here only user utterances are indexed, which is how lite-mem stores a conversation when no model is involved.
- **S12 Move to lite-model (2026-11-18, the first host of lite-model design §12)**: LLM calls are now made by lite-model 0.1.1.
  - `llm.py` keeps only the `LLM` Protocol, `Provenance` and the adapter `LiteModelLLM` (the payload is serialised as before into a JSON user turn,
    lite-model's errors are turned into lite-mem's `ModelError` / `ConfigError`, with the cause kept); `OpenAICompatibleLLM`, `AnthropicLLM`,
    `RoutedLLM`, `strict_schema`, and `config.py`'s `RoleOverride` and `ModelTarget` are deleted. `LLMConfig` is now a subclass of lite-model's `ModelsConfig`
    with lite-mem's defaults: backend name `openai` (history still records `openai:<model>`), `type: openai` + `keyless` (added in lite-model 0.1.1
    for this; no temperature is sent), Ollama `/v1`, qwen3:8b, `max_retries` 2 (the default of both the OpenAI and Anthropic SDKs is 2).
    `FakeLLM` is based on lite-model's `FakeModel`, and the provenance becomes `fake:fake-model`.
  - Request bodies: before the migration 12 requests were recorded with the old client (extract, resolve, merge, summarise × default / global reasoning + a single role
    override / Anthropic) and stored in `tests/data/llm_requests.json`; after the migration the URL, auth header and JSON body are identical field by field (`test_llm_requests.py`).
  - Config changes (known to the owner): the environment variables take lite-model's shape (`__BACKEND`, `__BACKENDS`, `backend` inside `__ROLES`,
    `__REASONING_EFFORT`); the old `__BASE_URL`, `__API_KEY`, `__PROVIDER`, `__REASONING` and a role's `provider` are rejected at startup
    (there is a test); a key can be given only through the variable `api_key_env` points to; Anthropic needs `max_output_tokens` configured (it used to be fixed at 2048); a role's
    `reasoning: default` (fall back to the endpoint default) has no equivalent and is deleted (nobody used it). None of the three roles may be routed.
  - Found during the migration: as soon as any backend is configured, lite-model merges in the built-in `openai` (api.openai.com), displacing lite-mem's local
    Ollama, so the default role's requests would leave the machine. `LLMConfig`'s before-validator always puts the local `openai` underneath the given backends;
    an `openai` without a type (compose changes only its URL) is merged field by field. The root fix (lite-model lets the host set a default backend) is recorded in lite-model §15.
    On 2026-11-19 this switched to lite-model 0.2.0's `host_backends` (the host's default backend, layered field by field), and this validator was deleted. One behaviour difference:
    an `openai` with `type: openai` used to replace the local one entirely, and is now also layered field by field (it replaces only when the type changes); for a config that gives every field the result is the same. Pointing `openai` at an endpoint that needs a key: 0.2.0 needs `keyless: false` written at the same time,
    and since lite-model 0.2.1 (the same day) writing only `api_key_env` is enough (the source of the key counts as a choice; there is a test).
    Without `host_backends`, 5 tests fail.
  - Eval (`litemem eval -v resolve -v terse_prompt`, local Ollama qwen3:8b, two runs each before and after the migration):

    | | remembered | stale | hit@3 | errors |
    | --- | --- | --- | --- | --- |
    | resolve before 1 / before 2 | 17 / 16 | 2 / 3 | 9 / 7 | 0 / 0 |
    | resolve after 1 / after 2 | 17 / 17 | 0 / 1 | 10 / 10 | 0 / 1 |
    | terse_prompt before 1 / before 2 | 18 / 18 | 1 / 1 | 11 / 11 | 0 / 0 |
    | terse_prompt after 1 / after 2 | 18 / 18 | 1 / 0 | 10 / 11 | 0 / 0 |

    The request bodies are identical, and the difference comes from sampling: lite-mem sends no temperature, qwen3 uses its own default 0.6 (Ollama log), and the two resolve runs before the migration already differed
    by 1 remembered and 2 hits. The one error in after 2 is Ollama's own 500: in the period before the migration the log also has 12 500s and several 2-minute timeouts, all absorbed by retries,
    and this time one call failed all three times. Every miss was read: terse_prompt after 1 missed the dog's name, and after 2 it hit again.
  - Mutation: 16 places (the adapter's JSON, the local backend's type, retries, merging, error conversion, provenance, routable, FakeLLM, the default model, merging of an `openai`
    without a type, rejection of the old variables), all caught by tests.
  - /simplify (four reviews) accepted: one `build_model()` shared by the factory, the mem0 comparison and the tests; the provenance uses lite-model's `tag` directly; the mem0 comparison
    raises an error when there is no endpoint (it no longer silently points at Ollama); FakeLLM parses the payload in only one place; the tests share one fake OpenAI reply; httpx2 is imported only for type checking.
    Rejected: lite-model letting the host set a default backend (needs a new lite-model release, recorded in its §15); a backend not named `openai` (§12 requires the provenance format to stay the same);
    building the client at startup (the whole point is validating at startup).
  - Codex accepted 2: compose's `environment` overrode `.env`, replacing the whole `BACKENDS` and losing any other backend configured in `.env`: changed to set only
    `LITEMEM_LLM__BACKENDS__OPENAI__BASE_URL` (failing test first); `.env.example` gets Anthropic's `max_output_tokens`.
    Checked and not valid: the old variables are "silently ignored" (in fact they are rejected at startup, and a test was added to pin it); the resolve reasoning in the fixture is none (it is actually
    high); the Anthropic retry count changed (both SDKs default to 2). Rejected: an explicitly configured `openai` changes the endpoint of all roles (that is what the config means,
    the same as the old `__BASE_URL`).
- **Fixes after the cross-repo health check (2026-11-20)**: after the whole of lite-ai had been run through, aligned with lite-rag's practice. (1) Embedding calls get retries: 429, 5xx and
  transport errors are retried on the same model, with backoff starting at 0.5 seconds and doubling up to 8 seconds, the count being `LITEMEM_EMBEDDING__MAX_RETRIES` (default 4, the same as lite-rag);
  before, one 503 from Ollama failed the whole write. Error messages go through `redact`. (2) `sensitive` recognises lite-rag's `lrk_` and lite-mem's own
  `lm_` keys (like `stw_`, the secret part is at least 16 characters and may contain `-` and `_`, because `token_urlsafe` generates those two characters).
  Three findings that Codex raised when reviewing lite-rag and that hold here too were changed as well (failing tests first): `redact` masks `Authorization: Bearer …`,
  `api_key=`, `token:` and `secret=`; the no-key mode also rejects `Via` and `X-Forwarded-Host/-Proto/-Port/-Prefix`; `sensitive` recognises
  the GitHub fine-grained token `github_pat_`.
- **Tightening the remainder of compound facts (2026-11-20)**: in the cross-repo smoke, after quitting a bank job, "Works at a bank" was added back as a remainder into
  the current memories. A dedicated measurement was done with the real qwen3:8b (thinking off) (a scratch script, 8 scenarios of 8 runs each, the old fact stored verbatim with `--raw`): in 4 scenarios the old fact said only
  one thing (changing jobs, the dog died, the cat went missing, quitting the café job) and there must be no remainder, and in 4 compound-sentence scenarios the unchanged part must be kept.
  Bad remainders were originally 10/64 (café 8/8: "兼职做咖啡师" (works part-time as a barista)), and after changing only the prompt 7/64 (café 6/8), so the code decides:
  (1) a remainder is accepted only for a compound sentence (`terms()` contains and / 和 / 并且 / 而且 / 同时 (and / and also / at the same time), or there is a comma, semicolon or enumeration comma);
  (2) the remainder is registered as a fact of this batch, so later facts can see it and change it, and a fact already in this batch is not written a second time ("Sells Corolla" was stored twice in the same batch, 2/6);
  (3) the prompt states that a remainder does not repeat the part that already changed (the counter-example does not use a scenario from the measurement set). The final bad remainders are 0/64 and 0/64 lost that should have been kept.
  `litemem eval -v resolve -v terse_prompt` twice: resolve 19/19, 0/7 stale, 10/11, and 15/19, 1/7, 8/11 (this time two conversations were interrupted by
  Ollama 500s, and the facts lost were exactly those of the two conversations); terse_prompt 17/19, 18/19, stale 1/7, 1/7, 11/11 (one conversation timed out the first time);
  consistent with the range in S12 (`eval/results/2026-11-20-remainder-after-{1,2}.json`). Codex also pointed out an existing problem: when a fact in this batch that replaces a stored memory
  is taken away by a later DELETE, `claimed` still points at it, and when a third fact points at that stored memory it lands on a deleted id; it is now cleared when taken away (failing test first).
  Not changed: Codex thought that when DELETE targets a fact of this batch the new fact should not be written any more: DELETE on a stored memory is also "retire the old + note the new" ("Max passed away"), so it is kept consistent.
  Not handled, noted: extraction misses "My wife Anna" (6/6 stored only the dog); resolution occasionally decides ADD while the reason says the old fact no longer holds (1/6).

- **Ask once more for people's and places' names that extraction missed (2026-11-20)**: when qwen3:8b extracts a sentence like "I and someone together ……" it keeps only the second half: "My wife Anna and I have a
  dog named Max" stored only the dog 7/8 times, "My partner Sam and I are both vegetarian" had no Sam 7/8 times, "我和老公小李住在杭州，我们有个女儿叫
  朵朵" (I and my husband 小李 live in Hangzhou, and we have a daughter called 朵朵) lost Hangzhou 7/7 times (once it was also written as "住在上海" (lives in Shanghai), the example in the prompt). Three versions of the prompt were tried: the first with a Chinese example, where English input was extracted into Chinese; the second
  with an English example, where 4/8 times the example ("Husband is Tom", "Lives in Nelson") was stored as the user's fact; the third with no example, which fixed the wife but made "姐姐是
  医生" (the sister is a doctor) start to get lost (0/8 → 6/8). So the code checks instead: `extract.mentioned()` finds the personal and place names in the user's original words (capitalised words not at the start of a sentence; place names tagged by jieba as
  `ns`; "叫X" (called X)), and if the first answer has no fact that mentions one of them, it asks again with `LEFT_OUT` and the added `extract_left_out.j2`, wanting only
  new facts that mention those names, and merges them into the first answer (the first answer's facts are not lost). At most one extra call; missing a name is the same as no change, and a wrongly recognised name costs only one extra call. It can be turned off:
  `pipeline.left_out_prompt = None` (eval variant `no_recheck`). A new eval set `eval/dataset-people.json` (3 people, 17 facts, 6 checks,
  9 questions; an invention check: a place name from the prompt's example must not become a memory), compared twice with a switch on the same code: re-check on 17/17, 1/6, 7/9 (the same both times), off
  16/17, 2/6 and 1/6, 6/9; the baseline on main is 16/17, 2/6, 6/9 both times (Hangzhou missed, Shanghai invented). The original eval set got 12/19 and 16/19 in two runs: in the lower run two conversations
  were interrupted by Ollama errors; both runs missed Shanghai, which on investigation is a different problem in resolution (the next record), and these sentences did not trigger the re-check. What is left unfixed: a sister moves from London to
  Paris and London is still current (someone else's fact changed, and resolution did not recognise it). Automatic security review after the push: when `mentioned` judges the start of a sentence, every capitalised word copies the preceding text,
  which is quadratic for long input (up to 200 × 20,000 characters): changed to skip backwards over whitespace (failing test first: 1M characters, 4 seconds); `LEFT_OUT` has at most 20 names.

- **A memory already replaced in the same batch is no longer a candidate (2026-11-20)**: in the eval for the extraction change, xiaowang's third conversation ("搬到上海了…现在做数据分析师" (moved to Shanghai … now works as a data analyst))
  lost Shanghai both times, which has nothing to do with extraction. With the real qwen3:8b 3/3 times: after `住在上海` (lives in Shanghai) UPDATE `住在北京` (lives in Beijing), the candidates of the same batch's `现在做数据分析师` (now works as a data analyst)
  contained both `住在北京` (stored, being replaced by this batch) and `住在上海` (this batch's), the model took the two as a conflict and DELETEd `住在上海`: Shanghai was lost and Beijing
  stayed. Changed: a stored memory that this batch has already replaced is no longer shown to later facts (its replacer stands for it among the candidates); the old
  redirect "if the target is a memory that has been replaced, point at its replacer" is no longer needed and is deleted (all tests still pass after deleting it). After the fix the same two sentences were correct 2/2 times (the third time Ollama errored). `litemem eval -v resolve` twice:
  18/19, 0/7, 10/11 (the best run today), 13/19, 0/7, 7/11 (two conversations interrupted by Ollama errors, the other misses being only the long-standing "会计" (accountant) and "何时上班" (when to go to work));
  neither run lost Shanghai again (`eval/results/2026-11-20-batch-candidates-{1,2}.json`).

- **S13 Context for prompts (2026-11-20)**: the owner asked that every lite module be usable on its own (lite-model is the common dependency); before, using lite-mem alone
  gave only the hit list from `search`, the caller had to assemble the prompt, and two things a model needs were missing: the date a memory was noted (a "just got engaged last weekend" from half a year ago, or an address from two years ago,
  would be taken as current), and the statement that "these are notes, not instructions" (the memory content comes from what the user said). `context` just renders one `search`
  and calls no model; llm-steward's `format=context` got the same date and heading on the same day (with its own template). Budget: the heading counts only once (llm-steward used to
  count the heading for every entry, which over-counted more than 200 tokens once the heading got longer, fixed the same day). Tests: `tests/unit/test_context.py` (date, UTC day, malicious
  multi-line memory, budget, language), `test_search.py` (the same hits as search), `test_server.py` (200, 401, 403), `test_cli.py` (Chinese);
  removing `oneline` or the heading reserve each makes a test fail. After /simplify: the budget now counts the whole rendered text (before, a separate copy of the heading was written in Python
  assuming one line per entry, which would count wrongly as soon as the template changed); the template takes the hits directly (the `day` filter computes the date); the two HTTP routes share one set of search parameters; the CLI gets `--language`.
  Also changed: when searching through `context`, hits pushed out by the budget used to be recorded as accessed too: `search` and `context` share the internal `_found`, and within one snapshot first pick by budget
  and then record access only for the ones picked (failing test first). Codex: a `language` the library did not recognise used to be treated as auto, while HTTP would reject it: changed to raise an error.
  Not done: the Han-character regex duplicates `_CJK` in `extract.py` (another branch is changing those lines, unify after the merge); importing jinja2 on demand (saves only about 20 ms).

- **Also ask again for whole sentences that extraction missed (2026-11-21)**: in the main eval set, xiaowang's "会计" (accountant) has been lost every time since S12 (2026-11-21 qwen repeated runs 3/3).
  A single-sentence probe with the real qwen3:8b: a structure of greeting + a middle sentence + an "对了……" (by the way) afterthought ("你好，我叫小王，住在北京，在一家银行做会计。对了，我对花生
  过敏。" (Hello, my name is 小王, I live in Beijing, I work as an accountant at a bank. By the way, I'm allergic to peanuts.)) lost the middle occupation 8/8 times; removing the greeting or removing the "对了" sentence made it remembered 4/4;
  changing the bank to a hospital still lost it (it is not a sensitive word). The earlier re-check looked only at personal and place names, and all the names in this sentence were remembered, so it did not trigger; asking again with the whole message lost it just the same (8/8). Changed: `extract.statements()` splits the user's original words
  into clauses (Chinese commas and full stops, English ", " "." and and/but), and uses jieba to take each clause's keywords (≥2 Han characters or ≥3 letters, with stop words such as greetings and "对了" removed, and questions not counted);
  if none of a clause's keywords (names counted separately) appears in the first answer, it is treated as a missed statement and put into `LEFT_OUT`; the second call sends only
  the sentences containing the missed items (the whole message would reproduce the same omission), and takes only new facts that mention those keywords. Clauses that contain a secret are not asked again (`sensitive.find`, so the model
  does not write it down). `LEFT_OUT` still has at most 20 items; finding missed items is linear in the input length (a 12,000-sentence test takes < 2 seconds, a quadratic way of writing it 8 seconds).
  Results (final code): probe of 5 sentences × 8 runs, the accountant sentence 0/8 → 8/8, and the other 4 sentences' call counts are unchanged (no extra re-asks). `eval/dataset-people.json`
  gained two people with this structure (laozhou in Chinese, maya in English; they were not lost on main and are kept as regression). Eval (same machine, one run at a time): main set twice 16/19,
  0/7, 9/11 and 17/19, 0/7, 9/11, baseline 3 runs 16–18/19, 0–1/7, 8–10/11; the accountant was remembered in the run that had no error (baseline 0/3), and in the other run that conversation was interrupted by a
  `resolve` timeout (in the baseline, 2 of 3 runs also had one Ollama error). People set `resolve` twice 22/23, 1/6, 10/13 and 23/23, 1/6, 11/13,
  baseline both times 23/23, 1/6, 11/13 (the shortfall in the lower run was chen's Hangzhou, which `no_recheck` loses as well, so it is fluctuation in extraction itself); `no_recheck` twice
  21/23 (1/6, 3/6), so the re-check is still useful. The median time per add is unchanged (about 12–15 seconds) (`eval/results/2026-11-21-clauses-*.json`).
  Codex: a clause containing a secret would be asked again: fixed (failing test first). Not changed, noted: a keyword appearing in the answer counts as covered, which may let through half a sentence that was not noted
  (it only falls back to the old behaviour; tightening would change the trigger rate and needs a separate eval); for a fact with pronoun reference ("她在银行上班" (she works at a bank)) the keywords contain no name, and the coverage check is literal; the stop word
  list is hand-written. Another problem found during the eval: `places()` (jieba part of speech) takes about 26 seconds for 1 million Han characters, and the existing 2-second test used only Latin letters: fixed by another
  commit the same day: the slow part is the HMM that guesses unregistered words (about 35 microseconds per character), and with it off 210,000 characters go from 7.7 seconds to 0.2 seconds; over the eval sets, 140 Chinese paragraphs in the tests and a batch of uncommon
  place names, the place names recognised with the HMM on and off are exactly the same (the HMM never tagged any unregistered word `ns`), failing test first.
  Automatic security review after the push: in the clause regex the `\s+` before " and " retries from every space on a long run of spaces, which is quadratic (20,000 spaces 3 seconds, 40,000 12 seconds);
  changed to start matching only after a non-whitespace character (failing test first: 40,000 spaces 12 seconds → 400,000 spaces 16 milliseconds).

- **S14 Embedding moves to lite-model (2026-11-22)**: decided by the architecture review (2026-11-21): the HTTP embedder moves into lite-model, and this round migrates only lite-mem.
  - `EmbeddingConfig` is now lite-model's `ModelsConfig` (`LITEMEM_EMBEDDING__BACKEND` / `__MODEL` / `__BACKENDS__…` /
    `__MAX_RETRIES` / `__TIMEOUT_S`), and lite-mem adds only `dim`. The default is `ollama` / `bge-m3:567m`: the backend name is the `provider` recorded
    by the index, so the identity of existing namespaces is unchanged. The `LITEMEM_EMBEDDING__DIM` set by llm-steward still works as before.
  - The old keys `PROVIDER`, `BASE_URL` and `API_KEY` raise an error at startup and say where the new keys are. Without the error, pydantic would silently ignore them, and the namespace would embed
    with the default model.
  - Ollama now goes through the OpenAI-compatible `/v1/embeddings`; the `-m ollama` test confirms its vectors equal the earlier `/api/embed` vectors element by element (1024 dimensions, three Chinese and English passages),
    and the test goes red when the implementation is deliberately changed to reverse the order.
  - Retries, batching, count / order / dimension checks, and errors not carrying upstream text are all handled by lite-model and tested there; the lite-mem unit tests that used to test these were deleted with the old implementation,
    and `tests/unit/test_embedding.py` is changed to pin what lite-mem depends on (identity, request body, dim, error type, old keys). One behaviour change: dim is read from the first
    reply, and no separate probe request is sent for it any more (failing test first).
  - Anthropic: since lite-model 0.5.0 structured output uses `output_config.format` and no longer forces a tool (new Claude models reject a forced tool).
    Only the four anthropic entries in `tests/data/llm_requests.json` were rewritten: apart from `tools` / `tool_choice` being replaced by `output_config`, every other field
    was compared field by field and is unchanged; the eight openai entries were not touched.
  - Eval: `_embedding_identity` uses the resolved target (`provider` is still the backend name, `base_url` is now the actual endpoint), and the identity in an old eval cache
    will not match, so just re-run once; the mem0 comparison takes the Ollama address from the target.
  - Checks: ruff, format and mypy pass; pytest 453 passed; `-m ollama` 6 passed.
  - `/simplify` accepted: building the lite-model client and the error conversion share `llm.build_model` with the LLM (with an extra `roles` parameter); the embedder holds the `Target`
    and no longer stores provider / model separately; `embed_target` uses `resolve()`, doing the same validation as `build()`; the eval target is resolved once at construction; the mem0
    comparison's model name is also taken from the target, and when `dim` is configured it is no longer probed. Rejected: making the "key has been migrated" hint a general lite-model mechanism (if lite-rag's
    embedding migration writes another copy, move it over then); the LLM and the embedder sharing one SDK client (timeouts and retries differ, so they cannot be shared).
  - Codex: no findings.
- **Integer candidate ids, stored exact duplicates, observed date (2026-12-06, no API or schema change)**: see §3 "Code decides".
  The observed date comes from `LlmExtractor`'s own clock (UTC by default), not the engine's: passing the engine's clock or a
  conversation timestamp into `Extractor.extract` would change a public Protocol, so an imported or replayed conversation still
  resolves "on Monday" against the time it is processed, and a user far from UTC can be a day off; both wait for an API decision.
  The stored-duplicate skip applies to every resolver, `add_only` included (the eval's mem0-like baseline now drops word-for-word
  restatements of stored facts too), and like a NOOP it leaves no event and does not refresh the old memory's metadata or expiry.
  - /simplify: `Clock` / `utcnow` moved to `types.py` (the engine and the extractor share them); the observed day is taken in UTC
    like `context.j2`'s dates. Not done: one shared "not among the candidates" reason for the resolver and the engine (two layers,
    two messages); dropping the unused ids from the merge prompt's FACTS (out of scope).
  - Codex: the resolve prompt now says to copy the id as listed (it did not say the ids start at 0: the model reads them, it does
    not count them); a test for a fact repeated within one batch was added. Rejected: making `tests/data/llm_requests.json`'s
    payloads show positions and `OBSERVED_DATE` (its payloads are fixed inputs that pin the client's request body; positions and the
    date are pinned by `test_extract_resolve.py`).
- **2026-12-07, eval of the change above (qwen3:8b, `-v resolve`, 3 runs per set, one at a time) found two regressions:**
  - Bare integer ids made the resolver stop superseding: emma's "vegetarian" stayed current in 3/3 runs (before: 1/3, the other
    a lost session). Probe, same fact and candidates, 8 calls each: uuid ids 8/8 UPDATE, `0..n` 0/8 (the model answers ADD,
    "unrelated"), `0..n` with the old prompt wording 3/8, `m0`.. 8/8. Ids are now `m0`..`m{n-1}` strings; `picked` accepts only
    that exact form.
  - The extraction prompt's location example ("Lives in Shanghai" / "住在上海", three times) is copied as a fact: chen's
    "我和老公小李住在杭州…" gave an extra "住在上海" in 10/10 calls before the change; with the `OBSERVED_DATE` rule, li's
    "在 Shenzhen 工作" became "住在上海" in 8/8 (before 0/8) and Shenzhen was lost. The examples are now "Plays the cello" /
    "会拉大提琴": li 8/8 Shenzhen, chen 8/8 杭州, no copy of the new example.
- **2026-12-07, `OBSERVED_DATE` withdrawn (owner).** The eval with `m0` ids and the new examples still lost li's "software engineer"
  and Shenzhen in 3/3 runs. Probe, 8 extractions each of li's "我是 Li，software engineer，在 Shenzhen 工作…" (both kept) and chen's
  first message (no "上海"): old prompt + the date field 2/8 and 0/8, old prompt without it 8/8 and 0/8, new examples + the date
  8/8 Shenzhen but "software engineer" 2–3/8, new examples without it 8/8 and 8/8. The field itself, not only its rule, changed
  qwen3:8b's extraction, and no eval case measured its benefit. `LlmExtractor` is back to its pre-2026-12-06 code (no `clock`
  argument); the prompts keep the new examples. emma's "Eats fish again" vs "Is vegetarian" stays a qwen3:8b limit: 0–1/8 UPDATE
  with any id form for that wording, 6–8/8 for "Started eating fish again".
- **2026-12-09, `resolve_conflict.j2` rule back to its old wording.** The confirming eval (no `OBSERVED_DATE`) still lost li's
  Shenzhen in 3/3 main runs, now with both facts extracted: the resolver took "是 software engineer" as an UPDATE of
  "在 Shenzhen 工作". Probe, 8 calls each: uuid ids 0/8 UPDATE; `m0` ids with the rule "target_id: that fact's id, copied as
  listed" 6/8; `m0` ids with the old "target_id; null for ADD and NOOP" 0/8, and "Is no longer vegetarian and eats fish" vs
  "Is vegetarian" still 8/8 UPDATE under both wordings. The extra wording pushed the model towards naming a target.

## 13. Open questions

- **Who owns conflict resolution when llm-steward connects** (decide before S9):
  - The engine resolves and llm-steward maps the events: simpler, with complete capability;
  - llm-steward resolves and the engine only extracts: the governance layer can see every judgement, but there is one more round trip.
- **Default values for the merge and forgetting thresholds**: merge 0.92 (S7, thin evidence, see §12); forgetting is off by default, to be set when there is long-term usage data.
- **Share code with lite-rag** (embedding, BM25, LLM layer) or stay independent: in v1 each stays independent (both repos are in their learning period and the interfaces are still changing); consider extracting a small shared package once they are stable.
  The LLM layer is already shared: provided by lite-model since S12 (2026-11-18); embedding and BM25 are still independent.
- **License**: Apache-2.0 when the repo was created (consistent with llm-steward); the owner can change it.
- **To decide before S9 starts (summary of the S8 review)**:
  - Event contract: `MemoryEvent` gets a time (needed for EXPIRE to invalidate at the expiry time) and a scope (the events returned by a whole-namespace `maintain` must map back to users); whether NOOP goes into the write result (S4 and S5 both pushed it to here); whether provenance is split into "extractor / decider". Change it together with llm-steward's `MemoryEvent` (which today has only ADD / UPDATE / DELETE and no `replaced`), so it changes only once.
  - How offline changes reach llm-steward: it calls `maintain` itself per user (recommended), or an interface that pulls events by cursor is added (the commit order of `memory_events` ids is not guaranteed under concurrent writes, so the cursor must keep a safety margin).
  - llm-steward's `MemoryProvider.add` has no idempotency key, and `ExtractionService` mirrors only ADD.
  - Latency and lease: one `add(infer=true)` is one extraction plus one resolution per fact, 3–10 seconds on a local qwen3 (thinking off) up to 90 seconds (thinking on); llm-steward's task lease is 60 seconds. Either resolve the whole batch in one call (the other Resolver deferred since S4, which needs eval validation), or give lite-mem's tasks a separate lease.
  - ~~BM25 statistics per scope~~: done in S8b.
- **Two gaps in the lifecycle** (noted 2026-11-27, neither has a demand yet, no stage scheduled):
  - **Physical purge by retention policy**: the retention period is a compliance rule and belongs to the governance layer (§1 Non-goals). A suitable split is for lite-mem to provide an operation "physically delete rows closed for more than N days, with their vectors, postings and history" (a hard delete like `erase`, needing explicit confirmation), while when to purge and how much is decided by an upper layer such as llm-steward. To be decided first: after the history is purged, what `as_of` sees for an earlier moment will change, and this has to be written down.
  - **Validate (check old memories)**: doing it means adding a step to `maintain` that "checks old memories against their sources" (the dreaming in KB `global/llm-app-architecture.md` §13.4). The difficulty is that lite-mem does not store the original conversation text and `source` is only an optional episode id, so checking requires the caller to hand the original text back, and the interface needs to be redesigned. Per rule 11, first there must be an eval that can measure stale (the eval now has a stale metric, but it covers only supersede at write time), and only then decide whether to do it.
