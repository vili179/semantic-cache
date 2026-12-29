# Design notes

## Vector store

Keys live in a NumPy array and every lookup scans all of them.

| Entries (384 dimensions) | Exact scan, median | HNSW, median | HNSW build |
|---:|---:|---:|---:|
| 1,000 | 0.06 ms | 0.05 ms | 0.1 s |
| 10,000 | 0.2 ms | 0.1 ms | 0.4 s |
| 100,000 | 1.9 ms | 0.2 ms | 8.6 s |

Random vectors, one query at a time, 4-core cloud CPU, `python -m evaluation.extras`.
Below about 100,000 entries the scan costs less than the verifier, finds the
true nearest entries and allows eviction without rebuilding an index.

## Retrieval

- **Passages** are about 100 words, cut at sentence ends, with one sentence
  repeated so that an answer on a boundary stays whole.
- **BM25 and embeddings miss different things.** Alone they find 78% and 79% in
  the top five, fused 84%. Fusion uses ranks because their scores have
  different units.
- **Search text is the joined questions, not a rewrite.** It beat the human
  rewrite on this data and costs no LLM call. In a chat that changes topic, old
  questions would mislead the search.

## Service

- **Endpoints are plain functions.** FastAPI runs them in worker threads, so a
  slow LLM call does not hold up other users. Turns of one session wait for each
  other; sessions do not.
- **The cache lock is not held while embedding or generating.** Two users who ask
  the same new question at the same moment both pay for it, and the later answer
  is kept.
- **Failures are not cached,** and neither are cut-off answers or "not in the
  sources".
- **Models and passages are mounted, not copied into the image.** They must be
  built with the same scikit-learn version as the image.
- **Embeddings are kept in memory and never dropped.** That suits a demo. A
  service that runs for weeks needs a limit or a store on disk.
- **There is no login.** `session_id` is trusted, so this has to run behind
  something that authenticates.

## Threshold

A false hit returns a wrong answer, while a miss only costs a normal LLM call.
The threshold therefore starts from an error budget (2%) and takes whatever hit
rate that allows. A product where a wrong answer is cheap could choose 5%.

## Eviction and freshness

- Least recently used, with a fixed capacity.
- Optional time to live, because a correct answer can go out of date. Questions
  about "today" or "latest" should skip the cache; this version does not detect
  them.
- `scope` keeps tenants, models and system prompts apart. Sharing across users
  can also reveal that somebody asked a question, so private data needs its own
  scope.

## What breaks at millions of entries

1. **Memory.** The cache keeps two vectors per entry. A million entries take
   3 GB at 384 dimensions and 25 GB at 3,072.
2. **Scan time.** It grows linearly, to roughly 20 ms at a million entries by
   extrapolation. An HNSW index inside pgvector or a similar store replaces it.
3. **More near misses.** Each new entry is another chance to match wrongly. The
   false hit rate was measured with about 8,000 entries and has to be measured
   again at the real size.
4. **One process.** Sessions and entries are in memory. Several servers need a
   shared store.

## Where averaging the history fails

- **Topic changes.** Old questions keep pulling the key toward the old topic.
- **Vague turns.** "Anything else?" carries no topic, and its answer depends on
  what was already said.
- **References to answers.** "The second one" points into an answer, and the key
  holds only questions. The verifier sees the words of the answers, not their
  order.

Rewriting each follow-up as a standalone question with a small LLM would address
all three, at the price of one LLM call for every lookup.

## Proposal: caching for agents (not implemented)

An agent repeats steps more often than whole tasks, so the unit to cache is the
step.

| Step | Cache key | Match | Expires |
|---|---|---|---|
| Read-only tool call | Tool name, version and sorted arguments | Exact | By tool: minutes for prices, days for documents |
| Plan | Goal and available tools | Semantic, verified | When the tool list changes |
| Reasoning over a tool result | Subtask and a hash of the result | Semantic on the subtask, exact on the hash | With the result |
| Tool call with side effects | Never cached | | |

Example: "Compare corn and wheat yields in Illinois since 2000" and later "How
did Illinois wheat do against corn this century?" The plan matches
semantically. Its two calls, `yields(crop=corn, state=IL, from=2000)` and the
same for wheat, match exactly. Only the final answer is generated again.

A wrong plan is worse than a wrong answer because every later step builds on
it, so plans need a stricter threshold than answers.
