# Semantic cache for multi-turn RAG

A chatbot that gets "What about wheat?" cannot look that question up in a
cache, because its meaning sits in the turns before it. This project measures
which cache key handles such follow-ups, for teams that want to reuse LLM
answers without serving wrong ones.

**On 2,000 held-out conversations, at 2% wrong answers to new questions, the
cache answered 67% of repeated questions. Comparing rare words without any
embedding answered 47%. Embedding the conversation and setting a similarity
threshold, the usual design, answered 7%.**

![Correct hits against false hits. At 2% false hits, retrieve then verify reaches 67% of repeats, rare words alone 47%, embedding similarity 7%. Above 10% false hits, rare words alone does as well as the verifier.](docs/tradeoff.png)

On a miss, the question is answered from retrieved passages. For follow-ups,
the right passage is among the top five of 40,344 in 84% of cases. BM25 or
embeddings alone reach 78% and 79% with the same chat history, and 18% is the
best without it. Cache and retrieval run together as
an HTTP service in Docker.

The repeats are follow-ups paired with standalone versions that people wrote.
Those versions reuse the rare words of the conversation, which helps every
method that compares words. The cache does **not** recognize free rewordings:
it accepted none of 1,524 same-meaning pairs written by doctors. It learned to
match a follow-up to its standalone form, and only that.

```
ana: What is the impact of climate change on corn yields in the US?     model
ana: What about wheat?                                                  model
ben: How do interest rates affect the price of gold?                    model
ben: What about wheat?                                                  model
cam: What is the impact of climate change on wheat yields in the US?    cache
dee: How does global warming affect the productivity of maize crops?    model
```

Ben's follow-up has the same words as Ana's and is not reused. Cam gets Ana's
answer about wheat. Dee rewords Ana's first question and is missed.

## How it works

1. **Exact step.** A conversation that repeats word for word is found by its text.
2. **Key.** The current question's embedding is averaged with those of earlier
   questions in the session. They were embedded when they were asked, so a
   lookup needs one new embedding.
3. **Retrieve.** An exact cosine scan returns the 10 nearest entries.
4. **Verify.** A small gradient boosting model reads nine features per entry
   and returns the chance that it answers the same question. Below the
   threshold, it is a miss.
5. **Answer a miss.** BM25 and embeddings each rank the passages for the
   question joined with the earlier ones. Reciprocal rank fusion merges the two
   lists, and the LLM answers from the top five with citations. An answer of
   "not in the sources" is not cached.

The strongest features ask which rare words of one question the other
conversation never mentions. Without them, the verified hit rate on development
data falls from 64% to 17%. Without the similarities it falls to 60%.

## Results

Settings and thresholds were chosen on QReCC train with at most 2% errors of
each kind, then frozen and committed before the test data was scored.

**QReCC test, 2,000 conversations**

| Method | Repeats answered, frozen threshold | New questions answered wrongly | Repeats answered at 2.0% wrong | Repeats given another question's answer at 2.0% wrong |
|---|---:|---:|---:|---:|
| Question only, embedded | 0.0% | 1.9% | 0.0% | 2.3% |
| Whole conversation, embedded | 0.9% | 0.2% | 6.9% (5.8 to 8.0) | 10.1% |
| BM25 | 10.3% | 0.4% | 20.1% (18.3 to 22.0) | 5.8% |
| Rare-word overlap | 55.4% | 2.9% | 46.9% (44.8 to 49.0) | 0.7% |
| **Retrieve, then verify** | **66.6%** | **2.0%** | **66.6% (64.6 to 68.6)** | **0.8%** |

Brackets are 95% bootstrap intervals over conversations. The last two columns
give each baseline the threshold that suits it best on the test data itself.
The verifier's lead over rare words is 17 to 22 points.

**TREC CAsT 2020 to 2022, 69 conversations.** Here the verifier does not beat
rare words: 68.1% (56.5 to 78.3) against 73.9% (63.8 to 84.1) at 1.4% wrong
answers. The difference is within noise.

Exact match scores zero by design: only follow-ups whose wording differs from
their standalone form are tested.

A review of the 40 false hits found a handful that look like the same question
with a missing label. Most are real errors, often vague turns such as "anything else?".

### Finding passages for a follow-up

1,531 questions from held-out QReCC conversations, each with an answer span
marked by a person in QuAC. The corpus is every
Wikipedia section in QuAC: 7,843 sections, cut into 40,344 passages of about 100
words. 1,435 of the sections hold a test answer. Searching all of Wikipedia
would be harder. The retriever was chosen on 1,000 other questions.

| Search text | BM25 | Embeddings | Both, fused |
|---|---:|---:|---:|
| Current question only | 14.8% | 13.3% | 17.5% |
| With the last question | 34.4% | 34.3% | 39.2% |
| With the last 3 questions | 59.3% | 59.8% | 65.5% |
| **With up to 20 questions** | 78.1% | 78.8% | **84.2% (82.3 to 85.9)** |
| Standalone rewrite by a person | 73.6% | 73.1% | 79.2% |

Share of questions with a right passage in the top five. Fusion adds 5.4
points (3.6 to 7.2) over embeddings alone. The right passage is first in 36% of
cases. Each QuAC conversation stays on one section of one
article, so earlier questions help more here than in a chat that changes topic.

### What it saves depends on the traffic

The hit rate above is a share of *repeats*. How many LLM calls that saves
depends on how often real users repeat each other, which these datasets cannot
tell. Computed from the test rates:

| Share of traffic that repeats | LLM calls avoided | Hits that are correct |
|---:|---:|---:|
| 5% | 5% | 63% |
| 10% | 9% | 78% |
| 30% | 22% | 92% |

At 5%, more than a third of cache hits would be wrong. Measure the repeat share
before turning a cache like this on.

### Speed

With 10,000 entries on a 4-core cloud CPU, a lookup takes 3.7 ms at the median
and 4.3 ms at p95, plus 1.8 ms to embed the question with the local model.
Nearly all of the lookup is the verifier; the vector scan takes 0.2 ms.

## What decided the design

The project started as an embedding cache. Two measurements changed that:

- **Similarity cannot decide.** "When did Charlie Parker die?" and "How old was
  Charlie Parker at death?" score higher than most true repeats.
- **Words carry most of the signal.** One word-overlap score answers 47% of
  repeats, and embeddings add the step from there to 67%.

The price of the verifier is labeled training pairs. It only knows the kinds of
repeats it was trained on, which is why rewordings fail. Where more than about
10% wrong answers are acceptable, the word score does as well without training.

## Two mistakes that changed the project

**The evaluation leaked.** In the first version, the cache also held turns that
came *after* the new
question. Their history quoted it, so the "new" question was already in the
cache. Reading the highest-scoring false hits exposed it: one entry contained
the query word for word. Conversations are now cached only up to the new
question, and a test checks that it never appears in the cache. The full list
of changes is in [docs/protocol.md](docs/protocol.md).

**The cache missed the easiest repeats.** Every offline number looked fine, yet
asking the running service the same question twice missed. The verifier had
never seen a question paired with itself and accepted 0 of 1,026. The exact step
now answers all of them. No test question has a word-for-word match, so the
results above are the same with and without it.

## Run it

Python 3.12 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[local,serve,dev]'
./scripts/get_data.sh                  # public data and the local model, about 250 MB
python -m evaluation.demo              # the conversation above, no key needed
pytest
```

Run the service. It needs a free Gemini key in `.env` (see `.env.example`):

```bash
python -m evaluation.build_service     # trains the verifier, indexes the passages
docker build -t semantic-cache .
docker run --env-file .env -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" semantic-cache
curl localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id": "ana", "message": "Who was Nikola Tesla?"}'
```

The reply holds the answer, its source passages and whether it came from the
cache. `/stats` counts hits and misses.

Reproduce every number:

```bash
python -m evaluation.run develop       # results/minilm-frozen.json
python -m evaluation.run test          # results/minilm-test.json
python -m evaluation.extras            # results/extras.json: rewordings, traffic, speed
python -m evaluation.exact             # results/exact.json
python -m evaluation.retrieval develop # results/retrieval-frozen.json
python -m evaluation.retrieval test    # results/retrieval-test.json
python -m evaluation.plot              # docs/tradeoff.png
```

## More

- [docs/design.md](docs/design.md): vector store, eviction, scaling to millions
  of entries, and a proposal for caching agent steps.
- Data: [QReCC](https://github.com/apple/ml-qrecc),
  [QuAC](https://quac.ai),
  [TREC CAsT](https://github.com/daltonj/treccastweb) and
  [Medical Question Pairs](https://github.com/curai/medical-question-pair-dataset).
  None of it is stored in this repository.
- The problem comes from a data science take-home by DSRS at the University of
  Illinois. This repository is a later personal project, not a submission.
