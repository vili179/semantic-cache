# Semantic cache for multi-turn RAG

A chatbot can save an LLM call when somebody has already asked the same
question. In a conversation that is hard to tell: "What about wheat?" means
nothing without the turns before it. This project measures how to recognize
repeated follow-ups, for teams that want to reuse answers and need to know how
often a reused answer is wrong.

**On 2,000 held-out conversations, the cache answered 67% of repeated questions
while giving a wrong answer to 2% of new ones. At the same 2%, comparing rare
words answered 47%, and embedding the conversation with a similarity threshold,
a common design, answered 7%.**

![Correct hits against false hits. At 2% false hits, retrieve then verify reaches 67% of repeats, rare words alone 47%, embedding similarity 7%. Above 11% false hits, rare words alone does better than the verifier.](docs/tradeoff.png)

`python -m evaluation.demo` replays this without an API key:

```
ana: What is the impact of climate change on corn yields in the US?     model
ana: What about wheat?                                                  model
ben: How do interest rates affect the price of gold?                    model
ben: What about wheat?                                                  model
cam: What is the impact of climate change on wheat yields in the US?    cache
dee: How does global warming affect the productivity of maize crops?    model
```

Ben types the same words as Ana but means something else, so the question
goes to the model. Cam gets Ana's answer about wheat. Dee rewords Ana's first
question, and the cache misses it.

**Free rewordings are the main limit.** The cache accepted none of 1,524
same-meaning question pairs written by doctors. It learned to match a follow-up
to its standalone form, and only that.

A question that the cache cannot answer goes to retrieval. BM25 and embeddings
together put a right passage in the top five for 84% of follow-ups. The cache
and retrieval run as one HTTP service in Docker.

## How it works

1. **Exact step.** A conversation that repeats word for word is found by its
   text.
2. **Key.** The embedding of the current question is averaged with those of
   earlier questions in the session. Those were embedded when they were asked,
   so a lookup needs one new embedding.
3. **Retrieve.** A cosine scan over all entries returns the 10 nearest.
4. **Verify.** A small gradient boosting model reads nine features per entry and
   estimates the chance that it answers the same question. Below the threshold,
   the lookup is a miss.
5. **Answer a miss.** BM25 and embeddings each rank the passages for the current
   and earlier questions. Reciprocal rank fusion merges the two lists, and the
   LLM answers from the top five with citations.

## Results

### Reusing answers

Every threshold was chosen on QReCC train, with at most 2% errors of each kind.
For the embedding methods and the verifier, it was committed before the test
data was scored. The two word baselines were added after that first test run.

| Method | Repeats answered at 2.0% wrong | Repeats given another question's answer | Repeats answered, frozen threshold | New questions answered wrongly, frozen threshold |
|---|---:|---:|---:|---:|
| Current question, embedded | 0.0% | 2.3% | 0.0% | 1.9% |
| Whole conversation, embedded | 6.9% (5.8 to 8.0) | 10.1% | 0.9% | 0.2% |
| BM25 | 20.1% (18.3 to 22.0) | 5.8% | 10.3% | 0.4% |
| Rare-word overlap | 46.9% (44.8 to 49.0) | 0.7% | 55.4% | 2.9% |
| **Retrieve, then verify** | **66.6% (64.6 to 68.6)** | **0.8%** | **66.6%** | **2.0%** |

QReCC test, 2,000 conversations, one repeated and one new question from each.
Brackets are 95% bootstrap intervals over conversations. The first two columns
compare all methods at the same share of wrong answers. For that, each baseline
gets a threshold picked on the test data itself, which favors the baselines. The
verifier still leads rare words by 17 to 22 points.

- **On a second source, the verifier does not win.** On 69 TREC CAsT
  conversations it answered 68.1% (56.5 to 78.3) of repeats and rare words 73.9%
  (63.8 to 84.1), both at 1.4% wrong. The difference is within noise.
- **A larger embedding model does not help here.** Gemini's embeddings were tested
  on 242 conversations, the most its free quota covered. The verifier answered
  54.6% (48.4 to 60.3) of repeats with them and 68.2% (62.0 to 74.0) with MiniLM,
  the small local model used everywhere else. Both gave
  under 2% wrong answers. With Gemini, the lead over rare words is within noise (4
  points behind to 11 ahead). Shortening its vectors gave anything from 42% to 66%,
  in no order, so 242 conversations are too few to pick a length.
- **The repeats favor word matching.** They are follow-ups paired with standalone
  versions that people wrote, and those reuse the rare words of the
  conversation.
- **Some errors may be missing labels.** An AI-assisted review of the 40 false
  hits found a handful that look like the same question. Most are real errors,
  often on vague turns such as "anything else?".

### Finding passages for a follow-up

| Search text | BM25 | Embeddings | Both, fused |
|---|---:|---:|---:|
| Current question only | 14.8% | 13.3% | 17.5% |
| With the last question | 34.4% | 34.3% | 39.2% |
| With the last 3 questions | 59.3% | 59.8% | 65.5% |
| **With up to 20 questions** | 78.1% | 78.8% | **84.2% (82.3 to 85.9)** |
| Standalone rewrite by a person | 73.6% | 73.1% | 79.2% |

Share of 1,531 held-out questions with a right passage in the top five. The
retriever was chosen on 1,000 other questions. Most of the gain comes from the
earlier questions. Fusion adds 5.4 points (3.6 to 7.2) over embeddings alone.

The corpus is every Wikipedia section in QuAC: 7,843 sections, cut into 40,344
passages of about 100 words. Searching all of Wikipedia would be harder. Each
QuAC conversation also stays on one section, so earlier questions help more here
than in a chat that changes topic.

### Answering from the passages

`gemini-3.5-flash-lite` answered the first 100 of those held-out questions twice:
once with the five passages, once from the conversation alone.

| | With passages | Without |
|---|---:|---:|
| Share of the reference answer's words | 44.6% | 28.7% |

The passages add 15.9 points (8.6 to 23.7). The reference comes from the same
article as the passages, so this score favors answers that stay close to it.

- **It declines often.** The model said the sources lack the answer 26 times. In
  21 of those, a right passage was in front of it.
- **When it answers, it stays with the sources.** The passages support 71 of the
  other 74 answers (96%, interval 91 to 100), and 54 agree with the reference
  (73%, 64 to 82). Many of the rest answer an open question with a different fact.
  Claude, an AI model, made these judgments by reading each answer.

### What it saves depends on the traffic

67% is a share of *repeats*. How many LLM calls that saves depends on how often
users repeat each other, which these datasets cannot tell. Computed from the
test rates:

| Share of traffic that repeats | LLM calls avoided | Hits that are correct |
|---:|---:|---:|
| 5% | 5% | 63% |
| 10% | 9% | 78% |
| 30% | 22% | 92% |

At 5%, more than a third of cache hits would be wrong. Measure the repeat share
before turning on a cache like this.

### Speed

With 10,000 entries on a 4-core cloud CPU, a lookup takes 3.7 ms at the median
and 4.3 ms at p95, plus 1.8 ms to embed the question with the local model.
Scanning 10,000 vectors takes 0.2 ms of that. Most of the rest is the verifier.

## The main trade-off

The project started as an embedding cache with a threshold. Embeddings turned
out to be good at finding the right entry and bad at deciding whether to trust
it: "When did Charlie Parker die?" and "How old was Charlie Parker at death?"
score higher than almost every true repeat.

So a trained verifier decides, and words carry most of its signal. On
development data it answers 60% of repeats from word features alone, 17% from
similarities alone and 64% from both.

The price is labeled training pairs, and a verifier that knows only the kinds of
repeats it was trained on. Where more than about 10% wrong answers are
acceptable, comparing rare words does as well and needs no training.

## Two mistakes

**The evaluation leaked.** In the first version, the cache also held turns that
came *after* the new question. Their history quoted it, so the "new" question
was already in the cache. Reading the highest-scoring false hits exposed it: one
entry contained the query word for word. Conversations are now cached only up to
the new question, and a test checks that it never appears in the cache.

**The cache missed the easiest repeats.** The offline numbers looked fine, yet
asking the running service the same question twice missed. The verifier had never
seen a question paired with itself, and found the right entry for 0 of 1,026
such repeats. The exact step now finds all of them. No test question has a
word-for-word match, so the results above are the same with and without it.

All changes to the evaluation are listed in [docs/protocol.md](docs/protocol.md).

## Run it

Python 3.12 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[local,serve,dev]'
./scripts/get_data.sh                  # public data and the local model, about 250 MB
python -m evaluation.demo              # the conversation above, no key needed
pytest
```

The service needs a free Gemini key in `.env` (see `.env.example`):

```bash
python -m evaluation.build_service     # trains the verifier, indexes the passages
docker build -t semantic-cache .
docker run --env-file .env -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" semantic-cache
```

Then, in another terminal:

```bash
curl localhost:8000/chat -H 'content-type: application/json' \
  -d '{"session_id": "ana", "message": "Who was Nikola Tesla?"}'
```

The reply holds the answer, its source passages and whether it came from the
cache. `/stats` counts hits and misses.

Reproduce the numbers:

```bash
python -m evaluation.run develop       # results/minilm-frozen.json
python -m evaluation.run test          # results/minilm-test.json
python -m evaluation.run develop --development-size 242
python -m evaluation.run test --development-size 242 --test-size 242
python -m evaluation.extras            # results/extras.json: rewordings, traffic, speed
python -m evaluation.build_service     # artifacts/, which the next command reads
python -m evaluation.exact             # results/exact.json
python -m evaluation.retrieval develop # results/retrieval-frozen.json
python -m evaluation.retrieval test    # results/retrieval-test.json
python -m evaluation.answers grade     # results/answers.json, needs the generated answers
python -m evaluation.plot              # docs/tradeoff.png
```

## More

- [docs/design.md](docs/design.md): vector store, eviction, the service, scaling
  to millions of entries, and a proposal for caching agent steps.
- [docs/protocol.md](docs/protocol.md): the evaluation plan, written before the
  first score, and every later change with its reason.
- Data: [QReCC](https://github.com/apple/ml-qrecc), [QuAC](https://quac.ai),
  [TREC CAsT](https://github.com/daltonj/treccastweb) and
  [Medical Question Pairs](https://github.com/curai/medical-question-pair-dataset).
  None of it is stored in this repository.
- The problem comes from a data science take-home by DSRS at the University of
  Illinois. This repository is a later personal project, not a submission.
