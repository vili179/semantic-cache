# Semantic cache for multi-turn chat

A chatbot that gets "What about wheat?" cannot look that question up in a
cache, because its meaning sits in the turns before it. This project measures
which cache key handles such follow-ups, for teams that want to reuse LLM
answers without serving wrong ones.

**On 2,000 held-out conversations, the cache answered 67% of repeated questions
and gave a wrong cached answer to 2.0% of new ones. The best similarity
threshold, tuned to the same error budget, answered 0.9%.**

![Correct hits against false hits for three methods. Retrieve then verify reaches 67% of repeats at 2% false hits. Both similarity methods stay below 20% even at 19% false hits.](docs/tradeoff.png)

It recognizes a follow-up and its standalone form. It does **not** recognize
free rewordings: it accepted none of 1,524 same-meaning pairs written by
doctors.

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

1. **Key.** The current question's embedding is averaged with those of earlier
   questions in the session. They were embedded when they were asked, so a
   lookup needs one new embedding.
2. **Retrieve.** An exact cosine scan returns the 10 nearest entries.
3. **Verify.** A small gradient boosting model reads nine features per entry
   and returns the chance that it answers the same question. Below the
   threshold, the question goes to the LLM.

The strongest features ask which rare words of one question the other
conversation never mentions. Without them, the verified hit rate on development
data falls from 64% to 17%. Without the similarities it falls to 60%.

## Results

Thresholds were chosen on QReCC train with at most 2% errors of each kind, then
frozen and committed before the test data was scored.

| Held-out data | Method | Repeats answered | New questions answered wrongly |
|---|---|---:|---:|
| QReCC test, 2,000 conversations | Question only | 0.0% | 1.9% |
| | Whole conversation in one embedding | 0.9% (0.5 to 1.3) | 0.2% |
| | **Retrieve, then verify** | **66.6% (64.6 to 68.6)** | **2.0% (1.4 to 2.6)** |
| TREC CAsT 2020 to 2022, 69 conversations | Whole conversation in one embedding | 0.0% | 0.0% |
| | **Retrieve, then verify** | **68.1% (56.5 to 78.3)** | **1.4% (0.0 to 4.3)** |

Brackets are 95% bootstrap intervals over conversations. The verified cache
also gave 0.8% of QReCC repeats the answer to a different question. Exact match
scores zero here by design: only follow-ups whose wording differs from their
standalone form are tested.

A review of the 40 false hits found a handful that look like the same question
with a missing label. Most are real errors, often vague turns such as "anything else?".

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

## The main trade-off

A verifier needs labeled pairs and only knows the kinds of repeats it was
trained on, which is why rewordings fail. A bare threshold needs no training.
The verifier won because no threshold was usable: at 5% false hits, the
best similarity key still answered only about 10% of repeats.

## A mistake that changed the evaluation

In the first version, the cache also held turns that came *after* the new
question. Their history quoted it, so the "new" question was already in the
cache. Reading the highest-scoring false hits exposed it: one entry contained
the query word for word. Conversations are now cached only up to the new
question, and a test checks that it never appears in the cache. The full list
of changes, all made before the test data was scored, is in
[docs/protocol.md](docs/protocol.md).

## Run it

Python 3.12 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[local,dev]'
./scripts/get_data.sh                  # public data and the local model, about 180 MB
python -m evaluation.demo              # the conversation above, no key needed
pytest
```

Reproduce every number:

```bash
python -m evaluation.run develop       # results/minilm-frozen.json
python -m evaluation.run test          # results/minilm-test.json
python -m evaluation.extras            # results/extras.json: rewordings, traffic, speed
python -m evaluation.plot              # docs/tradeoff.png
```

For Gemini, copy `.env.example` to `.env`, add a free key and run
`set -a; source .env; set +a`. Then `python -m evaluation.demo --live` answers
with a real model.

## More

- [docs/design.md](docs/design.md): vector store, eviction, scaling to millions
  of entries, and a proposal for caching agent steps.
- Data: [QReCC](https://github.com/apple/ml-qrecc),
  [TREC CAsT](https://github.com/daltonj/treccastweb) and
  [Medical Question Pairs](https://github.com/curai/medical-question-pair-dataset).
  None of it is stored in this repository.
- The problem comes from a data science take-home by DSRS at the University of
  Illinois. This repository is a later personal project, not a submission.
