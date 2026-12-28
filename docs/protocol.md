# Evaluation protocol

Written on December 28, 2026, before any similarity score was computed. Later
changes are listed at the bottom with their reason.

## Question

A follow-up such as "What about wheat?" means nothing alone. Which cache key
lets a multi-turn chatbot reuse an answer most often, while rarely returning
the answer to a different question?

## Data

| Role | Dataset | Labels used |
|---|---|---|
| Choose key settings and threshold | QReCC train, a sample of conversations | Human rewrite of each follow-up as a standalone question |
| Report | QReCC test, a sample of conversations | Same |
| Report, different source | TREC CAsT 2020, 2021 and 2022 | Same |
| Report, paraphrases in another domain | Medical Question Pairs | Doctors' same or different labels |

- A follow-up and its human rewrite ask for the same information, so they
  form a labeled repeat. Two different turns form a labeled non-repeat.
- QReCC stores rewritten questions in its `Context` field. A live chatbot sees
  the raw ones, so the history is rebuilt from the raw questions and answers.
- Turns are dropped when the rewrite still depends on an article ("this
  article"), or when another conversation has the same rewrite.
- Development conversations whose source page also appears in the test split
  are dropped.

## Task

Each conversation gives one *repeat* query and one *new* query.

- Repeat: the cache already holds the same question in the other form. If the
  query is a follow-up, the entry is the standalone rewrite, and vice versa.
- New: the cache does not hold the question. It does hold other turns of the
  same conversation, which are the hardest ones to tell apart.

All conversations share one cache. Half of them are cached as follow-ups with
their history and half as standalone questions.

## Methods

1. Exact match on the normalized current question.
2. Embedding of the current question only.
3. Embedding of recent turns joined with the current question. Settings: number
   of turns, and whether answers are included.
4. Weighted average of the question embedding and the history embedding.
5. Embedding of a standalone rewrite made by a model. CAsT ships machine
   rewrites, so this one can be tested there without an LLM call.

## Metrics

- Correct hit rate: repeat queries that get the right entry.
- False hit rate: new queries that get any entry.
- Wrong-entry rate: repeat queries that get another question's entry.
- Precision among hits at a stated share of repeats.

The first three do not depend on how many repeats are in the traffic. The
share of LLM calls saved does, so it is only given as a function of that share.

## Threshold

On development data, each method gets the threshold with the highest correct
hit rate whose false hit rate and wrong-entry rate are both at most 2%. It is
then frozen. Test data is not used to choose anything.

95% intervals come from 2,000 bootstrap samples of conversations, because the
two queries of one conversation are related.

## When this is worth a line on a resume

All four must hold:

1. On QReCC test, the best context method beats both baselines in correct hit
   rate, and the interval of the paired difference excludes zero.
2. At the frozen threshold, its false hit rate on QReCC test is at most 4%.
3. The result also holds for a Gemini embedding model, not only a local one.
4. The project shows a skill that the current resume projects do not.

If the first or second fails, the finding is still reported in the README and
the project stays off the resume.

## Changes after the first run

None yet.
