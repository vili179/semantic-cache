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

## Success criteria

1. On QReCC test, the best context method beats both baselines in correct hit
   rate, and the interval of the paired difference excludes zero.
2. At the frozen threshold, its false hit rate on QReCC test is at most 4%.
3. The result also holds for a Gemini embedding model, not only a local one.

The finding is reported in the README whether or not they hold.

## Changes after the first run

Changes 1 to 8 were made after seeing development data only.

1. **Opening questions use the rewrite.** In the QuAC part of QReCC, the
   annotator saw the topic on screen, so a conversation can open with "Where
   was he born?" and never name the person. No cache could resolve that. The
   first question of each conversation now uses its standalone rewrite, as a
   chatbot user would have to name the topic. Later questions stay raw.
2. **Turns whose raw question mentions "this article" are dropped**, for the
   same reason as rewrites that mention it.
3. **A sixth method is added: retrieve, then verify.** On development data,
   every similarity threshold strict enough for the 2% budget rejected almost
   all repeats, although the nearest entry was often the right one. Similarity
   finds the entry but cannot decide whether to trust it. The added method
   takes the nearest entries and lets a small classifier decide. It is fitted
   on QReCC train conversations that are separate from the ones used to pick
   thresholds.
4. **The cache stops before the new question.** Later turns of a conversation
   carry the new question in their history, so caching them would describe a
   log that cannot exist: the question asked, yet never answered. Each
   conversation is now cached up to the turn before its new question. This
   removes some hard entries, and also some unfair ones.
5. **Verifier settings are chosen on development data**: which similarity
   features to keep, and logistic regression or gradient boosting.
6. **History is the average of the earlier question vectors**, instead of one
   embedding of the joined questions. The verified hit rate at the 2% budget
   was 69% instead of 72%, but a lookup needs one new embedding, not two.
7. **Thresholds come from out-of-fold scores.** The verifier is trained in five
   folds of conversations, and each lookup is scored by the model that never
   saw its conversation. This replaces the separate split for thresholds, so
   the small Gemini sample goes further. The final verifier is then fitted on
   all development conversations.
8. **Method 5, machine rewrites, was not run.** Only CAsT ships them, so there
   was no development data on which to choose its threshold.
9. **Two word-only baselines were added after the first test results**, because
   a reviewer asked whether plain word overlap would do as well. Their settings
   and thresholds were chosen on development data, and each was scored on the
   test data once. The verifier was not changed.
10. **A comparison at equal false hits was added** at the same time. The frozen
   thresholds leave the similarity baselines at a lower false hit rate than the
   verifier, which makes them look worse than they are.
11. **The cache looks for a word-for-word repeat first.** Running the service
   showed that asking the same question twice missed. The verifier had only
   learned to match a follow-up to its standalone form, so it rejected a
   question paired with itself. The conversation is now compared as text before
   any embedding. No test lookup has a word-for-word match, so no reported number
   changes (`results/exact.json`).
12. **The Gemini run uses 242 conversations on each side.** The free quota
   allowed 4,000 embeddings in four days, and 242 is the largest equal size that
   they cover. MiniLM is run again on the same 242 and 242, so that the two
   models are compared on the same data and the same amount of training.
   Written before either small run was scored.

# Retrieval protocol

Written on December 28, 2026, before any retrieval score was computed.

**Question.** On a cache miss, which retriever finds a passage that contains
the answer to a follow-up question?

- **Corpus.** Every distinct Wikipedia section in QuAC (about 7,800), split into
  passages of about 100 words with one sentence of overlap.
- **Queries.** QReCC turns that link to exactly one QuAC dialogue by their first
  three questions, and that QuAC marks as answerable. Turns from QReCC train
  are for choosing, turns from QReCC test for reporting. One turn is drawn per
  conversation, and it is never the first.
- **Hit.** A returned passage comes from the right section and overlaps the
  answer span that the annotator marked.
- **Retrievers.** BM25, MiniLM embeddings, and both fused by reciprocal rank.
- **Query text.** The question alone, or joined with the last 1, 3 or 20
  questions. The human rewrite is reported as a reference, since a live system
  does not have it.
- **Metrics.** Recall at 5 decides on development data. Recall at 1 and 5 and
  the mean reciprocal rank at 10 are reported on test, with 95% bootstrap
  intervals.

# Answer protocol

Written on December 28, 2026, before any answer was generated.

**Question.** Do retrieved passages make the answers to follow-ups better?

- **Sample.** The first 100 of the held-out retrieval questions. Nothing is
  tuned on them.
- **Two answers each,** from `gemini-3.5-flash-lite` at temperature 0: one with
  the five retrieved passages, one from the conversation alone.
- **Score.** The share of the reference answer's words that the answer
  contains, leaving out the 100 most common words. The paired difference gets a
  95% bootstrap interval over questions.
- **Support.** Claude reads every answer given with passages and marks whether
  the passages support it and whether it agrees with the reference. The share
  and its interval are reported as an AI judgment, not a human one.
- **Also reported.** How often the model says that the sources lack the answer,
  split by whether the right passage was among the five, and failed calls.

The reference is a span of the article that the passages come from, so this
score favors answers that stay close to the source.
