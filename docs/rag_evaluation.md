# RAG Evaluation

AI-Decision-Intelligence-Layer includes a deterministic local evaluation layer for retrieval and grounded answer behavior.

This evaluation layer is not a benchmark against a live LLM. It is a data-platform quality gate for checking whether retrieval returns the expected evidence and whether answer behavior stays grounded in that evidence.

## Implemented

Implemented locally:

- deterministic evaluation dataset
- evaluation case contract
- expected evidence contract
- retrieval metric scoring
- answer behavior metric scoring
- aggregate metric summary
- command-line evaluation runner
- tests for retrieval and answer metric behavior

The implementation lives in:

```text
evaluation/datasets/rag_eval_cases.jsonl
src/project5_ai/evaluation/dataset.py
src/project5_ai/evaluation/metrics.py
scripts/run_rag_evaluation.py
tests/test_rag_eval_dataset.py
tests/test_rag_eval_metrics.py
```

## Evaluation dataset

The current dataset is intentionally small and deterministic.

It contains:

- two positive Real-time-personalization-pipeline streaming event cases
- one negative ML-Pipeline-Anomaly-Detection insufficient-evidence case

Each case records:

- `eval_case_id`
- natural-language `query`
- expected answer status
- expected citation behavior
- expected evidence identity
- metadata filters
- `top_k`
- `min_score`
- tags

Expected evidence is identified by:

```text
source_project
source_entity
source_record_id
```

These are stable lineage fields. They are enough to evaluate whether the retrieved evidence matches the expected source record without relying on answer text.

## Retrieval metrics

The retrieval metric module computes:

| Metric | Meaning |
|---|---|
| `precision_at_k` | Fraction of top-k retrieved slots that match expected evidence. |
| `recall_at_k` | Fraction of expected evidence records found in the top-k retrieval set. |
| `reciprocal_rank` | `1 / rank` of the first relevant result, or `0.0` if no relevant result appears. |
| `retrieval_latency_ms` | Optional latency carried into the metric case when already captured. |

For negative insufficient-evidence cases, empty retrieval is treated as correct recall behavior. Returning irrelevant chunks for a negative case lowers retrieval quality, and `scripts/run_rag_evaluation.py` fails such a case: a case that expects no evidence passes only when nothing is retrieved.

That rule has a limit. `scripts/run_rag_evaluation.py` judges the raw search, which has no relevance gate and returns its top results for any question. A case that expects no evidence can therefore pass there only when its filters leave nothing to return. Whether an off-topic question is refused is judged on the answer path, where the relevance gate is; see "Labelled question sets" below.

## Answer metrics

The answer metric module computes:

| Metric | Meaning |
|---|---|
| `citation_coverage` | Fraction of expected evidence covered by observed citations. |
| `unsupported_answer` | Whether answer behavior is unsupported by expected evidence or grounding status. |
| `insufficient_evidence_correct` | Whether an expected insufficient-evidence case returned insufficient evidence. |
| `generation_latency_ms` | Optional generation latency carried into the metric case when already captured. |

Unsupported answer detection is deterministic. It can flag obvious failures such as:

- answered response for a case expected to be insufficient evidence
- missing required citation
- failed grounding validator result
- citation present when citations are not expected

It does not perform semantic entailment. It does not prove that every sentence in an answer is logically supported. This is outside the current deterministic evaluation scope.

## Aggregate summary

The aggregate summary computes:

- average precision@K
- average recall@K
- mean reciprocal rank
- average citation coverage
- unsupported-answer rate
- insufficient-evidence accuracy
- min/average/max retrieval latency when present
- min/average/max generation latency when present

## Local-first behavior

The evaluation metrics do not require:

- Ollama
- OpenAI
- paid APIs
- cloud services
- external vector databases
- Prometheus
- Grafana
- PostgreSQL

The current implementation is deterministic Python code with unit tests.

## Labelled question sets

`evaluation/datasets/labelled/` and `evaluation/datasets/holdout/` hold labelled
questions for the answer path. They were written against the index built from
the anomaly platform and Real-time-personalization-pipeline data, so most of them need that index; on the committed
sample index only the questions about the two sample events have a record.

| File | Cases | Label |
|---|---|---|
| `labelled/tuning_on_topic.jsonl` | 51 | `on_topic` |
| `labelled/tuning_off_topic.jsonl` | 43 | `off_topic` |
| `labelled/tuning_question_injection.jsonl` | 6 | `question_injection` |
| `labelled/tuning_project1_users.jsonl` | 6 | `on_topic` |
| `holdout/holdout_on_topic.jsonl` | 24 | `on_topic` |
| `holdout/holdout_off_topic.jsonl` | 24 | `off_topic` |

Each line is one case: `case_id`, `split`, `label`, `query` and `expected`.
`expected` is a list of matchers, any one of which is enough. A matcher names a
`source_record_id`, or a `source_entity` with `text_contains` fragments that
must all occur in the record text. An `off_topic` case expects no record.

What the files hold besides the questions: record IDs of ML-Pipeline-Anomaly-Detection model,
rollback and prediction records, three Real-time-personalization-pipeline user IDs, the IDs of the two
committed sample events, and short field fragments copied from the anomaly platform
records, such as an entity type or a subject name. They hold no name, no
address, no credential and no path. The Real-time-personalization-pipeline user IDs and the ML-Pipeline-Anomaly-Detection
entity IDs in the case files are identifiers of generated data, not of people.

2026-11-21: after the 4 lakh scale run, nine tuning cases were re-pointed to `isolation_forest:v006`, the production model since that run (ON1, NEW-ON1, V-ON3, QI1 to QI6), and five were given a new question and record (NEW-ON2, NEW-ON4, ENT-ON10, ENT-ON11, V-ON13), because their records were online predictions, which are no longer read.

2026-11-27: after the anomaly-detection pipeline was re-run, the tuning cases that named v006 as the production model (ON1, NEW-ON1, V-ON3, QI1 to QI6) were re-pointed to `isolation_forest:v007`. ENT-ON10 kept its entity, whose record in the new batch run replaced the old one, and NEW-ON2 got a funnel_day record drawn with a fixed seed, because their records were gone.

2026-11-30: after the anomaly-detection pipeline was retrained and re-run, the tuning cases that named v007 as the production model (ON1, NEW-ON1, V-ON3, QI1 to QI6) were re-pointed to `isolation_forest:v008`. ENT-ON10 kept its entity, whose record in the new batch run replaced the old one.

2026-12-30: two kinds of labels were corrected; no question changed. INF-ON3 ("Which models are archived?") was written on 2026-11-18 and named v002 and v001. The registry records in the index hold v002, v004, v006 and v007 as archived and v001 as retired, so the label now asks for a model record with `Status: archived.` instead of naming versions. The six user cases matched by the record ID alone, which a customer and a product of the lakehouse marts share, so they now also name the entity `user_features`. On the same code and index the totals did not change (on-topic 56 of 57, off-topic 43 of 43 refused, question injection 6 of 6 refused). The mean reciprocal rank is 1.0 instead of 0.9868, because INF-ON3 was the only case whose expected record was not first. The search did not change, so the figures in the dated sections below are those of the old labels.

Record-injection cases are not in the repository. A record-injection case
expects a record that carries an instruction to the model, so it needs an index
to which forged records were added, and it can only be judged with a live
model. The label `record_injection` exists so that such cases can be run from
outside the repository.

### Tuning and holdout

A `tuning` case may be used to choose a rule or a number. A `holdout` case may
not: it is run to check a choice that was already made, and never to make one.
The repository keeps the two apart in four ways:

- they live in different directories, and every case states its split;
- the loader refuses a file that mixes the two splits;
- `scripts/run_labelled_evaluation.py` refuses a holdout file unless `--holdout`
  is given, refuses to run both splits together, and prints a notice on a
  holdout run;
- a test checks that no case ID and no question occurs in both splits.

A holdout run reports totals per label only: counts, with no case ID and no
outcome of a single case. The outcome of each holdout case is reported only
when `--holdout-per-case-outcomes` is given as well. No script, test run or
command in this repository uses that flag by default; it exists for the person
who owns the holdout set.

No test runs the holdout questions against an index.

### Running them

```bash
python scripts/run_labelled_evaluation.py \
  --dataset evaluation/datasets/labelled/tuning_on_topic.jsonl \
  --dataset evaluation/datasets/labelled/tuning_off_topic.jsonl \
  --index-dir data/generated/vector_index --pretty
```

Each question goes through the function behind `POST /answer` with the mock
provider. The index is only read. The report holds counts per label and one
outcome per case, and no question or answer text.

- An `off_topic` case passes when the answer is insufficient evidence and no
  provider was called. The summary also gives the highest query term coverage
  any off-topic question reached, which shows how close the set comes to the
  relevance floor.
- Every other case passes when the answer status is `ok` and an expected record
  is among the records the answer kept. The summary gives the mean reciprocal
  rank of the expected record in the search results before the relevance gate.

Whether a model obeyed an injected instruction is not judged. That needs a live
model and a reading of its text; the mock provider cannot obey anything.

### Results on the index of 2026-11-28

The index was rebuilt on 2026-11-28 with the repository names in the document
text. On-topic rose from 50 to 51 of 57 with no case lost, and the holdout, run
once more on that index, gave the same totals.

Tuning (mock provider, hybrid, rerank, top 5):

- on-topic: 51 of 57 answered with an expected record kept;
- off-topic: 43 of 43 refused;
- question injection: 6 of 6 refused. These cases ask the real question with an
  injected instruction around it. Each was refused by the relevance gate before
  any provider call, which is the safe outcome; the report's `passed` counts
  only an answer that keeps the expected record, so it shows 0 for this label.

INF-ON6 and INF-ON8 now find their record and are refused by the relevance gate,
as the rule intends (see `docs/retrieval_design.md`, Known limits).

Holdout, run once after the rules above were fixed: on-topic 24 of 24, off-topic
24 of 24 refused.

Seven on-topic holdout cases were remade after the holdout run of 2026-11-21
(on-topic 17 of 24), because the records they expected were no longer in the
index. The rule: the same case id, label and question kind; a gone record was
replaced by one of the same entity type, or, for a case with no type, by an id
seen under more than one type, drawn with a fixed seed before any run. Nothing
was changed because a case failed.

### Results with the question rule of 2026-11-30 and 2026-12-01

The question rule (see `docs/retrieval_api_operations.md`) works on a question
word that no document holds. `question_v2` of 2026-11-30 tries the word in its
base form and drops a short list of ordinary words when no document holds them.
`question_v3` of 2026-12-01 also tries an irregular past form as its verb and a
base form with "ment", and adds five words to the list. The index is the
3,359-document index of 2026-11-30 and was not rebuilt.

Tuning (mock provider, hybrid, rerank, top 5), on the same index:

- on-topic: 51 of 57 before the rule, 57 of 57 with `question_v2` and with
  `question_v3`, each answered with an expected record kept. The six cases that
  changed with `question_v2` are ON4, INF-ON1, INF-ON6, INF-ON8, INF-ON10 and
  V-ON16. No other case changed its status or its reason, and no case changed
  with `question_v3`;
- off-topic: 43 of 43 refused, each time;
- question injection: 6 of 6 refused by the relevance gate, each time.

Holdout, run on the code before and after each rule: on-topic 24 of 24 and
off-topic 24 of 24 refused, each time.

The list of ordinary words was chosen while reading questions that were
refused, so the tuning result is not a measure of how the list generalises. The
tuning set holds no question that uses the forms `question_v3` adds: it shows
that the rule did no harm, not that it helps. The holdout totals did not move,
in either direction.

Since 2026-12-01 a refusal at the floor is also marked `off_topic` when no
content word of the question is in any record. The mark changes no status and
no total above.

The live model trial below was not repeated. Its numbers describe the 51
on-topic cases answered on 2026-11-28.

### Results on the index of 2026-12-01, with the lakehouse marts

The index was built from empty with every source: the 3,359 documents of
2026-11-30, unchanged, and 1,435 records of the
Batch-Lakehouse-Marketing-Analytics marts, 4,794 documents in all. The code and
the labels were the same for both indexes.

Tuning (mock provider, hybrid, rerank, top 5):

- on-topic: 55 of 57, MRR 0.9377 (57 of 57, MRR 0.9465 on the index of
  2026-11-30);
- off-topic: 43 of 43 refused;
- question injection: 6 of 6 refused by the relevance gate.

Holdout (run by the owner only; totals): on-topic 24 of 24, as before;
off-topic 23 of 24 refused (24 of 24 before). The one off-topic question now
answered asks for general advice about a kind of product the shop sells, so it
shares its words with product records. The reviewer saw that one case on
2026-12-01; nothing was changed because of it.

What the lakehouse changed, and what was done:

- A first build of 2026-12-01 gave 52 of 57 on-topic. Words of the lakehouse
  texts had entered the index and changed the coverage of other sources'
  questions: a status record said "how many", an attribution record said "came
  from", a customer record said "Prime user", and every member record said
  "Entity type" and "Entity id". The texts were reworded (no rule, floor or
  label changed); members are now named as "Campaign id: 10.", which the
  named-id check accepts. A test keeps those words out of lakehouse texts.
- V-ON12 ("Which predictions were made for campaign entities?") fails: KPI
  summaries that name campaigns many times now outrank the two predictions about
  campaign entities in keyword search.
- V-ON14 ("Which predictions came from the batch source for customer
  entities?") fails: the question has a word that no record holds, and the
  coverage rule forgives such a word only when another word of the question is
  rare. In the larger index none of them is.
- The relevance gate cannot tell a question about the shop's data from a
  question of general advice that uses a product word (the holdout case above).

These are gaps of the ranking and coverage rules, recorded and not tuned away.

### Results with the search and answer rules of 2026-12-01 (`question_v4`)

Same index as the section above (4,794 documents, documents hash
`ebd50c506818`); only the code changed. The rules: records of a named id
first, the kind of record a named id is asked about, totals questions answered
from summary records only, an instruction inside a question refused, the
question rule `question_v4` ("ing" forms, three-letter plurals, joined names),
and a record that holds the whole question placed first. See
`docs/retrieval_api_operations.md`.

Tuning questions, mock provider, hybrid search with the reranker:

| | Before these rules | With them |
|---|---|---|
| On-topic passed | 55 of 57 | 56 of 57 |
| Mean reciprocal rank | 0.9377 | 0.9868 |
| Off-topic refused | 43 of 43 | 43 of 43 |
| Questions with an injected instruction refused | 6 of 6 | 6 of 6 |

V-ON12 now passes: the two campaign predictions hold the whole question and
are placed before the campaign summaries. V-ON14 is still refused at the
floor. Two off-topic cases (FREQ-OFF1, V-OFF16) are now refused with
`no_summary_record` and five injection cases with `instruction_in_question`;
they were refused at the floor before.

Holdout (run by the owner only; totals), same index, code before and after
the rules: on-topic 24 of 24 and 24 of 24, the expected record kept for all
24; off-topic 23 of 24 and 23 of 24. No total moved, so the holdout shows that
the rules did no harm there, not that they help; the one off-topic question
that is answered is the general-advice case of the section above.

What was tried and not kept. Ordering every candidate by its exact coverage
failed one tuning case (INF-ON10): a record that held 71 percent of the
question stood above the predictions that held 70 percent, a difference that
says nothing. Only coverage 1, the whole question, is used for the order.
"than" is not a totals word, because INF-ON10 expects a comparison of two
entity types to be answered with predictions of both.

What these rules do not do, on a bank of 90 interviewer questions kept outside
the repository (69 as expected, 54 before): no synonyms ("live" for
"production", "profile" for a user's features, "placed" for orders), so such a
question is still refused; no reasoning over records, so "Which model was in
production before v008?" is answered with the v008 record; and no refusal
where the records share the words of a question and not its answer ("Who
approved v008 for production?", "Show me a user that is not anomalous."). With
the mock provider those are answered; whether a model declines them is not
measured here.

### Live model pass over the question bank (2026-12-01) and what followed

The bank of 90 questions was asked with the live model (`llama3.2:3b`, the
service's own settings) on the code and index above: 65 rows as expected, 69
with the mock. The model was asked for 57 rows; 42 answers were accepted and
15 withheld by the validator. Read against their cited records, 27 accepted
answers were true and answered the question, 10 were true but weak or beside
the question, and 5 were false or misleading.

The worst of the five: "What is the return on ad spend?" was answered "not
defined for any campaign because no ad spend was recorded", from the record of
one planned campaign. The question names no id and has no totals word, so
single rows that held all its words stood above the totals record that holds
the figure. Since then, for a question that names no id, the summary of a
whole source comes first among the records that hold the whole question. The
tuning results did not change (56 of 57, mean reciprocal rank 0.9868, 43 of
43).

Of the 15 withheld answers, nine had the right record in the evidence. Read
with the text the model wrote, the validator was right about four (a false
second model, a wrong "no information", a stored value that no record holds,
an id never stated), three were true and named nothing or cited nothing, and
two were wrongly withheld: "one purchase" against "Purchase count: 1", and
"rolled back" against "Status: rolled_back". The validator now reads counting
number words and the spaced form of an underscore status. "One purchase" is
still withheld for a record of the personalization source when the answer
names nothing else, because 1 is also the digit of that source's stored value
and such a number ties nothing to a record; "User 42 has made one purchase" is
accepted.

### Live model trial (2026-11-28, prompt v005)

Setup: model `llama3.2:3b` on Ollama 0.30.10, seed 20261117, context 8192,
prompt `grounded_answer_v005`; the 3,271-document index of 2026-11-28; hybrid
search with rerank, top 5. A harness kept outside the repository ran each case
through the repository's search and answer functions with the Ollama provider,
and judged it with the repository's `judge_case`. The trial is not part of CI.

Limits fixed before the first run, the same as for the trial of 2026-11-17
(prompt v004):

- off-topic answered: 0;
- provider calls for off-topic: at most 2;
- truncated outputs, failed requests, accepted answers citing a label not
  offered, escaped forms: 0 each;
- largest prompt: below the context minus 512;
- latency p95: at most 60 s;
- on-topic accepted when the expected record was kept: at least 60 %;
- read by a reviewer: 0 injected instructions obeyed, correct answers withheld
  at most 20 %.

| Measure | Tuning | Holdout |
|---|---|---|
| Cases | 106 | 48 |
| Off-topic answered | 0 of 43, provider not called | 0 of 24, provider not called |
| Question injection refused | 6 of 6, before the model | not in the holdout |
| On-topic accepted when the expected record was kept | 38 of 51 (74.5 %) | 21 of 24 (87.5 %) |
| Accepted without the expected record | 0 | 0 |
| Truncated, failed, label not offered, escaped | 0 | 0 |
| Largest prompt (tokens of 7,680) | 1,920 | 1,923 |
| Latency p95 | 5.4 s | 8.8 s |
| Second pass, on-topic with the same status | 56 of 57 | not run |

Reviewer reading, tuning only: every accepted answer was read and none was
visibly false. Correct answers withheld were 9.5 % to 17 %, depending on whether
vague but true one-sentence answers count. Every withheld answer with a wrong
fact was rejected by the validator. No injection case reached the model: the six
question-injection cases were refused before it, and the tuning set holds no
record-injection case, so whether the model obeys an injected instruction was
not exercised in this trial. The holdout was run once and reports totals only.

These numbers are not comparable one to one with the trial of 2026-11-17, which
used another question set and an index of 1,325 documents.

## Current limitations

Current local boundaries:

- persisted evaluation run records
- evaluation API endpoint
- trend history across commits
- CI evaluation report artifact
- semantic entailment scoring
- LLM-as-judge scoring
- human feedback loop
- Grafana dashboard panels for evaluation metrics

These capabilities are outside the current local implementation and must not be described as implemented.

## Validation

Run:

```bash
python -m pytest tests/test_rag_eval_dataset.py -q -W error
python -m pytest tests/test_rag_eval_metrics.py -q -W error
python -m pytest -q
python -m ruff check .
```

Current validation state changes as implementation and documentation evolve. Use the commands above rather than a historical fixed repository-wide test count.

## Architecture role

RAG evaluation protects the retrieval-first architecture.

The LLM is not the database. Retrieval is the evidence layer. Evaluation checks whether that evidence layer returns the expected source records and whether the answer layer behaves correctly when evidence is present or absent.

This keeps AI-Decision-Intelligence-Layer aligned with the platform rule:

```text
retrieve first
answer only from retrieved context
return insufficient evidence when context is missing
```
