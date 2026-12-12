# RAGAS evaluation report (Phase 7)

Baseline: complete (18 eligible questions).

Variant `topn8-ctx3200`: complete (18 eligible questions).

**No improvement was demonstrated: the variant `topn8-ctx3200` changed context_recall by +0.000 (95% CI [+0.000, +0.000], 18 pairs), which does not meet the pre-registered rule. This is not evidence that the two configurations are equal.**

Verdict `no_demonstrated_improvement` by the protocol `49823237e436` (primary context_recall, guardrail faithfulness, at least 15 valid pairs; docs/decisions.md section 21).

## The four metrics

| Metric | Half | A low value points to (hypothesis) | Baseline (valid/n) | NaN by cause | Variant (valid/n) | NaN by cause |
|---|---|---|---|---|---|---|
| context_precision | retrieval | the useful snippets are not ranked first (retrieval ranking) | 0.620 (18/18) | none | 0.625 (18/18) | none |
| context_recall | retrieval | what the reference needs did not reach the prompt (retrieval, budget) | 0.889 (18/18) | none | 0.889 (18/18) | none |
| faithfulness | generation | the answer states things the snippets do not support (grounding) | 0.751 (18/18) | none | 0.772 (18/18) | none |
| answer_relevancy | generation | the answer drifts from the question, or abstains | 0.698 (18/18) | none | 0.733 (18/18) | none |

## Baseline against variant (paired)

| Metric | Role | Pairs | Mean Δ | Median Δ | 95% CI | Better/worse/equal | Lost pairs |
|---|---|---|---|---|---|---|---|
| faithfulness | guardrail | 18 | +0.020 | +0.000 | [-0.090, +0.124] | 6/3/9 | none |
| answer_relevancy | descriptive | 18 | +0.035 | +0.000 | [-0.019, +0.120] | 6/5/7 | none |
| context_precision | descriptive | 18 | +0.005 | +0.000 | [+0.000, +0.015] | 1/0/17 | none |
| context_recall | primary | 18 | +0.000 | +0.000 | [+0.000, +0.000] | 0/0/18 | none |

- Probe noise of faithfulness: 0.000 over 3 pairs; threshold max(0.05, noise) = 0.050.
- Probe noise of context_recall: 0.000 over 3 pairs; threshold max(0.05, noise) = 0.050.
- Sensitivity, the 16 questions answered in both arms (descriptive): context_recall mean Δ +0.000 over 16 pairs, 95% CI [+0.000, +0.000]; faithfulness mean Δ +0.026 over 16 pairs, 95% CI [-0.094, +0.130].
- Populations: baseline {'abstained': 2, 'clean': 16}; variant {'abstained': 1, 'clean': 17}; transitions abstained -> clean: 1.
- split dev (12 questions, descriptive): faithfulness +0.049 (12); answer_relevancy +0.064 (12); context_precision +0.007 (12); context_recall +0.000 (12).
- split holdout (6 questions, small n, descriptive): faithfulness -0.037 (6); answer_relevancy -0.023 (6); context_precision +0.000 (6); context_recall +0.000 (6).
- lang en (9 questions, small n, descriptive): faithfulness +0.114 (9); answer_relevancy -0.019 (9); context_precision +0.010 (9); context_recall +0.000 (9).
- lang es (9 questions, small n, descriptive): faithfulness -0.074 (9); answer_relevancy +0.089 (9); context_precision +0.000 (9); context_recall +0.000 (9).
- kind explain (9 questions, small n, descriptive): faithfulness -0.005 (9); answer_relevancy +0.014 (9); context_precision +0.010 (9); context_recall +0.000 (9).
- kind identifier (9 questions, small n, descriptive): faithfulness +0.046 (9); answer_relevancy +0.056 (9); context_precision +0.000 (9); context_recall +0.000 (9).

## Baseline by population, language, kind and split

| Group | Questions | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| population: abstained (small n) | 2 | 0.167 (2/2) | 0.000 (2/2) | 0.000 (2/2) | 0.500 (2/2) |
| population: clean | 16 | 0.825 (16/16) | 0.785 (16/16) | 0.698 (16/16) | 0.938 (16/16) |
| lang: en (small n) | 9 | 0.845 (9/9) | 0.833 (9/9) | 0.750 (9/9) | 1.000 (9/9) |
| lang: es (small n) | 9 | 0.657 (9/9) | 0.563 (9/9) | 0.491 (9/9) | 0.778 (9/9) |
| kind: explain (small n) | 9 | 0.733 (9/9) | 0.665 (9/9) | 0.565 (9/9) | 0.889 (9/9) |
| kind: identifier (small n) | 9 | 0.770 (9/9) | 0.731 (9/9) | 0.676 (9/9) | 0.889 (9/9) |
| split: dev | 12 | 0.727 (12/12) | 0.723 (12/12) | 0.590 (12/12) | 0.833 (12/12) |
| split: holdout (small n) | 6 | 0.801 (6/6) | 0.649 (6/6) | 0.681 (6/6) | 1.000 (6/6) |

## Excluded before RAGAS

- Baseline: none.
- Variant: none.

## Dev questions (baseline value / variant Δ)

| ID | Population | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---|---|---|---|---|
| gen_01 | clean | 0.333 / Δ +0.500 | 0.740 / Δ +0.000 | 1.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_02 | clean | 0.750 / Δ +0.250 | 1.000 / Δ -0.011 | 1.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_03 | clean | 0.750 / Δ +0.050 | 0.674 / Δ +0.005 | 0.000 / Δ +0.000 | 0.750 / Δ +0.000 |
| gen_04 | clean | 1.000 / Δ +0.000 | 0.664 / Δ +0.000 | 0.333 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_05 | clean | 0.889 / Δ +0.000 | 0.978 / Δ +0.002 | 1.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_06 | clean | 1.000 / Δ +0.000 | 0.853 / Δ +0.000 | 1.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_07 | clean | 0.500 / Δ +0.000 | 0.698 / Δ +0.024 | 1.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_08 | clean | 1.000 / Δ +0.000 | 0.720 / Δ -0.024 | 0.500 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_17 | clean | 0.833 / Δ +0.167 | 0.838 / Δ +0.023 | 0.250 / Δ +0.087 | 1.000 / Δ +0.000 |
| gen_18 | clean | 0.667 / Δ -0.667 | 0.674 / Δ +0.107 | 1.000 / Δ +0.000 | 0.250 / Δ +0.000 |
| gen_19 | clean | 1.000 / Δ +0.000 | 0.834 / Δ -0.058 | 0.000 / Δ +0.000 | 1.000 / Δ +0.000 |
| gen_20 | abstained | 0.000 / Δ +0.286 | 0.000 / Δ +0.697 | 0.000 / Δ +0.000 | 0.000 / Δ +0.000 |

The holdout is reported aggregated only, never per question.

## Limits

- The judge is the same local 7B model that generates the answers (self-evaluation), uncalibrated against a human verdict: its numbers compare two arms measured the same way; they are not an absolute grade.
- n = 18 questions (12 dev, 6 holdout); the holdout was spent by the Phase 5 key test, so nothing here is a fresh held-out confirmation. Every subgroup is descriptive.
- A correct abstention scores about 0 on answer relevancy and leaves faithfulness undefined: populations are reported apart.
- Context recall depends on the owner's references (3-5 sentences each, written blind).
- Context precision is computed over the snippets each arm put in the prompt (5 against up to 8): a lower value with more snippets is not a worse retrieval by itself.
- The variant is measured, never adopted (F7-P1); the frozen configuration is unchanged.
- Values are rounded to 3 decimals here; the records keep 6.

## Provenance

- Baseline: variant `baseline`; started_utc `2026-12-11T17:37:25+00:00`; ended_utc `2026-12-11T20:21:01+00:00`; sessions `1`; corpus_head `5c288080c88f`; node_digest `0ddc4d1ae608`; fingerprint_sha256 `8428bafe17b2`; effective_settings_sha256 `b3f8b36aa254`; model_digest `e8af2b0938df`; embedder_digest `0a109f422b47`; judge_digest `e8af2b0938df`; ollama_version `0.34.0`; ragas_version `0.4.4`; golden_sha256 `5c893b56c036`; references_sha256 `d4ab34d68452`; harness_sha256 `f7af4740c423`; protocol_sha256 `49823237e436`; captures_sha256 `aa061c7826a5`; perturbation `none`; judge calls ok 152.
- Variant: variant `topn8-ctx3200`; started_utc `2026-12-12T00:14:52+00:00`; ended_utc `2026-12-12T04:24:01+00:00`; sessions `1`; corpus_head `5c288080c88f`; node_digest `0ddc4d1ae608`; fingerprint_sha256 `8428bafe17b2`; effective_settings_sha256 `069a1e08711d`; model_digest `e8af2b0938df`; embedder_digest `0a109f422b47`; judge_digest `e8af2b0938df`; ollama_version `0.34.0`; ragas_version `0.4.4`; golden_sha256 `5c893b56c036`; references_sha256 `d4ab34d68452`; harness_sha256 `f7af4740c423`; protocol_sha256 `49823237e436`; captures_sha256 `9ebad12d46b0`; perturbation `none`; judge calls ok 215.
- Probe: variant `baseline`; started_utc `2026-12-11T22:39:00+00:00`; ended_utc `2026-12-11T22:59:41+00:00`; sessions `1`; corpus_head `5c288080c88f`; node_digest `0ddc4d1ae608`; fingerprint_sha256 `8428bafe17b2`; effective_settings_sha256 `b3f8b36aa254`; model_digest `e8af2b0938df`; embedder_digest `0a109f422b47`; judge_digest `e8af2b0938df`; ollama_version `0.34.0`; ragas_version `0.4.4`; golden_sha256 `5c893b56c036`; references_sha256 `d4ab34d68452`; harness_sha256 `f7af4740c423`; protocol_sha256 `49823237e436`; captures_sha256 `aa061c7826a5`; perturbation `seed`; judge calls ok 9.

## How to reproduce

`make ragas-compare` and `make ragas-report` with the same records give the same comparison and this same file, byte for byte; the runs themselves are in docs/decisions.md section 21 (the owner's guide).

Protocol sha256 `49823237e436459e591fd30440417d64417b18d07e55feb721c6faca291c0529`.
