# Reproducing XTR on BEIR and Studying Token-Index Pruning

A reproduction and experimental extension of **"Rethinking the Role of
Token Retrieval in Multi-Vector Retrieval"** by Lee et al. (NeurIPS
2023).

This project studies the XTR (eXtreme Token Retrieval) approach to
multi-vector information retrieval. It first evaluates a released
XTR-base checkpoint on BEIR datasets and then investigates how the
token-retrieval cutoff and token-index pruning affect retrieval quality.

> **Course:** CS6101\
> **Project team:** Abhay Chandra (23B0313), Priyanshu Kumar (23B0970),
> Chaitanya Deshkar (23B2712)

------------------------------------------------------------------------

## Table of contents

-   [Overview](#overview)
-   [Research questions](#research-questions)
-   [Background](#background)
-   [How XTR works](#how-xtr-works)
-   [Project work](#project-work)
    -   [Part 1: Reproducing XTR on
        BEIR](#part-1-reproducing-xtr-on-beir)
    -   [Part 2: Token-index pruning and retrieval-depth
        analysis](#part-2-token-index-pruning-and-retrieval-depth-analysis)
-   [Datasets and evaluation](#datasets-and-evaluation)
-   [Results](#results)
    -   [Four-dataset reproduction](#four-dataset-reproduction)
    -   [Effect of changing the retrieval
        depth](#effect-of-changing-the-retrieval-depth)
    -   [Token-index pruning](#token-index-pruning)
    -   [Query-level ranking changes](#query-level-ranking-changes)
-   [Interpretation](#interpretation)
-   [Limitations and open questions](#limitations-and-open-questions)
-   [Future work](#future-work)
-   [Artifacts and reproducibility](#artifacts-and-reproducibility)
-   [References](#references)

------------------------------------------------------------------------

## Overview

Multi-vector retrieval represents a query and each document using
multiple contextual token vectors. This representation can provide
fine-grained matching, but conventional ColBERT-style scoring requires
comparing query tokens against document-token vectors and aggregating
the maximum similarity for each query token.

XTR changes the retrieval and scoring pipeline: it retrieves document
tokens directly and reuses their retrieval scores to rank documents. For
query tokens that have no retrieved match in a candidate document, XTR
estimates the missing contribution using an imputation value derived
from the query token's retrieval results.

The original paper reports substantially lower scoring cost than
exhaustive ColBERT scoring while retaining multi-vector retrieval
effectiveness. This project examines the released XTR-base inference
pipeline, compares its results with the paper, and tests how changes to
the retrieval cutoff and token-index pruning influence ranking quality.

## Research questions

The project is organized around the following questions:

1.  **Reproduction:** How closely can the released XTR-base checkpoint
    reproduce the paper's BEIR results?
2.  **Retrieval backend:** How do exact float32 token search results
    compare with the paper's ScaNN-based retrieval results?
3.  **Retrieval depth:** What happens to retrieval effectiveness when
    the token-retrieval cutoff (k') changes from 1,000 to 40,000?
4.  **Index pruning:** Can duplicate and punctuation-only tokens be
    removed from the token index while preserving retrieval quality?
5.  **Imputation and ranking:** Does a tighter upper bound on missing
    similarities necessarily lead to better document rankings?

------------------------------------------------------------------------

## Background

### Multi-vector retrieval

A multi-vector model produces contextual vectors for individual query
and document tokens. In ColBERT-style late interaction, a document is
scored by taking, for each query token, its maximum similarity with any
document token, then summing those maxima.

This fine-grained interaction is useful for retrieval quality, but
exhaustive scoring can be expensive because the system must access
document-token vectors for candidate documents.

### The motivation for XTR

XTR trains the retrieval stage to identify useful document tokens early.
During training, it simulates token retrieval over tokens from the
in-batch documents and uses the retrieved token scores to construct the
document score. This makes the training objective account for tokens
that are likely to be missed by retrieval.

The paper reports a two-to-three-order-of-magnitude reduction in scoring
cost compared with ColBERT in its evaluated setting. The reproduction
presentation also reports the paper's comparison of approximately 4,000×
cheaper scoring in the illustrated setting; these are paper-reported
figures, not measurements from this project's exact-search runs.

------------------------------------------------------------------------

## How XTR works

At a high level, the XTR pipeline has two stages:

1.  **Token retrieval:** Encode the query and documents into token
    vectors, then retrieve the top token matches for each query token
    using maximum-inner-product search.
2.  **Document scoring:** Aggregate retrieved similarities into document
    scores. If a query token has no retrieved token in a candidate
    document, use an imputed value based on that query token's (k')-th
    retrieved score.

The imputation value is important. It allows XTR to score candidates
without loading every candidate document's token vectors, but it also
means that changing the retrieval cutoff can change the score assigned
to missing query-token/document matches.

In the project's depth analysis, the imputation floor is denoted by:

\[ m_i = s\_{k'} \]

where (s\_{k'}) is the (k')-th retrieved score for query token (i).
Increasing (k') generally lowers this score. Since missing entries use
this value, changing (k') can affect many document scores together.

------------------------------------------------------------------------

## Project work

### Part 1: Reproducing XTR on BEIR

The reproduction uses the released **XTR-base English v2 checkpoint**.

The reported protocol:

-   Encodes each dataset's corpus and test queries.
-   Runs exact float32 token search.
-   Evaluates the available BEIR test queries.
-   Compares nDCG@10 and Recall@100 with the XTR-base values reported in
    Appendix D.2 of the paper.
-   Saves evaluation outputs and run artifacts for SciFact, NFCorpus,
    and SCIDOCS.

The four datasets in the comparison are:

-   SciFact
-   NFCorpus
-   FiQA
-   SCIDOCS

FiQA metrics were supplied in the project results summary. The
presentation identifies the available test-query counts as 300 for
SciFact, 323 for NFCorpus, and 1,000 for SCIDOCS.

**Scope:** This work reproduces released-checkpoint inference and BEIR
effectiveness evaluation. It does not reproduce XTR training, the
paper's ScaNN approximate token index, or the paper's latency
measurements.

### Part 2: Token-index pruning and retrieval-depth analysis

The extension investigates two aspects of XTR's token retrieval:

-   Whether removing duplicate and punctuation-only tokens can reduce
    the token index without harming retrieval effectiveness.
-   Whether increasing (k'), which changes the imputation floor,
    consistently improves document ranking.

The depth comparison changes (k') from 1,000 to 40,000 while keeping the
other stated scoring setup unchanged. The extension presentation reports
results across nine corpora for this comparison and a query-level
analysis on NFCorpus.

The pruning experiment compares the pruned token index with both the
unpruned index and random pruning at the same removal rate.

------------------------------------------------------------------------

## Datasets and evaluation

### BEIR reproduction datasets

  Dataset                 Test queries reported Evaluation
  ---------- ---------------------------------- -------------------------------------------------
  SciFact                                   300 nDCG@10, Recall@100
  NFCorpus                                  323 nDCG@10, Recall@100; query-level depth analysis
  FiQA         Project summary supplied metrics nDCG@10, Recall@100
  SCIDOCS                                 1,000 nDCG@10, Recall@100

### Additional corpora in the extension

The extension presentation reports pruning and/or retrieval-depth
results on nine named corpora and the 12 CQADupStack subforums:

-   TREC-COVID
-   DBpedia
-   Touché-2020
-   FiQA
-   NFCorpus
-   Quora
-   SciFact
-   SCIDOCS
-   ArguAna
-   CQADupStack subforums: Android, English, Gaming, GIS, Mathematica,
    Physics, Programmers, Stats, TeX, Unix, Webmasters, and WordPress

CQADupStack is a question--answer retrieval benchmark in which the task
is to find duplicate questions. The presentation reports 457,199
documents, 101.8 million tokens, and 13,045 queries across its 12
subforums.

### Metrics

-   **nDCG@10:** Measures the quality of the ranked top-10 results,
    accounting for graded relevance.
-   **Recall@100:** Measures the proportion of judged-relevant documents
    retrieved within the first 100 results.
-   **Top-10 reorder rate:** Measures how often the ordered top-10 list
    changes between two retrieval-depth settings.
-   **Token-index reduction:** Measures the fraction of indexed document
    tokens removed by pruning.

Scores in the reproduction comparison are shown as percentages in the
project presentation. Differences described as percentage points (pp)
are absolute differences between those percentages.

------------------------------------------------------------------------

## Results

### Four-dataset reproduction

The following table compares the project's exact-search results with the
paper's XTR-base values.

#### nDCG@10 at (k'=1{,}000)

  Dataset      Exact-search result        Paper     Difference
  ---------- --------------------- ------------ --------------
  SciFact                   68.88%       71.70%       −2.82 pp
  NFCorpus                  30.67%       34.20%       −3.53 pp
  FiQA                      29.03%       33.00%       −3.97 pp
  SCIDOCS                   14.37%       15.90%       −1.53 pp
  **Mean**              **35.74%**   **38.70%**   **−2.96 pp**

#### nDCG@10 at (k'=40{,}000)

  Dataset      Exact-search result        Paper     Difference
  ---------- --------------------- ------------ --------------
  SciFact                   64.59%       71.00%       −6.41 pp
  NFCorpus                  29.93%       34.00%       −4.07 pp
  FiQA                      28.73%       34.70%       −5.97 pp
  SCIDOCS                   12.67%       14.50%       −1.83 pp
  **Mean**              **33.98%**   **38.55%**   **−4.57 pp**

Every exact-search nDCG@10 result is below the corresponding paper
value. The average shortfall grows from 2.96 percentage points at
(k'=1{,}000) to 4.57 percentage points at (k'=40{,}000).

#### Recall@100

  -------------------------------------------------------------------------
  Dataset              Ours,         Paper,           Ours,          Paper,
                (k'=1{,}000)   (k'=1{,}000)   (k'=40{,}000)   (k'=40{,}000)
  ----------- -------------- -------------- --------------- ---------------
  SciFact             91.63%         93.10%          88.07%          90.50%

  NFCorpus            25.54%         28.60%          24.59%          28.00%

  FiQA                58.58%         62.50%          56.65%          63.50%

  SCIDOCS             33.75%         37.00%          29.59%          34.80%
  -------------------------------------------------------------------------

The gap appears in Recall@100 as well as nDCG@10. This indicates that
the difference is visible in the retrieved candidate set, not only in
the final top-10 ordering.

### Effect of changing the retrieval depth

The reproduction's exact-search results show a decrease in nDCG@10 from
(k'=1{,}000) to (k'=40{,}000) on all four datasets:

  Dataset      Change in nDCG@10
  ---------- -------------------
  SciFact               −4.29 pp
  NFCorpus              −0.74 pp
  FiQA                  −0.30 pp
  SCIDOCS               −1.70 pp

The direction differs from the paper's reported XTR-base pattern: in the
paper, SciFact, NFCorpus, and SCIDOCS fall slightly, while FiQA rises
from 33.0% to 34.7%.

This difference means that changing (k') alone does not explain the
reproduction gap. The retrieval backend and other protocol details
require controlled comparison.

### Token-index pruning

The extension reports that removing duplicate and punctuation-only
tokens reduces the token index while performing better than random
pruning at the same removal rate.

Key reported findings:

-   **35%** of the token index removed on average in the headline
    result, with per-corpus removal rates of **18--50%**.
-   The pruned index beats random pruning at the same removal rate on
    **18 out of 18** reported corpora/subforums.
-   Mean nDCG@10 improvement over random pruning: **+1.34**.
-   Mean change relative to the unpruned index: **−0.12**.

The presentation also reports that the pruning advantage is positive
across the 12 CQADupStack subforums, with gains from +0.51 to +2.92 and
a mean of +1.54. Across the six separately named corpora in that
comparison, gains range from +0.10 to +3.08, with a mean of +0.96.

**Important qualification:** MS MARCO is reported as a failure case,
with a −0.76 change outside the stated 0.5 margin. The presentation also
notes that the (k'=100) gain did not replicate, only one operating point
per corpus was tested, and the reason for corpus-dependent behavior
remains unexplained.

### Query-level ranking changes

On NFCorpus, the extension compares (k'=1{,}000) with (k'=40{,}000) over
323 judged queries:

-   309 of 323 top-10 lists reorder (96%).
-   118 queries (37%) have a change in judged nDCG@10.
-   191 queries reorder without changing a judged score.
-   Among the 118 queries whose nDCG@10 changes, 73 become worse and 45
    become better.
-   The mean nDCG@10 change among those 118 queries is −2.12 points.

The mean top-10 overlap is reported as 0.805 when order is ignored.
Thus, two settings can have substantial top-10 ordering churn even when
the judged metric does not change for many queries.

### Retrieval-depth comparison across nine corpora

For the nine corpora with both depth settings, raising (k') from 1,000
to 40,000:

-   Improves nDCG@10 on four corpora.
-   Reduces nDCG@10 on five corpora.
-   Produces a reported mean change of +0.80.
-   Produces a range from −3.19 on ArguAna to +6.30 on TREC-COVID.

The result is corpus-dependent: increasing the retrieval depth is not a
universal quality improvement.

------------------------------------------------------------------------

## Interpretation

### A tighter imputation bound is not necessarily a better ranking

The upper-bound argument in XTR motivates replacing an unretrieved
query-token/document similarity with the query token's (k')-th best
retrieved score. Increasing (k') makes this bound tighter.

The extension's result is that **bound tightness and ranking quality are
not equivalent**. The imputation value is shared by documents with
missing matches for a query token. Changing it can therefore shift
document scores together and alter their relative order.

Across the nine corpora, the observed effect has both signs: some
improve and others deteriorate. On NFCorpus, nearly all top-10 lists
reorder between the two tested depths, although fewer than half have a
changed judged nDCG@10.

### Exact search versus ScaNN remains an important confound

The reproduction uses exact float32 token search, whereas the paper uses
ScaNN maximum-inner-product search. These backends can retrieve
different token candidates. Since XTR's document score depends on the
retrieved tokens and the imputed missing similarities, a change in the
token candidate set can also change the final document scores.

The project therefore does not attribute the metric gap to one cause.
The backend difference is confirmed, but a matched exact-versus-ScaNN
experiment is needed to isolate its effect.

------------------------------------------------------------------------

## Limitations and open questions

The presentations identify the following limitations and unresolved
issues:

1.  **No matched ScaNN reproduction:** The four-dataset reproduction
    uses exact float32 search, not the paper's approximate ScaNN token
    index.
2.  **Training not reproduced:** The project uses the released XTR-base
    checkpoint and does not reproduce XTR training.
3.  **No latency reproduction:** The paper's latency measurements are
    outside the reproduction scope.
4.  **Metric gap not fully explained:** Exact-search nDCG@10 and
    Recall@100 trail the paper's values. The cause has not been
    isolated.
5.  **Encoder batching sensitivity:** A SciDocs validation artifact
    reports single-versus-batched document encoding differences up to
    approximately 0.002 maximum absolute score on three samples. This is
    evidence of measurable sensitivity, not proof that it caused the
    benchmark gaps.
6.  **Other protocol details remain unverified:** Corpus and query
    preprocessing, candidate aggregation, self-match handling, package
    versions, and evaluation details still need to be matched.
7.  **Pruning needs broader evaluation:** The pruning analysis reports
    one operating point per corpus and does not provide a full
    quality-versus-index-size Pareto sweep.
8.  **Corpus dependence is unexplained:** The pruning presentation
    reports correlations below 0.35 for the examined corpus
    characteristics.
9.  **Some reported experiments did not replicate:** The (k'=100) gain
    did not replicate, and MS MARCO is a negative pruning result outside
    the stated margin.

------------------------------------------------------------------------

## Future work

The project presentations propose the following next steps:

### Reproduction diagnosis

-   Use one fixed checkpoint, corpus encoding, query encoding, and
    evaluation script.
-   Record hashes and package versions for the complete run.
-   Compare exact search and ScaNN token results on the same queries.
-   Measure token overlap, candidate overlap, nDCG@10, and Recall@100.
-   Match the paper's batch sizes and preprocessing.
-   Recompute both (k') settings from identical saved token scores to
    isolate the cutoff effect.
-   Analyze per-query failures and test whether query length, domain, or
    relevant-token coverage predicts the gap.
-   Report uncertainty and per-query changes.

### Index-pruning extensions

-   Test length-adaptive pruning for long documents.
-   Improve duplicate detection, for example with a cosine-similarity
    threshold.
-   Prune punctuation-only tokens and duplicate tokens separately.
-   Evaluate multiple operating points and construct a
    quality-versus-index-size trade-off.
-   Investigate why pruning behaves differently across corpora.

### Scaling

-   Integrate ScaNN to recover scalable token retrieval while measuring
    any quality cost.
-   Investigate whether peaked token scores make IVF centroids less
    discriminative.
-   Extend the validated evaluation pipeline to NQ, HotpotQA, FEVER, and
    Climate-FEVER, using checkpointing and dataset-by-dataset
    evaluation.

------------------------------------------------------------------------

## Artifacts and reproducibility

The reproduction presentation reports saved artifacts for SciFact,
NFCorpus, and SCIDOCS, including:

-   Evaluation metrics
-   Predictions
-   Per-query outputs
-   TREC run files
-   Configuration files
-   Environment details

The named result bundles in the presentation are:

-   `xtr_scifact_results-2`
-   `xtr_nfcorpus_results-2`
-   `xtr_scidocs_reference_results`

FiQA metrics are identified as coming from the supplied project results
summary.

**Repository-specific execution instructions are intentionally not
invented here.** The project presentations do not specify the
repository's exact directory layout, script names, command-line
arguments, dependency lockfile, or environment setup commands. Add those
details from the actual source repository before treating this README as
a step-by-step installation guide.

For a fully repeatable run, record at least:

-   Python and package versions
-   Checkpoint identifier and checksum
-   Dataset versions and preprocessing configuration
-   Corpus/query encoding settings and batch sizes
-   Search backend and precision
-   (k') and any other retrieval parameters
-   Evaluation script/version
-   Random seeds, where applicable
-   Output artifact paths

------------------------------------------------------------------------

## References

1.  **Lee, J. et al.** "Rethinking the Role of Token Retrieval in
    Multi-Vector Retrieval." *Advances in Neural Information Processing
    Systems (NeurIPS)*, 2023. arXiv:
    [2304.01982](https://arxiv.org/abs/2304.01982). The project
    presentations refer particularly to Sections 1--3, Appendix C, and
    Appendix D.2.
2.  **Hoogeveen, D. et al.** Work describing the CQADupStack
    question--answer duplicate retrieval benchmark, cited in the project
    extension presentation (ADCS 2015).

------------------------------------------------------------------------

## Project takeaway

This project reproduces released-checkpoint XTR inference and evaluates
it on four BEIR datasets, while documenting a gap from the paper's
reported metrics that remains to be explained. Its extension finds that
token-index pruning based on duplicate and punctuation-only tokens can
substantially reduce index size and outperform random pruning in the
reported experiments. It also shows that increasing (k') can cause
extensive ranking changes and does not consistently improve retrieval
quality across corpora.

**The central lesson is that retrieval efficiency, imputation behavior,
and ranking quality must be evaluated together.**
