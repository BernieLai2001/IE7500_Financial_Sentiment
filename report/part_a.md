---
title: "Reading the Crowd: Sentiment Classification of Investor-Facing Finance Posts, from TF-IDF to Fine-Tuned Transformers"
subtitle: "IE 7500 Applied NLP in Engineering — Final Report"
author: "Kaiyuan Lai"
date: "December 2026"
---

## 1. Introduction & Problem Statement

Social-media platforms are now one of the fastest channels through which market-moving information
reaches retail and professional investors. Analyst rating changes, earnings beats and misses, price
targets and macro headlines are posted, re-posted and commented on within seconds, and the aggregate
tone of that stream — whether "the crowd" is leaning bearish or bullish on a ticker — is itself
information that investors, risk desks and researchers want to track. Reading that stream by hand
does not scale: a single liquid ticker can attract thousands of posts per day.

**Problem.** Given a short finance-related social-media post, classify its market sentiment as
**bearish** (negative for the asset or market), **bullish** (positive) or **neutral** (factual or
no clear direction). This is the first, foundational component of a larger system I intend to build:
a pipeline that continuously **ingests** posts about a ticker or sector, classifies each one, and
uses an LLM with **retrieval-augmented generation (RAG)** to aggregate, explain and quantify crowd
sentiment (e.g. a daily net-sentiment index per ticker) as one input to investment decisions. Every
later stage of that pipeline inherits the classifier's errors, so the question this term's project
asks is concrete: *which NLP technique gives the most reliable sentiment labels on this kind of
text, and why?*

**Why it is harder than it looks.** The posts are short (median 11 words), full of cashtags, URLs
and numbers, written in headline style, and the labels are imbalanced (65% neutral). Most
importantly, financial polarity is domain-specific: *cut*, *lower*, *misses* or *downgraded to
Neutral* are strongly bearish in finance and nearly meaningless in general English. A useful model
must recover the minority bearish and bullish posts — these carry the signal — rather than defaulting
to "neutral". For that reason **macro-averaged F1** is the headline metric throughout this report;
accuracy is reported but can be high for a model that ignores the minority classes.

**What I did.** Across six Module Labs I applied the course's techniques in sequence to one fixed
dataset and train/test split: a TF-IDF + logistic-regression baseline (with a bigram language model
and NMF topics for exploration), a feedforward network, averaged GloVe embeddings, an LSTM, a
Transformer built from scratch, and a fine-tuned pretrained DistilBERT compared against prompting and
RAG. For this report all six were consolidated into one repository and **re-run end-to-end from a clean environment**, with a few evaluation inconsistencies corrected so every number is measured the same way (§3.7). As an
extension directly motivated by the project's end goal, I also evaluated an instruction-tuned LLM
(Qwen2.5-1.5B-Instruct) with zero-shot, few-shot and RAG prompting.

## 2. Data

**Source and format.** *Twitter Financial News Sentiment* (`zeroshot/twitter-financial-news-sentiment`,
Hugging Face Hub, MIT licence): an annotated corpus of English finance-related tweets. I use its
`sent_train.csv` file — **9,543 tweets**, two columns: `text` (raw tweet) and `label`
(0 = bearish, 1 = bullish, 2 = neutral). The data are loaded directly from the Hub and cached locally
on first run, so no local paths are needed to reproduce the results.

**Split.** Since Module Lab 1 every model uses the same split: `train_test_split(test_size=0.2,
random_state=42)`, giving **7,634 training and 1,909 test tweets**. Every neural model additionally
carves a stratified **10% validation set out of the training data** (6,870 / 764) for early
stopping and epoch selection; the test set is touched only once, for the final evaluation.

| Class | All data | Share | Train | Test |
|---|---:|---:|---:|---:|
| Bearish (0) | 1,442 | 15.1% | 1,157 | 285 |
| Bullish (1) | 1,923 | 20.2% | 1,532 | 391 |
| Neutral (2) | 6,178 | 64.7% | 4,945 | 1,233 |
| **Total** | **9,543** | | **7,634** | **1,909** |

: Table 1. Class distribution. A classifier that always answers "neutral" already scores 64.6% accuracy on the test set (macro-F1 0.26).

**Characteristics that shaped preprocessing.**

* *Short and headline-like.* Median 11 whitespace tokens, 95th percentile 21, maximum rarely above 30.
  This fixed `max_len = 21` for the sequence models (it truncates only ≈5% of tweets).
* *Noisy vocabulary.* 47% of tweets contain a URL and 15% a cashtag (`$TSLA`). A plain whitespace
  split yields ≈24k token types, **70% of which occur only once**, including ≈4,000 distinct URLs.
  For the LSTM I therefore map every URL to `<url>`, every cashtag to `<ticker>` and every number to
  `<num>` and keep words seen at least twice (vocabulary ≈ 6,000); for GloVe I compare a plain split
  with a cleaner tokenizer that strips URLs and the `$` sign (coverage of GloVe's vocabulary rises
  from 78% to 95% of tokens).
* *Imbalance.* In the submitted labs it was handled mainly through evaluation (macro-F1 and per-class F1);
  only the feedforward network used balanced class weights in the loss. For this report I added
  class-weighted versions of the baseline and of DistilBERT to measure the effect directly (§5.3). The split is not stratified (kept identical to Module Lab 1 so
  that all labs stay comparable); the test-set class shares nevertheless match the full data within one point.
* *Genre.* Topic modelling (NMF) and the baseline's top features show that much of the corpus is
  news-wire style — analyst actions, earnings results, market wrap-ups — rather than personal
  opinion. This matters for how far the results generalise to opinion-heavy platforms (Section 6).
