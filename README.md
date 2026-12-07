# Reading the Crowd — Financial Social-Media Sentiment, from TF-IDF to Fine-Tuned Transformers

**IE 7500 Applied NLP in Engineering · Final Repository · Kaiyuan Lai**

## Project summary

Short finance posts on social media (analyst actions, earnings beats/misses, market headlines) are a
fast-moving signal of crowd sentiment toward stocks and markets. This project classifies each post as
**bearish, bullish or neutral** and compares, on one fixed dataset and split, every technique from the
course: a TF-IDF + logistic-regression baseline, a feedforward network, averaged GloVe embeddings, an
LSTM, a Transformer built from scratch, and a fine-tuned DistilBERT compared against prompting and
RAG — plus an extension with an instruction-tuned LLM (Qwen2.5-1.5B-Instruct). The classifier is the
first stage of a planned pipeline that ingests posts per ticker and uses an LLM + RAG to quantify and
explain crowd sentiment as an input to investment decisions. **Fine-tuned DistilBERT is clearly best
(macro-F1 0.812 vs 0.644 for the baseline); models trained from scratch all land within a few
points of the linear baseline.** The full write-up (final report PDF) is submitted separately via Canvas.

## Dataset

* **Source:** [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment)
  (Hugging Face Hub, MIT licence), file `sent_train.csv`.
* **Size / format:** 9,543 English tweets; columns `text`, `label` (0 = bearish, 1 = bullish, 2 = neutral).
* **Class balance:** bearish 15.1%, bullish 20.2%, neutral 64.7% → **macro-F1 is the headline metric**.
* **Split (identical in every notebook):** `train_test_split(test_size=0.2, random_state=42)` → 7,634 train / 1,909 test.
  Neural models use a stratified 10% validation split *of the training set* for early stopping; the test set is used once.
* Downloaded automatically on first run and cached in `data/` (no local paths to edit).

## Repository structure

```
├── README.md
├── requirements.txt
├── src/common.py                         # shared data loading, split, metrics, result saving
├── notebooks/
│   ├── 01_tfidf_baseline_ngram.ipynb     # Lab 1: data overview, bigram LM, TF-IDF + LogReg (± class weights), NMF
│   ├── 02_feedforward_network.ipynb      # Lab 2: MLP on TF-IDF, Adam vs SGD (± class weights)
│   ├── 03_glove_embeddings.ipynb         # Lab 3: averaged GloVe + LogReg (± class weights)
│   ├── 04_lstm.ipynb                     # Lab 4: LSTM (Keras + PyTorch, ± class weights), placeholder ablation
│   ├── 05_transformer_from_scratch.ipynb # Lab 5: Transformer, 3 variants x 3 seeds (± class weights), word-order test
│   ├── 06_finetune_prompting_rag.ipynb   # Lab 6: DistilBERT fine-tuning, distilgpt2 prompting, RAG
│   ├── 06b_distilbert_class_weighted.ipynb # Lab 6 follow-up: DistilBERT with class-weighted loss
│   ├── 07_extension_instruct_llm_rag.ipynb # extension: Qwen2.5-1.5B-Instruct zero/few-shot/RAG
│   └── 08_results_comparison.ipynb       # consolidated table, bootstrap CIs, figures
├── results/
│   ├── metrics/*.json                    # one file per model (written by notebooks 01-07)
│   ├── predictions/*.npy                 # test-set predictions (used for bootstrap CIs)
│   ├── results_table.csv / .md           # the comparison table below
│   ├── imbalance_comparison.csv          # every trained model with / without class weights
│   └── figures/*.png
└── original_labs/                        # the six Module Lab notebooks as originally submitted
```

## Reproducing the results from scratch

```bash
git clone <this repo> && cd IE7500_Financial_Sentiment
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=10800 "$nb"; done
```

Run the notebooks **in numeric order**: 01–07 each write their results to `results/metrics/`, and 08
reads them all. Each notebook also runs standalone top to bottom in Jupyter.

**Downloads and compute (measured on an Apple M4 Pro laptop):**

| Notebook | Downloads | Runtime |
|---|---|---|
| 01 | dataset (1 MB) | < 1 min |
| 02 | – | ~6 min (4 runs, CPU) |
| 03 | **GloVe 6B, 822 MB zip** (from the Hugging Face mirror of the Stanford file) | ~2 min after download |
| 04 | – | ~3 min (8 runs, CPU) |
| 05 | – | ~3 min (18 runs, CPU) |
| 06 | DistilBERT (270 MB), distilgpt2 (350 MB) | ~13 min on Apple-silicon GPU (MPS); a CUDA GPU is similar; CPU-only is much slower |
| 06b | (DistilBERT, from 06) | ~5 min on MPS / GPU |
| 07 | **Qwen2.5-1.5B-Instruct (~3 GB)** | ~10 min on MPS / GPU; CPU-only is not recommended |
| 08 | – | < 1 min |

Notebooks 06–07 pick `cuda`, `mps` or `cpu` automatically. Small run-to-run differences (±1 point
macro-F1) are expected for the neural models across hardware; notebook 04/05 report the seed spread.

## Results

All rows are evaluated on the same test set (n = 1,909), except the LLM prompting rows: distilgpt2 on the first 200 and Qwen on the first 500 test tweets (see `results/subset_comparison.csv` for every model re-scored on those same tweets — e.g. DistilBERT scores 0.829 macro-F1 on the Qwen subset).

| Model                                  | Lab       |   n test |   Accuracy |   Macro-F1 |   Weighted F1 |   F1 bearish |   F1 bullish |   F1 neutral |
|:---------------------------------------|:----------|---------:|-----------:|-----------:|--------------:|-------------:|-------------:|-------------:|
| DistilBERT fine-tuned                  | Lab 6     |     1909 |      0.860 |      0.812 |         0.859 |        0.732 |        0.794 |        0.910 |
| Qwen2.5-1.5B-Instruct zero-shot        | Extension |      500 |      0.784 |      0.756 |         0.790 |        0.673 |        0.764 |        0.830 |
| LSTM (Keras)                           | Lab 4     |     1909 |      0.796 |      0.715 |         0.793 |        0.570 |        0.700 |        0.873 |
| Feedforward NN (SGD)                   | Lab 2     |     1909 |      0.793 |      0.714 |         0.790 |        0.603 |        0.668 |        0.872 |
| Transformer from scratch (lab spec)    | Lab 5     |     1909 |      0.790 |      0.707 |         0.788 |        0.562 |        0.685 |        0.872 |
| Qwen2.5-1.5B-Instruct few-shot (6 ex.) | Extension |      500 |      0.726 |      0.705 |         0.737 |        0.622 |        0.723 |        0.770 |
| Feedforward NN (Adam)                  | Lab 2     |     1909 |      0.763 |      0.687 |         0.766 |        0.567 |        0.643 |        0.852 |
| Transformer + pos. emb., Pre-LN        | Lab 5     |     1909 |      0.753 |      0.675 |         0.762 |        0.555 |        0.615 |        0.856 |
| Transformer from scratch + pos. emb.   | Lab 5     |     1909 |      0.750 |      0.661 |         0.754 |        0.503 |        0.629 |        0.852 |
| TF-IDF + LogReg                        | Lab 1     |     1909 |      0.776 |      0.644 |         0.750 |        0.473 |        0.594 |        0.863 |
| LSTM (PyTorch)                         | Lab 4     |     1909 |      0.759 |      0.616 |         0.742 |        0.368 |        0.611 |        0.871 |
| Retrieval only: 5-NN vote (no LLM)     | Lab 6     |     1909 |      0.729 |      0.614 |         0.723 |        0.434 |        0.569 |        0.839 |
| GloVe avg + LogReg (clean tokens)      | Lab 3     |     1909 |      0.737 |      0.586 |         0.712 |        0.386 |        0.523 |        0.848 |
| GloVe avg + LogReg                     | Lab 3     |     1909 |      0.731 |      0.577 |         0.706 |        0.369 |        0.520 |        0.843 |
| Qwen2.5-1.5B-Instruct + RAG (k=6)      | Extension |      500 |      0.498 |      0.511 |         0.518 |        0.431 |        0.590 |        0.512 |
| distilgpt2 few-shot (3 ex.)            | Lab 6     |      200 |      0.285 |      0.152 |         0.133 |        0.000 |        0.439 |        0.018 |
| distilgpt2 + RAG (k=3)                 | Lab 6     |      200 |      0.030 |      0.079 |         0.053 |        0.108 |        0.129 |        0.000 |
| distilgpt2 chain-of-thought            | Lab 6     |      200 |      0.020 |      0.034 |         0.039 |        0.000 |        0.069 |        0.034 |
| distilgpt2 zero-shot                   | Lab 6     |      200 |      0.010 |      0.023 |         0.019 |        0.000 |        0.069 |        0.000 |

Each model is shown in the setting its Module Lab used (class weights only for the feedforward network). Every trained model was also run in the other setting:

| Model | Macro-F1 no weights → weighted | Gain [95% CI] | Bearish recall | Neutral recall |
|---|:-:|:-:|:-:|:-:|
| TF-IDF + LogReg | 0.644 → **0.699** | +0.056 [+0.030, +0.080] | 34% → 62% | 97% → 84% |
| Feedforward NN (Adam) | 0.603 → **0.687** | +0.085 [+0.058, +0.112] | 25% → 57% | 96% → 83% |
| Feedforward NN (SGD) | 0.659 → **0.714** | +0.055 [+0.035, +0.076] | 35% → 55% | 94% → 88% |
| GloVe avg + LogReg | 0.577 → **0.591** | +0.014 [-0.011, +0.038] | 29% → 61% | 92% → 72% |
| GloVe avg + LogReg (clean tokens) | 0.586 → **0.618** | +0.033 [+0.008, +0.059] | 30% → 62% | 93% → 74% |
| LSTM (Keras) | 0.715 → **0.724** | +0.010 [-0.007, +0.027] | 52% → 56% | 89% → 87% |
| LSTM (PyTorch) | 0.616 → **0.682** | +0.066 [+0.040, +0.091] | 27% → 56% | 90% → 83% |
| Transformer from scratch (lab spec) | 0.707 → **0.692** | -0.015 [-0.036, +0.007] | 50% → 66% | 87% → 77% |
| Transformer from scratch + pos. emb. | 0.661 → **0.681** | +0.020 [-0.004, +0.045] | 50% → 43% | 82% → 83% |
| Transformer + pos. emb., Pre-LN | 0.675 → **0.713** | +0.037 [+0.015, +0.060] | 68% → 51% | 82% → 89% |
| DistilBERT fine-tuned | 0.812 → **0.810** | -0.002 [-0.015, +0.010] | 72% → 81% | 91% → 87% |

![comparison](results/figures/fig1_model_comparison.png)

**Main findings** (details in the final report):

1. **Fine-tuned DistilBERT wins clearly** (macro-F1 0.812, +0.10 over the best from-scratch model; paired bootstrap 95% CI [+0.07, +0.12]). The gain is largest on the minority *bearish* class (F1 0.73 vs ≤ 0.60).
2. **Every model trained from scratch lands at ≈0.71 macro-F1** (SGD feedforward, LSTM, Transformer) despite very different architectures: with ~7k tweets the data, not the architecture, sets the ceiling.
3. **Class weights help only models that collapse toward "neutral".** Every trained model was run with and without balanced class weights. The bag-of-words models and the PyTorch LSTM recover only 25–35% of bearish tweets unweighted, and weighting adds +0.03 to +0.09 macro-F1. The Keras LSTM, the Transformers and DistilBERT already recover 50–72%, and weighting changes their macro-F1 by less than the seed spread (it only trades neutral precision for bearish recall, e.g. DistilBERT bearish recall 72% → 81%). Most of the feedforward network's lead over the unweighted baseline was its class weights; with every model weighted, the from-scratch models still sit at 0.68–0.72 and DistilBERT leads the weighted LSTM by +0.086.
4. **Word order barely matters here.** The lab-spec Transformer has no positional encoding, so it is provably order-blind (shuffling words changes 0% of its predictions) — and it still matches the LSTM. Adding positional embeddings did not help.
5. **Averaged GloVe is the only representation worse than the baseline** (0.577); better tokenization raises GloVe coverage from 78% to 95% but gains only one point.
6. **Tokenization matters for stability.** Mapping URLs, cashtags and numbers to `<url>` / `<ticker>` / `<num>` (notebook 04) keeps the LSTM stable: without the placeholders, unknown test tokens rise from 12% to 18% and 2 of 3 seeds stop predicting *bearish*, cutting mean macro-F1 from 0.712 to 0.574 (`results/placeholder_ablation.csv`).
7. **Prompting/RAG:** distilgpt2 (not instruction-tuned) fails outright. Instruction-tuned Qwen2.5-1.5B reaches 0.756 macro-F1 zero-shot with no labelled data, but few-shot (0.705) and RAG (0.511) make it *worse*; retrieval alone (5-NN vote) is a reasonable 0.614. For the planned sentiment pipeline this argues for a fine-tuned classifier for labelling and an LLM + RAG layer for explanation.

## Dependencies

Python 3.10; exact versions in [`requirements.txt`](requirements.txt): numpy, pandas, scikit-learn,
matplotlib, TensorFlow/Keras (notebooks 02, 04, 05), PyTorch + Hugging Face `transformers`/`datasets`/
`accelerate` (04, 06, 07), Jupyter/nbconvert.

## Notes on changes from the submitted labs

The notebooks here are cleaned re-implementations of the six Module Labs (originals in
`original_labs/`). Four evaluation inconsistencies were fixed so every number is comparable: DistilBERT
had been scored with weighted instead of macro F1; Lab 5 used the test set for early stopping; Lab 2's
early-stopping callback was never passed to `fit()`; unparseable LLM answers defaulted to "bearish".
The final report (§3.7, Appendix A) lists the submitted vs. re-run numbers.
