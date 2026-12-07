## 4. Results

Table 2 is the consolidated comparison: every technique, every variant, on the same 1,909-tweet test
set, sorted by macro-F1. The 95% intervals come from 1,000 bootstrap resamples of the test set.

| Model | Lab | Accuracy | **Macro-F1** | 95% CI | Weighted F1 | F1 bearish | F1 bullish | F1 neutral |
|---|:-:|---:|---:|:-:|---:|---:|---:|---:|
| DistilBERT fine-tuned | 6 | 0.860 | **0.812** | 0.79–0.83 | 0.859 | 0.732 | 0.794 | 0.910 |
| LSTM (Keras) | 4 | 0.796 | **0.715** | 0.69–0.74 | 0.793 | 0.570 | 0.700 | 0.873 |
| Feedforward NN (SGD) | 2 | 0.793 | **0.714** | 0.69–0.74 | 0.790 | 0.603 | 0.668 | 0.872 |
| Transformer from scratch (lab spec) | 5 | 0.790 | **0.707** | 0.68–0.73 | 0.788 | 0.562 | 0.685 | 0.872 |
| Feedforward NN (Adam) | 2 | 0.763 | **0.687** | 0.66–0.71 | 0.766 | 0.567 | 0.643 | 0.852 |
| Transformer + pos. emb., Pre-LN | 5 | 0.753 | **0.675** | 0.65–0.70 | 0.762 | 0.555 | 0.615 | 0.856 |
| Transformer from scratch + pos. emb. | 5 | 0.750 | **0.661** | 0.64–0.68 | 0.754 | 0.503 | 0.629 | 0.852 |
| TF-IDF + LogReg | 1 | 0.776 | **0.644** | 0.62–0.67 | 0.750 | 0.473 | 0.594 | 0.863 |
| LSTM (PyTorch) | 4 | 0.759 | **0.616** | 0.59–0.64 | 0.742 | 0.368 | 0.611 | 0.871 |
| Retrieval only: 5-NN vote (no LLM) | 6 | 0.729 | **0.614** | 0.59–0.64 | 0.723 | 0.434 | 0.569 | 0.839 |
| GloVe avg + LogReg (clean tokens) | 3 | 0.737 | **0.586** | 0.56–0.61 | 0.712 | 0.386 | 0.523 | 0.848 |
| GloVe avg + LogReg | 3 | 0.731 | **0.577** | 0.55–0.61 | 0.706 | 0.369 | 0.520 | 0.843 |
| *Always "neutral" (reference)* | – | 0.646 | 0.262 | – | 0.507 | 0.000 | 0.000 | 0.785 |

: Table 2. Consolidated comparison on the full 1,909-tweet test set (sorted by macro-F1), each in the setting its Module Lab used (class weights only for the feedforward network; with/without-weights pairs are in Table 4). Same split and metric code throughout; neural models are seed 42.

![Figure 1. Accuracy and macro-F1 of every technique evaluated on the full test set (the prompting runs, scored on subsets, are in Figure 3), with 95% bootstrap intervals for macro-F1; each model in the setting its lab used (class-weighting variants: Table 4). The dashed line is the TF-IDF baseline's macro-F1.](../../results/figures/fig1_model_comparison.png){width=58%}

Three results stand out. **(1) Fine-tuned DistilBERT is the clear winner** — macro-F1 0.812 and
accuracy 0.860, ten points of macro-F1 above the best model trained from scratch. A paired bootstrap
puts its gain over the Keras LSTM at +0.097 macro-F1 (95% CI [+0.074, +0.121]) and over the
baseline at +0.169; in no resample is the gain ≤ 0. **(2) Every neural model trained from
scratch lands in the same narrow band**: SGD feedforward 0.714, LSTM 0.715, Transformer 0.707 — despite
having completely different inductive biases (bag of words, sequential recurrence, attention). Their
pairwise differences are well inside the bootstrap noise and the seed-to-seed spread (Transformer A:
0.699 ± 0.018 over three seeds; LSTM 0.712 ± 0.002). Together they beat the TF-IDF baseline by about seven points of macro-F1 (LSTM vs baseline:
+0.072, CI [+0.045, +0.099]) — **but most of that gap is class weighting**: the same
baseline with balanced class weights scores 0.699, and with every model class-weighted the from-scratch band stays at 0.68–0.72 (§5.3). **(3) Averaged
GloVe embeddings are the only representation worse than the baseline** (0.577), and cleaning the
tokenization raised GloVe coverage from 78% to 95% of tokens but gained only one point.

![Figure 2. Per-class F1 for one representative of each Module Lab. Most of the differences between models are on the two minority classes.](../../results/figures/fig2_per_class_f1.png){width=62%}

Figure 2 shows *where* the differences come from. All models classify the majority neutral class
about equally well (F1 0.84–0.91). The ranking is decided on **bearish** tweets, the smallest and most
decision-relevant class: F1 0.47 for the baseline, 0.56–0.60 for the from-scratch neural models and
0.73 for DistilBERT. Figure 4 (Appendix B) shows the baseline sending 55% of bearish tweets to
"neutral", against 20% for DistilBERT.

**Prompting and RAG** (Table 3, Figure 3). Prompting the non-instruction-tuned distilgpt2 fails
outright: in zero-shot, chain-of-thought and RAG mode it continues the text instead of answering, and
93–98% of its outputs contain no class name at all; with few-shot examples it always produces a label,
but "bullish" for 199 of 200 tweets. The instruction-tuned Qwen2.5-1.5B-Instruct is a different
picture. **Zero-shot, with no labelled examples at all, it reaches 0.756 macro-F1** on the first 500
test tweets — above the LSTM (0.708) and the TF-IDF baseline (0.671) on the same tweets, though the gain
over the LSTM (+0.047, 95% CI [−0.009, +0.102]) is not statistically reliable — and still clearly below
fine-tuned DistilBERT (0.829 on the same tweets; gap +0.073, CI [+0.027, +0.119]). Adding examples to
the prompt made it *worse*: few-shot 0.705 and RAG 0.511, the latter because it labels half of all
neutral tweets bearish even when all six retrieved neighbours are labelled neutral (checked by hand).
The retrieval component on its own, by contrast, is strong: a 5-nearest-neighbour vote over
TF-IDF-retrieved training tweets, with no language model, reaches 0.614 macro-F1 on the full test set.

| Evaluated on | Model | Accuracy | **Macro-F1** | F1 bearish | F1 bullish | F1 neutral |
|---|---|---:|---:|---:|---:|---:|
| first 200 | DistilBERT fine-tuned | 0.850 | **0.824** | 0.750 | 0.839 | 0.884 |
| first 200 | distilgpt2 zero-shot | 0.010 | **0.023** | 0.000 | 0.069 | 0.000 |
| first 200 | distilgpt2 few-shot (3 ex.) | 0.285 | **0.152** | 0.000 | 0.439 | 0.018 |
| first 200 | distilgpt2 chain-of-thought | 0.020 | **0.034** | 0.000 | 0.069 | 0.034 |
| first 200 | distilgpt2 + RAG (k=3) | 0.030 | **0.079** | 0.108 | 0.129 | 0.000 |
| first 500 | TF-IDF + LogReg | 0.774 | **0.671** | 0.549 | 0.608 | 0.857 |
| first 500 | LSTM (Keras) | 0.784 | **0.708** | 0.559 | 0.695 | 0.871 |
| first 500 | Retrieval only: 5-NN vote (no LLM) | 0.734 | **0.643** | 0.456 | 0.637 | 0.835 |
| first 500 | DistilBERT fine-tuned | 0.862 | **0.829** | 0.758 | 0.825 | 0.903 |
| first 500 | Qwen2.5-1.5B-Instruct zero-shot | 0.784 | **0.756** | 0.673 | 0.764 | 0.830 |
| first 500 | Qwen2.5-1.5B-Instruct few-shot (6 ex.) | 0.726 | **0.705** | 0.622 | 0.723 | 0.770 |
| first 500 | Qwen2.5-1.5B-Instruct + RAG (k=6) | 0.498 | **0.511** | 0.431 | 0.590 | 0.512 |

: Table 3. Fine-tuning vs. prompting vs. retrieval, scored on exactly the same test tweets (the LLM runs were evaluated on subsets for compute reasons).

![Figure 3. Fine-tuning vs. prompting vs. retrieval. Bars show macro-F1 with 95% bootstrap intervals; n is the number of test tweets scored (prompting runs were scored on subsets).](../../results/figures/fig3_prompting_rag.png){width=54%}

## 5. Analysis & Discussion

### 5.1 Why fine-tuned DistilBERT wins: what pretraining adds that 7,000 tweets cannot

The from-scratch models face the problem the bigram model exposed in Module Lab 1: 70% of word
types occur once, 12% of test tokens are unknown to the LSTM's vocabulary, and the embeddings must be
learned from ≈6,900 short documents. Whatever their architecture, they can only learn the meaning of
words that are frequent in *this* training set. DistilBERT starts from representations learned on
billions of words, and three things follow. First, **no word is unknown**: WordPiece splits rare
tickers, company names and misspellings into known sub-words. Second, **representations are
contextual**: *cut* in "BTIG cuts to Neutral" and in "Fed cuts rates" gets different vectors, which a
static GloVe vector or a from-scratch embedding cannot do. Third, **the pretrained model already
encodes syntax and negation**, so the few thousand labelled tweets only need to teach it *finance
polarity* (that "downgraded to Neutral" is bearish), not English. The comparison with GloVe makes
the point sharp: both use general-domain pretraining, yet GloVe is the worst model and DistilBERT the best. The
difference is **adaptation** — GloVe's vectors are frozen and averaged, so the classifier can never
re-learn that *cut* or *misses* is negative here, while fine-tuning updates every layer toward the task.
The gains concentrate on the minority classes (bearish F1 +0.13 over the best from-scratch model),
which is exactly where a small dataset gives a from-scratch model too few examples.

### 5.2 Model capacity versus dataset size

Module Lab 2 raised the capacity question and every later lab repeated the answer. The feedforward
network has ≈2.1M parameters for 6,900 tweets; with Adam it fits the training set within a few epochs
and early stopping halts it after 8, while the slower SGD trained for 50 epochs and generalised better
(0.714 vs 0.687) — faster convergence is not better generalisation. The LSTM overfits after 4–6 epochs,
the Transformer after about 4. That from-scratch models with such different architectures converge to
the same ≈0.71 macro-F1 is the strongest evidence in the project that **the ceiling is set by the data,
not by the architecture**. In Module Lab 5 I asked whether the LSTM's sequential inductive bias would
beat attention on a dataset this small. The answer is "no measurable difference": a 102k-parameter
Transformer, 94% of whose weights sit in the embedding table, is limited by the same thing as the
LSTM — how much it can learn about each word from a few occurrences.

### 5.3 Class imbalance: what do class weights buy?

With 65% neutral tweets, an unweighted loss rewards a model for defaulting to "neutral". To measure
this directly I trained every model both with and without balanced class weights (Table 4).

| Model | Macro-F1: no weights → weighted | Gain [95% CI] | Bearish recall | Neutral recall |
|---|:-:|:-:|:-:|:-:|
| TF-IDF + LogReg | 0.644 → **0.699** | +0.056 [+0.030, +0.080] | 34% → 62% | 97% → 84% |
| Feedforward NN (Adam) | 0.603 → **0.687** | +0.085 [+0.058, +0.112] | 25% → 57% | 96% → 83% |
| Feedforward NN (SGD) | 0.659 → **0.714** | +0.055 [+0.035, +0.076] | 35% → 55% | 94% → 88% |
| GloVe avg + LogReg | 0.577 → **0.591** | +0.014 [-0.011, +0.038] | 29% → 61% | 92% → 72% |
| GloVe + LogReg (clean) | 0.586 → **0.618** | +0.033 [+0.008, +0.059] | 30% → 62% | 93% → 74% |
| LSTM (Keras) | 0.715 → **0.724** | +0.010 [-0.007, +0.027] | 52% → 56% | 89% → 87% |
| LSTM (PyTorch) | 0.616 → **0.682** | +0.066 [+0.040, +0.091] | 27% → 56% | 90% → 83% |
| Transformer A (lab spec) | 0.707 → **0.692** | -0.015 [-0.036, +0.007] | 50% → 66% | 87% → 77% |
| Transformer B (+ pos. emb.) | 0.661 → **0.681** | +0.020 [-0.004, +0.045] | 50% → 43% | 82% → 83% |
| Transformer C (Pre-LN) | 0.675 → **0.713** | +0.037 [+0.015, +0.060] | 68% → 51% | 82% → 89% |
| DistilBERT fine-tuned | 0.812 → **0.810** | -0.002 [-0.015, +0.010] | 72% → 81% | 91% → 87% |

: Table 4. Every trained model without and with balanced class weights (seed 42, full test set; gain from a paired bootstrap). Seed means for the sequence models are in Table B1.

The effect depends on whether the unweighted model collapses toward the majority class. The
**bag-of-words models and the PyTorch LSTM do**: unweighted, they recover only 25–35% of bearish tweets,
and re-weighting lifts their macro-F1 by +0.03 to +0.09 (significant for all but plain-token GloVe).
The **Keras sequence models and DistilBERT do not**: they already recover 50–72% of bearish tweets, and
weighting moves their macro-F1 by less than the seed-to-seed spread (averaged over three seeds: LSTM
0.712 → 0.715; Transformers A/B/C 0.699/0.667/0.676 → 0.692/0.687/0.660; DistilBERT 0.812 → 0.810).
For them weighting only moves errors between classes (DistilBERT: bearish recall 72% → 81%, but 50
more neutral tweets flagged).

Two conclusions follow. First, the lab-setting comparison **overstated the neural gain**: most of the
feedforward network's lead over the baseline was its class weights (unweighted, the SGD network scores
0.659 vs the baseline's 0.644). With every model weighted, the from-scratch models still sit in one band
(0.68–0.72), only a little above the weighted baseline (LSTM +0.026, CI [+0.004, +0.048]; Transformer A
−0.007), so §5.2's argument that the data sets the ceiling holds. Second, the
pretraining gap is robust: weighted DistilBERT leads the weighted LSTM by +0.086 (CI [+0.061, +0.109]).
For the sentiment pipeline the weight (equivalently, a decision threshold) is a **policy choice**: a risk
monitor that must not miss bearish posts would prefer the weighted model; an index that should not
over-react the unweighted one.

### 5.4 Does word order matter for this task?

Module Labs 3–5 each asked whether word order carries information that bag-of-words models miss. The
Transformer experiments answer it directly. The lab-specified model has no positional encoding, so it
is mathematically **order-blind**: shuffling the words of every test tweet changed *none* of its
predictions. Yet it matches the order-aware LSTM. Adding learned positional embeddings made the model
order-sensitive (7–9% of predictions change under shuffling) but not better (0.667–0.677 vs 0.699 mean
over seeds), and its macro-F1 on shuffled tweets is within 0.002 of the unshuffled score. On this
dataset, sentiment is carried mostly by **which** words appear (*downgraded*, *misses*, *beats*,
*raises*) rather than how they are arranged — consistent with the headline-style, news-wire nature of
the corpus. Even with both class-weighted, the LSTM leads the TF-IDF model by only +0.026 (CI [+0.004, +0.048]),
too little to credit much to sequence modelling. Post-LN vs Pre-LN made no reliable difference (0.667 vs 0.677); Pre-LN's benefit is stability in deep stacks, which two blocks do not need.

### 5.5 Prompting and RAG: the generator, not the retriever, was the bottleneck

The original Module Lab 6 concluded that RAG "did not really benefit" this task. Splitting RAG into its
two parts gives a more precise answer. The **retriever works**: the labelled neighbours it finds are
informative enough that a majority vote over them alone scores 0.614 macro-F1. The **generator** was
the problem — distilgpt2 was never trained to follow instructions, so it cannot use any prompt
format, and its Lab 6 "results" mostly measured how often a parser happened to find a class name.
The Qwen results separate two things pretraining can provide. *Instruction tuning plus general
knowledge* is worth a lot: zero-shot Qwen, given only a one-sentence definition of each class, matches
or beats every model trained from scratch on 6,900 labelled tweets — direct evidence that most of what
those models learn is already "in there" in a large pretrained model. But a 1.5B model **could not use
in-context examples**: each added example lowered its score, and with six retrieved neighbours it
ignored even unanimous neutral labels and drifted toward "bearish". Lab 6's question whether few-shot or CoT beats zero-shot thus gets a real null result. Even the
best prompted model stays below fine-tuning (0.756 vs 0.829 on the same 500 tweets). For this task the
relevant information is *inside* each post, so retrieved context can only help as task-specific
examples, and fine-tuning turns labelled examples into accuracy far more efficiently than a prompt
does. For the project's end goal this argues for a **hybrid**
design: a fine-tuned classifier produces the labels and probabilities, and the LLM + RAG layer is used
where it adds what the classifier cannot — explaining *why* sentiment shifted, grouping posts by
event, and answering questions over the retrieved posts.

### 5.6 Did the results match expectations?

Partly. From the start (Module Lab 1) I expected class imbalance to be the main difficulty and planned
to use macro-F1 and class weights. The first part held — every meaningful difference between models is
on the minority classes — but I applied class weights only to the feedforward network. Training every model both ways (§5.3)
showed that weights matter a lot for models that collapse toward "neutral" and hardly at all for the
others, and that this one setting explained most of the feedforward network's lead. As I suspected in Module Lab 4, a few thousand tweets limit the deep models. Four things surprised me. (i) **The size of the pretraining gap**: I had no prior on DistilBERT,
and ten points of macro-F1 over everything else is much larger than any architectural change produced.
(ii) **Word order barely matters** — I expected the LSTM's and Transformer's advantage to come from
order, and the shuffling test showed it does not. (iii) **Implementation and evaluation details move
numbers as much as model choice**: the same LSTM scored 0.715 in Keras and 0.616 in PyTorch (0.724 vs 0.682 once both are class-weighted), and the
originally reported DistilBERT F1 (0.862) was weighted rather than macro F1; on a common metric the
gap to the other models is still large, but the comparison had to be fixed to be valid. (iv) **Prompting cut
both ways**: an instruction-tuned 1.5B model with zero labelled examples matched my from-scratch models,
which I did not expect, yet giving it examples or retrieved context made it worse, which contradicts the
intuition that more context always helps.

## 6. Limitations & Future Work

**Limitations.** (1) *Domain of the data.* Much of the corpus is news-wire headlines (analyst actions,
earnings) rather than the opinionated, sarcastic, emoji-heavy posts of retail investors on StockTwits,
Reddit or X; results may overstate performance on true investor commentary. (2) *One split, one
dataset.* All numbers come from a single 80/20 split (kept unstratified for continuity with Module
Lab 1); with 285 bearish test tweets, differences below ≈3 points of macro-F1 are not reliable (Table 2
intervals). (3) *Limited tuning.* Hyperparameters followed the lab specifications; neither the
from-scratch models nor DistilBERT were systematically tuned, so the from-scratch band is a lower
bound. (4) *LLM evaluation on subsets*, and only one prompt wording per strategy.

**Future work, in the order I would do it.**

1. **Domain-pretrained encoders.** Fine-tune a model pretrained on financial text (e.g. FinBERT or a
   finance-tweet BERT) and a larger general model (RoBERTa-base), with a small learning-rate/epoch
   search on the validation split. Section 5.1 suggests the gain comes from pretraining, so
   pretraining closer to the domain is the most promising next step.
2. **Test for domain shift before deployment.** Evaluate on the dataset's held-out `sent_valid.csv`
   (2,388 tweets, unused this term) and on a hand-labelled sample of real StockTwits/Reddit posts, and
   report per-source macro-F1 — this decides whether the classifier can be trusted outside news headlines.
3. **Calibrated probabilities and a validated sentiment index.** The pipeline needs probabilities, not
   just labels: calibrate them (temperature scaling), aggregate into a daily per-ticker net-sentiment
   index, and test whether the index leads or lags returns and volume (an event-study design) before
   using it for any investment decision. Notebook 07 takes the first step: over 300 random groups of
   50 tweets, an index computed from zero-shot Qwen probabilities correlates only 0.67 with the index
   computed from the true labels — a sign that per-post errors do *not* simply average out, and the
   same check should be run on the fine-tuned model's calibrated probabilities.
4. **Ingestion + RAG pipeline.** Stream posts per cashtag, de-duplicate re-posted headlines (one
   headline can appear dozens of times and would otherwise dominate the index), classify with the
   fine-tuned model, and store posts in a **dense** vector index (sentence embeddings rather than this
   project's TF-IDF retrieval) so an instruction-tuned LLM can retrieve and summarise the posts behind a
   sentiment move. Because the retrieved texts are untrusted social-media content, the LLM layer must be
   hardened against **prompt injection** (posts that contain instructions to the model): treat retrieved
   text as data, restrict the model to labelling/summarising, and spot-check outputs by hand.

## 7. Individual Reflection — Kaiyuan Lai

Studying one technique per week, each method looked like an upgrade on the last. Putting all of them
on the same dataset, split and metric showed me something different: **the data decided more than
the architecture did.** A feedforward network, an LSTM and a Transformer, three very different ideas
about how to read text, all ended up at about 0.71 macro-F1, and the only large jump came from
something none of them could learn from 7,000 tweets: pretrained knowledge of language, adapted with
fine-tuning. I would not have believed "capacity versus dataset size" as strongly from a lecture as I
do after watching five models hit the same ceiling.

The second lesson was about **experimental discipline**. Re-running the labs side by side surfaced
mistakes I had not noticed week to week: one lab reported weighted F1 while all the others reported
macro-F1, one used the test set for early stopping, one created an early-stopping callback and never
used it, and my LLM parser counted "no answer" as "bearish". Each looked harmless alone, but together
they would have made the comparison wrong. I also found a subtle bug in my own extension: the
instruction-tuned LLM writes "bullish" with different tokens than the tokenizer's canonical spelling,
which silently hid most bullish predictions until I inspected the raw outputs. A shared evaluation
module, a validation split that never touches the test set, and checking raw model outputs by hand are
now habits, not afterthoughts.

Third, the side-by-side view changed how I think about my end goal. I started the term planning to
build the sentiment system around an LLM with RAG. The results show that, for labelling each post, a
small fine-tuned model is far more accurate and far cheaper; the LLM and retrieval are better used on
top of it, to explain and summarise *why* crowd sentiment moved. Finally, the shuffling test taught me to question what a model actually uses: my Module Lab 5 Transformer could not see word order at all and still matched the LSTM — something I only saw because the models sat side by side.

## References

* Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
* Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8).
* Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
* Pennington, J., Socher, R., & Manning, C. (2014). GloVe: Global vectors for word representation. *EMNLP*.
* Qwen Team (2024). Qwen2.5 technical report. *arXiv:2412.15115*.
* Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT. *arXiv:1910.01108*.
* Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
* Xiong, R., et al. (2020). On layer normalization in the Transformer architecture. *ICML*.
* zeroshot (2022). Twitter Financial News Sentiment dataset. Hugging Face Hub, `zeroshot/twitter-financial-news-sentiment`.

<div class="pagebreak"></div>

## Appendix A — Original Module Lab results vs. the consolidated re-run

| Technique (Module Lab) | Submitted lab: Acc / F1 | Re-run: Acc / macro-F1 | What changed |
|---|---|---|---|
| TF-IDF + LogReg (1) | 0.776 / 0.644 | 0.776 / 0.644 | identical |
| Feedforward, Adam (2) | 0.771 / 0.694 | 0.763 / 0.687 | early stopping now actually applied; validation split stratified |
| Feedforward, SGD (2) | 0.788 / 0.705 | 0.793 / 0.714 | same network, early stopping applied |
| GloVe avg + LogReg (3) | 0.732 / 0.578 | 0.731 / 0.577 | `max_iter` raised so the solver converges |
| LSTM, Keras (4) | 0.796 / 0.716 | 0.796 / 0.715 | explicit stratified validation split |
| LSTM, PyTorch (4) | 0.774 / 0.649 | 0.759 / 0.616 | vocabulary built from the 90% training part only |
| Transformer from scratch (5) | 0.803 / 0.720 | 0.790 / 0.707 | test set no longer used for early stopping |
| DistilBERT fine-tuned (6) | 0.862 / 0.862 (weighted F1) | 0.860 / 0.812 (weighted F1 0.859) | metric now macro-F1, like every other row; validation split for per-epoch eval |
| distilgpt2 zero-shot (6) | 0.100 / 0.061 (n=30) | 0.010 / 0.023 (n=200) | unparseable answers count as wrong instead of "bearish" |
| distilgpt2 few-shot (6) | 0.367 / 0.244 (n=30) | 0.285 / 0.152 (n=200) | as above |
| distilgpt2 chain-of-thought (6) | 0.133 / 0.098 (n=30) | 0.020 / 0.034 (n=200) | as above |
| distilgpt2 + RAG (6) | 0.100 / 0.061 (n=30) | 0.030 / 0.079 (n=200) | as above |

: Table A1. Submitted Module Lab numbers vs. the consolidated re-run. Where nothing was corrected the re-run reproduces the lab within about one point; the higher original prompting accuracies came mostly from unparseable outputs being counted as "bearish".

## Appendix B — Confusion matrices and seed variance

![Figure 4. Confusion matrices (counts and row-normalised share) for the TF-IDF baseline and fine-tuned DistilBERT.](../../results/figures/fig4_confusion.png){width=80%}

| Model | Macro-F1 per seed (42 / 7 / 123) | Mean ± std | Epochs | Predictions changed when words are shuffled | Macro-F1 on shuffled tweets |
|---|---|---|---|---:|---:|
| LSTM (Keras) | 0.715 / 0.711 / 0.710 | 0.712 ± 0.002 | 6, 4, 5 | – | – |
| Transformer A (lab spec, no positions, Post-LN) | 0.707 / 0.679 / 0.713 | 0.699 ± 0.018 | 4, 4, 4 | 0.0% | 0.707 |
| Transformer B (+ positional emb., Post-LN) | 0.661 / 0.640 / 0.700 | 0.667 ± 0.031 | 4, 4, 4 | 6.7% | 0.659 |
| Transformer C (+ positional emb., Pre-LN) | 0.675 / 0.666 / 0.688 | 0.677 ± 0.011 | 4, 4, 4 | 8.6% | 0.673 |
| LSTM (Keras), class-weighted | 0.724 / 0.714 / 0.707 | 0.715 ± 0.009 | 4, 5, 5 | – | – |
| Transformer A, class-weighted | 0.692 / 0.684 / 0.702 | 0.692 ± 0.009 | 4, 4, 4 | – | – |
| Transformer B, class-weighted | 0.681 / 0.703 / 0.678 | 0.687 ± 0.014 | 4, 4, 4 | – | – |
| Transformer C, class-weighted | 0.713 / 0.672 / 0.595 | 0.660 ± 0.060 | 5, 4, 3 | – | – |

: Table B1. Seed variance of the from-scratch sequence models, without and with class weights, and the word-order test (seed-42 models; words inside each test tweet randomly permuted).
