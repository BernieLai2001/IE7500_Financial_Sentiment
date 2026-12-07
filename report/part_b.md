## 3. Methods

All models are evaluated on the identical 1,909-tweet test set with the same metric code
(`src/common.py`): accuracy, macro-F1 (headline), weighted F1 and per-class F1. Neural models are
seeded (seed 42); the two small from-scratch sequence models were additionally re-trained with
seeds 7 and 123 to measure run-to-run variance. Every trained model is run both with and without
balanced class weights (n / (3·n_class) from the training labels: bearish ≈2.2, bullish ≈1.66, neutral
≈0.51; §5.3); the subsections describe the setting each lab used. Each subsection names the notebook that implements it.

### 3.1 TF-IDF + logistic regression baseline (Module Lab 1 · `01_tfidf_baseline_ngram`)

Each tweet becomes a sparse TF-IDF vector over unigrams (scikit-learn `TfidfVectorizer`, English
stop words removed, fitted on the training set only: 17,598 features). A multinomial logistic
regression (L2, C = 1, no class weights) maps it to the three classes. The lab also built a bigram
language model with add-one smoothing — its test perplexity of about 11,300 is a direct symptom of the
sparse, singleton-heavy vocabulary — and a 3-topic NMF model, both used here only for data
understanding. Inspecting the per-class coefficients is the cheapest interpretability tool in the
project: the bearish weights are *misses, lower, downgraded, falls, cut, weak*; the bullish weights are *bullish, beats, raised, positive, rises, higher*. Module Lab 1 had planned
class weights but the baseline never used them; the weighted version is in §5.3.

### 3.2 Feedforward neural network (Module Lab 2 · `02_feedforward_network`)

The same TF-IDF vectors feed a network with one hidden layer of 128 ReLU units, dropout 0.5, L2
weight penalty 10⁻³ and a 3-way softmax, trained with sparse categorical cross-entropy, batch size 32
and balanced class weights. Because the input is ≈16k-dimensional, the
hidden layer alone has ≈2.1M parameters for ≈6.9k training tweets, so regularisation and early
stopping (validation loss, patience 5, best weights restored) are essential. As the lab required, two
optimizers were compared on the identical network: **Adam** (lr 10⁻³) and plain **SGD** (lr 0.05). 

### 3.3 Static embeddings: averaged GloVe (Module Lab 3 · `03_glove_embeddings`)

Each tweet is represented by the **mean of its words' pretrained GloVe vectors** (glove.6B, 100-d,
trained on Wikipedia + Gigaword); unknown words are skipped, an all-unknown tweet maps to the zero
vector. The classifier is again logistic regression, so the only change from the baseline is the
representation — sparse, corpus-specific and high-dimensional versus dense, general-domain and
100-dimensional. Two tokenizations are compared: the lab's lowercase whitespace split, and a
cleaner one that removes URLs, strips `$` from cashtags and separates punctuation.

### 3.4 LSTM (Module Lab 4 · `04_lstm`)

Tweets are converted to padded integer sequences with a hand-built vocabulary (Section 2: `<url>`,
`<ticker>`, `<num>` placeholders, min frequency 2, index 0 = padding, 1 = unknown; 12% of test tokens
are unknown) and `max_len = 21`. The main model (Keras) is a 32-d embedding learned from scratch with
padding masked, an LSTM with 32 units (input and recurrent dropout 0.2), and a dense layer on the
**final hidden state** only. Adam, batch 32, up to 20 epochs with early stopping (patience 2). The
lab's second implementation in PyTorch (packed sequences so the final state is taken at each tweet's
true last token, dropout 0.3, best of 25 epochs by validation loss) is also reported.

### 3.5 Transformer from scratch (Module Lab 5 · `05_transformer_from_scratch`)

Keras `TextVectorization` (vocabulary 6,000, length 21) → 16-d token embedding → **two Transformer
blocks** (multi-head self-attention with 2 heads, a 16-unit feedforward sublayer, residual
connections, LayerNorm, dropout 0.1) → global average pooling over positions → dense 20 → softmax;
≈102k parameters, 94% of them in the embedding table. The block given in the lab normalises *after*
each residual addition (Post-LN). Because the lab's specified model has **no positional encoding**,
I trained three variants with three seeds each: **A** exactly as specified; **B** with a learned
positional embedding added to the token embedding; **C** = B with Pre-LN blocks (`x + Sublayer(LN(x))`,
plus a final LayerNorm), the ordering derived in lecture. Training: Adam, batch 32, early stopping on
validation loss (patience 2, up to 15 epochs).

### 3.6 Fine-tuned pretrained model vs. prompting vs. RAG (Module Lab 6 · `06_finetune_prompting_rag`)

**Fine-tuning.** `distilbert-base-uncased` (66M parameters, pretrained on BooksCorpus + English
Wikipedia) with a freshly initialised classification head; all weights are updated for 3 epochs with
learning rate 2·10⁻⁵, batch size 16, WordPiece tokenization truncated at 128 tokens and dynamic
padding (Hugging Face `Trainer`). The small learning rate and few epochs are deliberate: the goal
is to *adapt* pretrained representations, not overwrite them. The class-weighted run (`06b_distilbert_class_weighted`)
changes only the loss, via a `Trainer` subclass with weighted cross-entropy.

**Prompting** (no weight updates) used `distilgpt2` (82M parameters, a causal LM that is *not*
instruction-tuned) with greedy decoding and the lab's three prompt templates: zero-shot, few-shot
(one labelled training example per class) and chain-of-thought ("think step by step"), on the first
200 test tweets. The first class name in the generated answer is the prediction; an answer
containing no class name counts as wrong.

**RAG.** For each tweet the 3 most similar *labelled training tweets* (TF-IDF cosine similarity —
sparse retrieval) are inserted into the prompt as context. To separate the retriever from the
generator, a **retrieval-only** baseline classifies every test tweet by majority vote of its 5
nearest training tweets, with no language model.

**Extension: instruction-tuned LLM** (`07_extension_instruct_llm_rag`). Because distilgpt2 cannot
follow instructions, the prompting/RAG comparison was repeated with **Qwen2.5-1.5B-Instruct** on the
first 500 test tweets (the full set takes about an hour on a laptop GPU): a system prompt defining the
three classes, then zero-shot, few-shot (6 random training examples, 2 per class) or RAG (6 most similar
training tweets with their labels). The label is the parsed greedy answer (≥ 99% of answers were a
valid class); a probability per class — the quantity a crowd-sentiment index would aggregate — is read
from the first generated token, summing every spelling of each label's first token. That detail
matters: the model writes "bullish" as the tokens *b + ull + ish* rather than the tokenizer's canonical
*bull + ish*, and a first version that scored only canonical tokens missed almost all bullish answers.

### 3.7 Changes relative to the submitted Module Labs

No lab result is missing — all six Module Labs were completed — but re-running them side by side
exposed four inconsistencies that would have made the comparison table unfair. They were fixed for this report:

1. **Metric mismatch (Lab 6).** DistilBERT's 0.862 "F1" was *weighted* F1; every other lab reported
   *macro* F1. Weighted F1 is dominated by the easy neutral class, so this inflated the apparent gap.
2. **Test-set leakage in early stopping (Lab 5, and per-epoch evaluation in Lab 6).** The test set was
   passed as `validation_data`, so the test set chose the stopping epoch. All models now use a validation
   split from the training data.
3. **Early stopping not applied (Lab 2).** The Keras `EarlyStopping` callback was created but never
   passed to `fit()`; the network trained for all 100 epochs.
4. **Unparseable LLM outputs (Lab 6)** silently defaulted to "bearish"; they now count as errors,
   and the evaluation sample grew from 30 to 200 tweets (with 30, one tweet moves accuracy by 3.3 points).

Appendix A lists the original lab numbers next to the re-run numbers; apart from the corrected
items they agree within about one point.
