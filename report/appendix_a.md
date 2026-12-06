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
