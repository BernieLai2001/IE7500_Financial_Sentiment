| model                                             | lab       | family                   |   n_eval |   accuracy |   macro_f1 |   weighted_f1 |   f1_bearish |   f1_bullish |   f1_neutral |
|:--------------------------------------------------|:----------|:-------------------------|---------:|-----------:|-----------:|--------------:|-------------:|-------------:|-------------:|
| DistilBERT fine-tuned                             | Lab 6     | Pretrained / fine-tuned  |     1909 |      0.86  |      0.812 |         0.859 |        0.732 |        0.794 |        0.91  |
| DistilBERT fine-tuned (class-weighted)            | Lab 6     | Pretrained / fine-tuned  |     1909 |      0.851 |      0.81  |         0.854 |        0.737 |        0.793 |        0.9   |
| Qwen2.5-1.5B-Instruct zero-shot                   | Extension | Pretrained / prompted    |      500 |      0.784 |      0.756 |         0.79  |        0.673 |        0.764 |        0.83  |
| LSTM (Keras, class-weighted)                      | Lab 4     | Sequence / from scratch  |     1909 |      0.796 |      0.724 |         0.796 |        0.605 |        0.696 |        0.871 |
| LSTM (Keras)                                      | Lab 4     | Sequence / from scratch  |     1909 |      0.796 |      0.715 |         0.793 |        0.57  |        0.7   |        0.873 |
| Feedforward NN (SGD)                              | Lab 2     | Sparse / neural          |     1909 |      0.793 |      0.714 |         0.79  |        0.603 |        0.668 |        0.872 |
| Transformer C (class-weighted)                    | Lab 5     | Attention / from scratch |     1909 |      0.795 |      0.713 |         0.791 |        0.595 |        0.668 |        0.875 |
| Transformer from scratch (lab spec)               | Lab 5     | Attention / from scratch |     1909 |      0.79  |      0.707 |         0.788 |        0.562 |        0.685 |        0.872 |
| Qwen2.5-1.5B-Instruct few-shot (6 ex.)            | Extension | Pretrained / prompted    |      500 |      0.726 |      0.705 |         0.737 |        0.622 |        0.723 |        0.77  |
| TF-IDF + LogReg (class-weighted)                  | Lab 1     | Sparse / linear          |     1909 |      0.772 |      0.699 |         0.775 |        0.588 |        0.65  |        0.858 |
| Transformer A (class-weighted)                    | Lab 5     | Attention / from scratch |     1909 |      0.749 |      0.692 |         0.759 |        0.575 |        0.669 |        0.83  |
| Feedforward NN (Adam)                             | Lab 2     | Sparse / neural          |     1909 |      0.763 |      0.687 |         0.766 |        0.567 |        0.643 |        0.852 |
| LSTM (PyTorch, class-weighted)                    | Lab 4     | Sequence / from scratch  |     1909 |      0.763 |      0.682 |         0.768 |        0.529 |        0.659 |        0.858 |
| Transformer B (class-weighted)                    | Lab 5     | Attention / from scratch |     1909 |      0.764 |      0.681 |         0.766 |        0.54  |        0.646 |        0.856 |
| Transformer + pos. emb., Pre-LN                   | Lab 5     | Attention / from scratch |     1909 |      0.753 |      0.675 |         0.762 |        0.555 |        0.615 |        0.856 |
| Transformer from scratch + pos. emb.              | Lab 5     | Attention / from scratch |     1909 |      0.75  |      0.661 |         0.754 |        0.503 |        0.629 |        0.852 |
| Feedforward NN (SGD, no class weights)            | Lab 2     | Sparse / neural          |     1909 |      0.782 |      0.659 |         0.763 |        0.478 |        0.628 |        0.873 |
| TF-IDF + LogReg                                   | Lab 1     | Sparse / linear          |     1909 |      0.776 |      0.644 |         0.75  |        0.473 |        0.594 |        0.863 |
| GloVe avg + LogReg (clean tokens, class-weighted) | Lab 3     | Dense static             |     1909 |      0.694 |      0.618 |         0.71  |        0.49  |        0.554 |        0.811 |
| LSTM (PyTorch)                                    | Lab 4     | Sequence / from scratch  |     1909 |      0.759 |      0.616 |         0.742 |        0.368 |        0.611 |        0.871 |
| Retrieval only: 5-NN vote (no LLM)                | Lab 6     | Retrieval                |     1909 |      0.729 |      0.614 |         0.723 |        0.434 |        0.569 |        0.839 |
| Feedforward NN (Adam, no class weights)           | Lab 2     | Sparse / neural          |     1909 |      0.759 |      0.603 |         0.727 |        0.379 |        0.574 |        0.856 |
| GloVe avg + LogReg (class-weighted)               | Lab 3     | Dense static             |     1909 |      0.667 |      0.591 |         0.683 |        0.489 |        0.496 |        0.788 |
| GloVe avg + LogReg (clean tokens)                 | Lab 3     | Dense static             |     1909 |      0.737 |      0.586 |         0.712 |        0.386 |        0.523 |        0.848 |
| GloVe avg + LogReg                                | Lab 3     | Dense static             |     1909 |      0.731 |      0.577 |         0.706 |        0.369 |        0.52  |        0.843 |
| Qwen2.5-1.5B-Instruct + RAG (k=6)                 | Extension | Pretrained / prompted    |      500 |      0.498 |      0.511 |         0.518 |        0.431 |        0.59  |        0.512 |
| distilgpt2 few-shot (3 ex.)                       | Lab 6     | Pretrained / prompted    |      200 |      0.285 |      0.152 |         0.133 |        0     |        0.439 |        0.018 |
| distilgpt2 + RAG (k=3)                            | Lab 6     | Pretrained / prompted    |      200 |      0.03  |      0.079 |         0.053 |        0.108 |        0.129 |        0     |
| distilgpt2 chain-of-thought                       | Lab 6     | Pretrained / prompted    |      200 |      0.02  |      0.034 |         0.039 |        0     |        0.069 |        0.034 |
| distilgpt2 zero-shot                              | Lab 6     | Pretrained / prompted    |      200 |      0.01  |      0.023 |         0.019 |        0     |        0.069 |        0     |