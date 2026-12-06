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
top of it, to explain and summarise *why* crowd sentiment moved. Finally, the Transformer
shuffling test taught me to question what a model actually uses: the model I built in Module Lab 5
could not see word order at all, and it still matched the LSTM. That is something I only discovered
because I had the LSTM, the bag-of-words baseline and the Transformer next to each other on the same problem.
