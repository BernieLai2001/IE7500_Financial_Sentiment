import json, re, sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1]
res = R / "results"
recs = {json.loads(p.read_text())["key"]: json.loads(p.read_text()) for p in (res / "metrics").glob("*.json")}
ci = pd.read_csv(res / "ci.csv").set_index("key")
paired = pd.read_csv(res / "paired_bootstrap.csv")
sub = pd.read_csv(res / "subset_comparison.csv")

def f(x): return f"{x:.3f}"

# ---- Table 2 (full test set)
variants = set(json.loads((res / "imbalance_variant_keys.json").read_text()))
full = [r for r in recs.values() if r["n_eval"] == 1909 and r["key"] not in variants]
full.sort(key=lambda r: -r["macro_f1"])
lines = ["| Model | Lab | Accuracy | **Macro-F1** | 95% CI | Weighted F1 | F1 bearish | F1 bullish | F1 neutral |",
         "|---|:-:|---:|---:|:-:|---:|---:|---:|---:|"]
for r in full:
    lo, hi = ci.loc[r["key"], "ci_low"], ci.loc[r["key"], "ci_high"]
    lab = r["lab"].replace("Lab ", "")
    lines.append(f"| {r['model']} | {lab} | {f(r['accuracy'])} | **{f(r['macro_f1'])}** | {lo:.2f}–{hi:.2f} | "
                 f"{f(r['weighted_f1'])} | {f(r['f1_bearish'])} | {f(r['f1_bullish'])} | {f(r['f1_neutral'])} |")
lines.append("| *Always \"neutral\" (reference)* | – | 0.646 | 0.262 | – | 0.507 | 0.000 | 0.000 | 0.785 |")
table2 = "\n".join(lines) + "\n\n: Table 2. Consolidated comparison on the full 1,909-tweet test set (sorted by macro-F1), each in the setting its Module Lab used (class weights only for the feedforward network; with/without-weights pairs are in Table 4). Same split and metric code throughout; neural models are seed 42."

# ---- Table 3 (subsets)
lines = ["| Evaluated on | Model | Accuracy | **Macro-F1** | F1 bearish | F1 bullish | F1 neutral |",
         "|---|---|---:|---:|---:|---:|---:|"]
for _, r in sub.iterrows():
    if r["subset"] == "first 200" and r["model"] in ("TF-IDF + LogReg", "LSTM (Keras)", "Retrieval only: 5-NN vote (no LLM)"):
        continue
    lines.append(f"| {r['subset']} | {r['model']} | {f(r['accuracy'])} | **{f(r['macro_f1'])}** | {f(r['f1_bearish'])} | {f(r['f1_bullish'])} | {f(r['f1_neutral'])} |")
table3 = "\n".join(lines) + "\n\n: Table 3. Fine-tuning vs. prompting vs. retrieval, scored on exactly the same test tweets (the LLM runs were evaluated on subsets for compute reasons)."

def pg(a, b):
    row = paired[(paired.A == a) & (paired.B == b)].iloc[0]
    return f"+{row.mean_gain:.3f}", f"[{row.ci_low:+.3f}, {row.ci_high:+.3f}]", row["p_gain<=0"]

g1, c1, p1 = pg("06_distilbert_ft", "04_lstm_keras")
g2, c2, p2 = pg("06_distilbert_ft", "01_tfidf_logreg")
g3, c3, p3 = pg("04_lstm_keras", "01_tfidf_logreg")
assert p1 == 0 and p2 == 0, (p1, p2)

# ---- Table 4: class weights, every trained model
imb = pd.read_csv(res / "imbalance_comparison.csv")
lines = ["| Model | Macro-F1: no weights → weighted | Gain [95% CI] | Bearish recall | Neutral recall |",
         "|---|:-:|:-:|:-:|:-:|"]
for _, r in imb.iterrows():
    nb = lambda t: t.replace(" ", "\u00a0")          # keep each cell on one line
    short = {"GloVe avg + LogReg (clean tokens)": "GloVe + LogReg (clean)",
             "Transformer from scratch (lab spec)": "Transformer A (lab spec)",
             "Transformer from scratch + pos. emb.": "Transformer B (+ pos. emb.)",
             "Transformer + pos. emb., Pre-LN": "Transformer C (Pre-LN)"}
    lines.append(f"| {short.get(r['model'], r['model'])} | {nb(f'{f(r.macro_f1_unweighted)} → ')}**{f(r.macro_f1_weighted)}** | "
                 + nb(f"{r.gain:+.3f} [{r.gain_ci_low:+.3f}, {r.gain_ci_high:+.3f}]") + " | "
                 + nb(f"{r.bearish_recall_unweighted:.0%} → {r.bearish_recall_weighted:.0%}") + " | "
                 + nb(f"{r.neutral_recall_unweighted:.0%} → {r.neutral_recall_weighted:.0%}") + " |")
table4 = "\n".join(lines) + "\n\n: Table 4. Every trained model without and with balanced class weights (seed 42, full test set; gain from a paired bootstrap). Seed means for the sequence models are in Table B1."

# ---- Appendix B: seeds + order test
sl = pd.read_csv(res / "seed_runs_lstm.csv"); st = pd.read_csv(res / "seed_runs_transformer.csv")
slw = pd.read_csv(res / "seed_runs_lstm_weighted.csv"); stw = pd.read_csv(res / "seed_runs_transformer_weighted.csv")
order = json.loads((res / "transformer_order_test.json").read_text())
names = {"A": "Transformer A (lab spec, no positions, Post-LN)", "B": "Transformer B (+ positional emb., Post-LN)",
         "C": "Transformer C (+ positional emb., Pre-LN)"}
lines = ["| Model | Macro-F1 per seed (42 / 7 / 123) | Mean ± std | Epochs | Predictions changed when words are shuffled | Macro-F1 on shuffled tweets |",
         "|---|---|---|---|---:|---:|"]
lines.append(f"| LSTM (Keras) | {' / '.join(f(x) for x in sl.macro_f1)} | {sl.macro_f1.mean():.3f} ± {sl.macro_f1.std():.3f} | {', '.join(map(str, sl.epochs))} | – | – |")
for v in "ABC":
    s = st[st.variant == v]
    o = order[v]
    lines.append(f"| {names[v]} | {' / '.join(f(x) for x in s.macro_f1)} | {s.macro_f1.mean():.3f} ± {s.macro_f1.std():.3f} | "
                 f"{', '.join(map(str, s.epochs))} | {o['predictions_changed']:.1%} | {f(o['macro_f1_shuffled'])} |")
lines.append(f"| LSTM (Keras), class-weighted | {' / '.join(f(x) for x in slw.macro_f1)} | {slw.macro_f1.mean():.3f} ± {slw.macro_f1.std():.3f} | {', '.join(map(str, slw.epochs))} | – | – |")
for v in "ABC":
    s_ = stw[stw.variant == v]
    lines.append(f"| Transformer {v}, class-weighted | {' / '.join(f(x) for x in s_.macro_f1)} | {s_.macro_f1.mean():.3f} ± {s_.macro_f1.std():.3f} | "
                 f"{', '.join(map(str, s_.epochs))} | – | – |")
appB = "\n".join(lines) + "\n\n: Table B1. Seed variance of the from-scratch sequence models, without and with class weights, and the word-order test (seed-42 models; words inside each test tweet randomly permuted)."

# ---- Qwen sentences
q = {k: recs[f"07_qwen_{k}"] for k in ("zero", "few", "rag")}
s500 = sub[sub.subset == "first 500"].set_index("model")
ft500 = s500.loc["DistilBERT fine-tuned", "macro_f1"]
knn500 = s500.loc["Retrieval only: 5-NN vote (no LLM)", "macro_f1"]
best = max(q.values(), key=lambda r: r["macro_f1"])
open(res / "_qwen_summary.json", "w").write(json.dumps({k: {m: v[m] for m in ("accuracy", "macro_f1", "f1_bearish", "f1_bullish", "f1_neutral", "parse_rate")} for k, v in q.items()} | {"ft500": ft500, "knn500": knn500}, indent=1))

parts = {"TABLE2": table2, "TABLE3": table3, "TABLE4": table4, "GAIN_FT_LSTM": g1, "CI_FT_LSTM": c1, "GAIN_FT_BASE": g2,
         "GAIN_LSTM_BASE": g3, "CI_LSTM_BASE": c3, "APPENDIX_B": appB,
         "QWEN_BEST": f(best["macro_f1"]),
         "APPENDIX_A": (R / "report/appendix_a.md").read_text().strip(),
         "REFLECTION": (R / "report/reflection.md").read_text().strip()}
extra = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
parts.update(extra)
src = (R / "report/part_c.md").read_text()
for k, v in parts.items():
    src = src.replace(f"__{k}__", v)
left = re.findall(r"__[A-Z0-9_]+__", src)
(R / "report/part_c_filled.md").write_text(src)
print("unfilled:", left)
print(json.dumps({k: q[k]["macro_f1"] for k in q}), "ft500", ft500, "knn500", knn500)
