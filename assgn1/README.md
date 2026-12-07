# Assignment 1 - Detecting Scientific Conflicts with Prompting

Engineering with Generative AI, WS 2026/27. Three pairs of papers that disagree, five prompting
strategies, and an evaluation against hand-written gold labels.

## Paper pairs

| Pair | Paper A | Paper B | Conflict type (gold) |
|---|---|---|---|
| `Pair-1` | Ioffe & Szegedy (2015), Batch Normalization | Santurkar et al. (2018), How Does Batch Normalization Help Optimization? | contradictory_results |
| `Pair-2` | He et al. (2017), Neural Collaborative Filtering | Rendle et al. (2020), NCF vs. Matrix Factorization Revisited | replication_failure |
| `Pair-3` | Wilson et al. (2017), Marginal Value of Adaptive Gradient Methods | Choi et al. (2019), On Empirical Comparisons of Optimizers | methodological_disagreement |


## Layout

```
gold/               one gold-label JSON per pair (written from the full papers, before any model run)
data/abstracts/     abstract of each paper, copied from its PDF (the model input)
data/pairs.json     which two abstracts form which pair
src/prompts.py      all prompt text and the five strategies
src/run.py          runs the strategies, prints everything, saves results/results.json
results/results.json  the model's JSON answers plus pair, strategy and gold type
report/             the 2-page report (report.html, report.pdf)
```

## How to reproduce

Python 3.10+ is enough; there are no dependencies.

1. Put your API key in a file named `.env` in the repository root (it is excluded from Git).
   The defaults are Groq and `openai/gpt-oss-20b`; any OpenAI-compatible endpoint works:

   ```
   LLM_API_KEY=<your key>
   # optional:
   # LLM_BASE_URL=https://api.groq.com/openai/v1
   # LLM_MODEL=openai/gpt-oss-20b
   ```

2. Run every strategy on every pair (temperature 0):

   ```powershell
   python src/run.py
   ```


The exact prompt text is in `src/prompts.py`.

