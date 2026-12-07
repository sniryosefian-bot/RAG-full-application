# Evaluation results

Questions: `eval/questions.jsonl`, documents: `eval/sample_kb`.

## Retrieval

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | sec/query |
|---|---|---|---|---|---|
| Baseline (original app) — MiniLM, vector, top 3 | 0.18 | 0.26 | 0.26 | 0.21 | – |
| microsoft/harrier-oss-v1-0.6b + contextual chunks — vector only | 0.85 | 0.97 | 0.97 | 0.91 | 0.11 |
| microsoft/harrier-oss-v1-0.6b + contextual chunks — vector + bilingual query | 0.79 | 0.94 | 0.97 | 0.87 | 0.16 |
| microsoft/harrier-oss-v1-0.6b + contextual chunks — hybrid (BM25 weight 0.3) + bilingual | 0.79 | 0.94 | 0.97 | 0.87 | 0.15 |
| microsoft/harrier-oss-v1-0.6b — vector only | 0.85 | 0.94 | 0.97 | 0.90 | 0.10 |
| microsoft/harrier-oss-v1-0.6b — vector + bilingual query | 0.85 | 0.94 | 0.94 | 0.89 | 0.16 |
| microsoft/harrier-oss-v1-0.6b — hybrid (BM25 weight 0.3) + bilingual | 0.74 | 0.94 | 0.94 | 0.83 | 0.15 |
| Qwen/Qwen3-Embedding-0.6B — vector only | 0.76 | 0.94 | 0.94 | 0.85 | 0.10 |
| Qwen/Qwen3-Embedding-0.6B — vector + bilingual query | 0.76 | 0.94 | 0.94 | 0.85 | 0.16 |
| Qwen/Qwen3-Embedding-0.6B — hybrid (BM25 weight 0.3) + bilingual | 0.76 | 0.94 | 0.94 | 0.85 | 0.15 |

## Answers

| Pipeline | All required facts | Fact score | Cites sources | Says "not found" when it should | Right language | sec/answer |
|---|---|---|---|---|---|---|
| New pipeline, first prompt | 0.65 | 0.68 | 1.00 | 1.00 | 0.84 | – |
| New pipeline | 0.79 | 0.81 | 0.91 | 1.00 | 0.92 | 19.5 |
