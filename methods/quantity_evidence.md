# Quantity and Sentence Evidence

Not a reimplementation of a published system. It tests two ideas: a tweet usually paraphrases one sentence of the abstract, and it often repeats a number from that sentence (for example "40% lower mortality" or "n = 1,200").

BM25 returns the top 30 papers. For each candidate, the abstract is split into sentences, and the sentence with the highest IDF-weighted overlap with the tweet becomes the evidence sentence. In the CPU profile, the candidate's score is the IDF-weighted overlap between the tweet and the title plus that sentence, min-max normalized within the 30. Quantity variants add a bonus. [ir_project/quantities.py](../ir_project/quantities.py) extracts percentages, durations (converted to seconds), and sample sizes, together with nearby context words, an outcome such as mortality or infection, and a direction such as increase or decrease. A tweet quantity matches one in the evidence sentence only when kind and value are equal and the context agrees. The final score is relevance + w × match bonus, with w from 0.03 to 0.35. An optional neural profile replaces BM25 with BM25 + E5-small fusion and the overlap score with a MiniLM cross-encoder; its results were not saved.

Neither idea beat BM25. Only 275 of 1,400 dev tweets contain a detectable quantity, and the bonus changed almost no rankings: dev MRR@5 was 0.6240 for sentence evidence and 0.6244 at the best weight, against 0.6350 for BM25. Dev kept shared BM25 (**0.5191 test MRR@5**). The implementation is in [ir_project/experiment.py](../ir_project/experiment.py) and [ir_project/rerank.py](../ir_project/rerank.py).

```
                          Tweet
                            │
            ┌───────────────┴────────────────┐
            ▼                                ▼
     BM25 top 30 papers             extract tweet quantities
            │                       (%, duration, sample size
            ▼                        + context, outcome, direction)
   split abstract into sentences             │
            │                                │
            ▼                                │
   evidence sentence = max IDF overlap       │
            │                                │
      ┌─────┴──────────────┐                 │
      ▼                    ▼                 ▼
  relevance:           quantities in ──► match bonus ∈ [0, 1]
  IDF overlap with     evidence sentence     │
  title + sentence                           │
  (min-max in top 30)                        │
      └──────────── relevance + w × bonus ───┘
                            │
                            ▼
                          top 5
