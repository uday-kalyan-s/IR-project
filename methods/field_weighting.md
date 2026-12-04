# Field Weighting (BM25F + Feedback)

> Stephen Robertson, Hugo Zaragoza, Michael Taylor. *Simple BM25 Extension to Multiple Weighted Fields.* CIKM 2004. [ACM](https://dl.acm.org/doi/10.1145/1031171.1031181)

Plain BM25 treats a paper as one bag of words. BM25F keeps the title and abstract separate, so a tweet term found in the title can count more. Each field's term count is first normalized by that field's length (b = 0.3 for titles, 0.75 for abstracts). The title count is multiplied by a title weight of 1, 2, or 3 and added to the abstract count. Only then is the combined count saturated with k1 = 1.2 and multiplied by IDF. Saturating after combining keeps one term from scoring twice as much just because it appears in both fields. The implementation is in [ir_project/field_feedback.py](../ir_project/field_feedback.py).

The feedback variants add pseudo-relevance feedback. The top five BM25F papers are assumed relevant, and their terms are weighted by count divided by rank and paper length. Stopwords, short terms, and terms in more than half the collection are skipped. The 12 strongest terms form an expansion query, and the final score is (1 − α) × original + α × expansion, with α of 0.15, 0.30, or 0.45. Feedback never helped on dev. Dev selected `bm25f_title_3`: **0.6430 dev MRR@5**, **0.5349 test MRR@5**, against 0.6350 and 0.5191 for plain BM25.

```
                         Tweet terms
                              │
                              ▼
       ┌──────────────────────┴──────────────────────┐
       ▼                                             ▼
  title tf / title length norm          abstract tf / abstract length norm
       │  (b = 0.3)                                  │  (b = 0.75)
       ▼                                             │
  × title weight (1, 2, 3)                           │
       └───────────────────── + ─────────────────────┘
                              │
                              ▼
            saturate: idf × 2.2 · f / (1.2 + f)
                              │
                              ▼
                     BM25F score ─► top 5   ◄── bm25f_title_3 (selected)
                              │
                              ▼ (feedback variants)
         top 5 papers ─► 12 expansion terms ─► expansion score
                              │
                              ▼
        (1 − α) × original + α × expansion ─► top 5
