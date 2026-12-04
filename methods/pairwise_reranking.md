# Supervised Pairwise Reranking

> Chris Burges, Tal Shaked, Erin Renshaw, Ari Lazier, Matt Deeds, Nicole Hamilton, Greg Hullender. *Learning to Rank using Gradient Descent.* ICML 2005. [PDF](https://icml.cc/Conferences/2005/proceedings/papers/012_LearningToRank_BurgesEtAl.pdf)

This method learns how much each kind of lexical evidence matters, using a linear model trained on the 12,853 labeled tweets. BM25 returns the top 30 papers. Each tweet-paper pair gets eight features: BM25 over the full text, the title, and the abstract (log-scaled); the IDF-weighted share of tweet terms found in the title and in the abstract; the share of tweet bigrams found as phrases in the title and in the abstract; and character-trigram overlap with the title. The implementation is in [ir_project/trained_reranker.py](../ir_project/trained_reranker.py).

For each training tweet, eight negatives come from fixed BM25 ranks (1, 2, 3, 4, 8, 16, 24, 40) after removing the gold paper. Each training example is the feature difference between the gold paper and one negative, and an L2-regularized logistic regression (λ = 0.01 or 0.1) learns to make that difference positive. This is the linear RankNet objective, solved with Newton steps. The learned score alone falls below BM25, so the selected variant min-max normalizes both scores within the top 30 and blends them equally: **0.6554 dev MRR@5**, **0.5438 test MRR@5**. BM25 recall at 30 is 0.81, which caps any reranker of that list.

```
                          Tweet
                            │
                            ▼
                     BM25 top 30 papers
                            │
                            ▼
   8 features per (tweet, paper):
     BM25 full / title / abstract
     IDF coverage in title / abstract
     bigram phrase match in title / abstract
     character-trigram overlap with title
                            │
                            ▼
               learned linear score  w · x
                            │
            ┌───────────────┴───────────────┐
            ▼                               ▼
   min-max learned score            min-max BM25 score
            └──────── 0.5 / 0.5 blend ──────┘
                            │
                            ▼
                         top 5

   Training: x(gold) − x(negative) for 8 BM25 negatives per tweet
             ─► L2 logistic regression ─► w
