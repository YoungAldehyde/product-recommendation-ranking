# What counts as a useful suggestion?

A positive is a distinct product purchased in the seven days after a cutoff. Repeated purchases count once. A shopper can buy the same item again. Viewed or purchased products stay eligible. The retrieval stage gives past views, carts and purchases weights 1, 3 and 5. The ranker uses graded historical interactions but learns a binary purchase label.

Train features stop before day 60. Training outcomes span days 60–66. For evaluation rebuild co-occurrence and latent factors from days 0–89. Evaluate purchases on days 90–96. Each candidate source contributes up to 30 items. A purchase outside the candidate set still counts in recall and ideal DCG. Only returning shoppers with purchases have defined relevance here. Coverage and novelty use these same lists.

Candidates without purchases are weak negatives. A shopper might never have seen an item. Neither these observations nor the example logs tell us the effect of rank position. Instrument the served list and position. Introduce a small randomized swap and estimate display propensities before using inverse propensity weights. A purchase predictor trained on prior placements can amplify their biases.
