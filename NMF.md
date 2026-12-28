# Ranking unseen anime

The existing recommendation endpoint uses an equal blend by default.
For each user, the largest NMF coefficient selects a group. Cosine similarity
between user factor rows selects up to ten other members of that group.
Positive scores from these neighbors contribute a similarity-weighted mean
per title. A missing rating never counts as zero in that mean.

The group and neighbor scores each sum to one when supported. When no peer
has eligible ratings, the group alone determines the ranking. Only missing
entries are candidates. Pass a matrix with watched titles marked as non-null.

## Choosing a blend

Reserve liked titles per user, then fit both factors on training data only.
Keep the same ordering of rows and columns used to fit the factors.
The following example uses existing user and anime IDs as placeholders.

```python
from utils import recommend, tune_group_weight

weight, recall = tune_group_weight(w1, h1, training, {71: [77]}, k=5)
ids, scores = recommend(71, w1, h1, training, group_weight=weight)
```

The search tests 21 evenly spaced group weights from 0 to 1. The remaining
weight goes to neighbors. It selects the highest average recall per user
and favors the smaller group weight on ties. Report final recall on a separate
test set. No tuning runs during an API request.
