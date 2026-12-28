"""Compare collaborative filtering and tree regressors on the same held-out pairs."""

import argparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity

KEYS = ["user_id", "anime_id"]


def split_ratings(ratings, seed=42):
    """Reserve one rating per eligible user without duplicating user/title pairs."""
    unique = ratings.drop_duplicates(KEYS, keep="last")
    positive = unique.loc[unique.rating.between(1, 10), KEYS + ["rating"]].reset_index(drop=True)
    eligible = positive.groupby("user_id").rating.transform("size") >= 2
    if not eligible.any():
        raise ValueError("at least one user must have two rated titles")
    test = positive[eligible].groupby("user_id").sample(n=1, random_state=seed)
    return positive.drop(test.index), test


def collaborative(train, test, neighbors=20):
    """Average each item's nearest viewers, with a user/global mean fallback."""
    if neighbors < 1:
        raise ValueError("neighbors must be positive")
    users = pd.Index(train.user_id.unique())
    items = pd.Index(train.anime_id.unique())
    matrix = csr_matrix(
        (train.rating.to_numpy(float), (users.get_indexer(train.user_id), items.get_indexer(train.anime_id))),
        shape=(len(users), len(items)),
    )
    by_title = matrix.tocsc()
    means = train.groupby("user_id").rating.mean()
    fallback = train.rating.mean()
    predictions = []
    for user, title in test[KEYS].itertuples(index=False, name=None):
        estimate = means.get(user, fallback)
        if user in users and title in items:
            column = by_title.getcol(items.get_loc(title))
            row = users.get_loc(user)
            sim = cosine_similarity(matrix[row], matrix[column.indices])[0]
            sim[column.indices == row] = 0
            top = np.argsort(-sim, kind="stable")[:neighbors]
            if sim[top].sum() > 0:
                estimate = np.average(column.data[top], weights=sim[top])
        predictions.append(estimate)
    return np.array(predictions)


def features(train, pairs, *, exclude_self=False):
    """Use training aggregates only. Subtract each training target from its inputs."""
    drop = int(exclude_self)
    own = pairs.rating.to_numpy() if exclude_self else 0
    count = len(train) - drop
    if not count:
        raise ValueError("at least two training observations are required")
    default = (train.rating.sum() - own) / count
    result = {}
    for key in KEYS:
        stats = train.groupby(key).rating.agg(["sum", "size"])
        counts = pairs[key].map(stats["size"]).fillna(0).to_numpy() - drop
        totals = pairs[key].map(stats["sum"]).fillna(0).to_numpy() - own
        means = np.divide(totals, np.maximum(counts, 1))
        result[key + "_mean"] = np.where(counts > 0, means, default)
        result[key + "_count"] = counts
    return pd.DataFrame(result, index=pairs.index)


def compare(ratings, *, xgboost=False, seed=42):
    train, test = split_ratings(ratings, seed)
    x_train = features(train, train, exclude_self=True)
    x_test = features(train, test)
    models = {"forest": RandomForestRegressor(n_estimators=80, random_state=seed, n_jobs=1)}
    if xgboost:
        from xgboost import XGBRegressor

        models["xgboost"] = XGBRegressor(
            n_estimators=80, max_depth=4, random_state=seed, n_jobs=1
        )
    predictions = {"collaborative": collaborative(train, test)}
    for name, model in models.items():
        predictions[name] = model.fit(x_train, train.rating).predict(x_test)
    return {name: mean_absolute_error(test.rating, scores) for name, scores in predictions.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", help="CSV containing user_id, anime_id, rating")
    parser.add_argument("--xgboost", action="store_true")
    args = parser.parse_args()
    for name, mae in compare(pd.read_csv(args.ratings), xgboost=args.xgboost).items():
        print(f"{name} MAE {mae:.4f}")
