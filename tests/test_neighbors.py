import numpy as np
import pandas as pd
import pytest

from utils import mark_unrated_watches, recommend, tune_group_weight


def example():
    matrix = pd.DataFrame(
        [[9, None, None, None], [6, 9, -1, None], [2, 1, 10, None], [3, 2, 2, 10]],
        index=[71, 3, 88, 4], columns=[101, 5, 77, 90], dtype=float,
    )
    w = np.array([[1., 0], [1., .1], [1., .9], [.1, 1.]])
    h = np.array([[12., 1, 8, 1], [1., 1, 1, 10]])
    return w, h, matrix


def test_neighbor_limit_group_and_watched_filter():
    w, h, matrix = example()
    ids, scores = recommend(71, w, h, matrix, neighbors=1, group_weight=0)
    assert list(ids) == [5, 77, 90]
    np.testing.assert_allclose(scores, [1, 0, 0])
    ids, scores = recommend(71, w, h, matrix, neighbors=2, group_weight=0)
    assert ids[0] == 77
    assert scores[-1] == 0
    assert scores.sum() == pytest.approx(1)
    assert recommend(71, w, h, matrix, neighbors=1, group_weight=1)[0][0] == 77


def test_fallback_and_empty_candidates():
    w, h, matrix = example()
    ids, scores = recommend(71, w[:1], h, matrix.iloc[:1])
    assert ids[0] == 77
    np.testing.assert_allclose(scores, [.8, .1, .1])
    assert not len(recommend(4, w, h, matrix)[0])
    assert not recommend(71, w[:1], h * 0, matrix.iloc[:1])[1].any()


def test_tune_rejects_training_leakage_and_finds_a_useful_weight():
    w, h, matrix = example()
    weight, recall = tune_group_weight(w, h, matrix, {71: [77]}, neighbors=1, k=1)
    assert .5 < weight <= 1
    assert recall == 1
    with pytest.raises(ValueError, match="unseen"):
        tune_group_weight(w, h, matrix, {71: [101]})
    with pytest.raises(ValueError, match="no validation"):
        tune_group_weight(w, h, matrix, {})


def test_unrated_watches_outside_factor_axes_do_not_alias_last_row_or_column():
    w, h, matrix = example()
    history = pd.DataFrame({
        "user_id": [71, 71, 907], "anime_id": [5, 9000, 90], "rating": [-1, -1, -1]
    })
    mark_unrated_watches(matrix, history)
    assert set(recommend(71, w, h, matrix)[0]) == {77, 90}
    assert matrix.loc[4, 90] == 10
