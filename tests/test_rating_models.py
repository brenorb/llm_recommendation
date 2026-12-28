import numpy as np
import pandas as pd
import pytest

from rating_models import KEYS, collaborative, compare, features, split_ratings


def sample():
    return pd.DataFrame(
        [(43, 101, 8), (43, 4, 6), (9, 101, 8), (9, 4, 6), (9, 12, 9),
         (60, 101, 1), (60, 4, 8), (60, 12, 2), (79, 9, -1), (81, 9, 5)],
        columns=KEYS + ["rating"],
    )


def test_split_preserves_singletons_and_has_no_duplicate_or_unrated_pairs():
    data = sample()
    train, test = split_ratings(pd.concat([data, data]))
    assert len(train) + len(test) == 9
    assert set(test.user_id) == {43, 9, 60}
    assert train.merge(test, on=KEYS).empty
    assert 81 in train.user_id.values


def test_similarity_uses_user_id_and_title_axes_and_handles_cold_pairs():
    train = sample().query("rating > 0")
    pairs = pd.DataFrame([(43, 12), (43, 13), (404, 101)], columns=KEYS)
    np.testing.assert_allclose(
        collaborative(train, pairs, neighbors=1), [9, 7, train.rating.mean()]
    )


def test_targets_cannot_change_their_own_features():
    train, test = split_ratings(sample())
    alt = train.copy()
    alt.iloc[0, 2] = 1
    pd.testing.assert_series_equal(features(train, train, exclude_self=True).iloc[0],
                                   features(alt, alt, exclude_self=True).iloc[0])
    pd.testing.assert_frame_equal(features(train, test), features(train, test[KEYS]))


@pytest.mark.parametrize("extra", [False, True])
def test_models_share_a_reproducible_holdout(extra):
    if extra:
        pytest.importorskip("xgboost")
    result = compare(sample(), xgboost=extra)
    assert result == compare(sample(), xgboost=extra)
    assert set(result) == ({"collaborative", "forest", "xgboost"} if extra else {"collaborative", "forest"})
    assert all(0 <= error <= 9 for error in result.values())
