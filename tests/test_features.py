import pandas as pd
import pytest

from utils import feature_engineer


def test_watch_history_includes_unrated_titles_but_averages_only_real_scores():
    ratings = pd.DataFrame({
        "user_id": [43, 43, 12], "anime_id": [7, 8, 7], "rating": [8, -1, -1]
    })
    original = ratings.copy()
    anime = pd.DataFrame({
        "anime_id": [8, 7], "members": [100, 300],
        "genre": ["Drama", "Action, Drama"], "type": ["TV", "Movie"], "episodes": [13, 1]
    })
    rows, tables = feature_engineer(ratings, anime)
    pd.testing.assert_frame_equal(ratings, original)
    user = rows.loc[rows.user_id == 43]
    assert user.total_watch.tolist() == [2, 2]
    assert user.avg_members.tolist() == [200, 200]
    assert user.avg_rating.tolist() == [8, 8]
    assert rows.loc[rows.user_id == 12, "avg_rating"].isna().all()
    counts, scores, *_ = [table.set_index("user_id") for table in tables]
    assert counts.loc[43, "Drama"] == pytest.approx(2 / 3)
    assert counts.loc[43, "Action"] == pytest.approx(1 / 3)
    assert scores.loc[43, "Drama"] == scores.loc[43, "Action"] == 8
    assert 12 not in scores.index
