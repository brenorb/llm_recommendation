# Comparing rating models

Run from the repository root with the project dependencies installed.

```sh
python rating_models.py data/rating.csv
```

Add the optional package `xgboost==2.1.4` and pass `--xgboost` for the
third baseline. XGBoost on macOS also needs the OpenMP runtime. The web
server does not import it.

Use a CSV with user_id, anime_id and rating. The script keeps the last
record for each pair and scores only ratings from 1 through 10. One title
per user with at least two ratings is reserved with a fixed seed. Users with
one observation contribute only to training. The score is mean absolute
error on those same held-out pairs, in rating points. Lower is better.

Collaborative filtering uses up to twenty viewers who rated the title,
weighted by cosine similarity of sparse rating rows. Without overlap, it
uses the viewer's average or the training mean. Random forest and XGBoost
use user and title counts and averages. Training features leave the row's
own outcome out. Test features use training observations only.

Start with a small sample. Finding neighbors for every test user can be slow
on the full catalog. This experiment compares rating prediction and leaves
the production recommendation route unchanged.
