import numpy as np

from quantscope.ml.pipeline import (chronological_split, evaluate_models, latest_direction_probability, make_dataset,
                                    walk_forward_validation)


def test_dataset_target_horizon_and_no_last_fake_label(bars):
    x, y = make_dataset(bars)
    assert x.index[-1] == bars.index[-2]
    expected = int(bars.Close.iloc[-1] > bars.Close.iloc[-2])
    assert int(y.iloc[-1]) == expected
    assert len(x) <= len(bars) - 50


def test_chronological_purge_gaps(bars):
    x, y = make_dataset(bars)
    split = chronological_split(x, y, horizon=1)
    assert split.train[0].index.max() < split.validation[0].index.min()
    assert split.validation[0].index.max() < split.test[0].index.min()
    positions = {date: i for i, date in enumerate(x.index)}
    assert positions[split.validation[0].index.min()] - positions[split.train[0].index.max()] == 2
    assert positions[split.test[0].index.min()] - positions[split.validation[0].index.max()] == 2


def test_training_preprocessing_excludes_validation_and_test(bars):
    x, y = make_dataset(bars)
    # Logistic model keeps its scaler in the sklearn pipeline. Huge final-test
    # values must not alter the scaler's fit statistics.
    split = chronological_split(x, y)
    n = len(x)
    test_start = int(n * .8)
    changed = x.copy()
    changed.iloc[test_start:, 0] = 1e8
    _, _, one = evaluate_models(x, y, seed=3)
    _, _, two = evaluate_models(changed, y, seed=3)
    mean_one = one["models"]["Logistic Regression"].named_steps["standardscaler"].mean_[0]
    mean_two = two["models"]["Logistic Regression"].named_steps["standardscaler"].mean_[0]
    assert np.isclose(mean_one, mean_two)
    expected = x.iloc[:test_start - 1, 0].mean()
    assert np.isclose(mean_one, expected)


def test_model_evaluation_and_walk_forward(bars):
    x, y = make_dataset(bars)
    table, report, _ = evaluate_models(x, y, seed=9)
    assert set(table.model) == {"Logistic Regression", "Random Forest", "Gradient Boosting", "Majority baseline"}
    assert report["selected_model_by_validation_f1"] in set(table.model)
    assert report["split_sizes"]["test"] > 0
    chosen_predictions = report["validation_predictions"][report["selected_model_by_validation_f1"]]
    assert len(chosen_predictions["dates"]) == report["split_sizes"]["validation"]
    assert len(report["test_predictions"][report["selected_model_by_validation_f1"]]["actual"]) == report["split_sizes"]["test"]
    wf = walk_forward_validation(x, y, folds=3)
    assert len(wf) == 3
    assert (wf.train_rows.diff().dropna() > 0).all()
    probability = latest_direction_probability(bars, report["selected_model_by_validation_f1"])
    assert 0 <= probability <= 1
