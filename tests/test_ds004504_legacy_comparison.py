import numpy as np

from scripts import run_ds004504_legacy_comparison as runner


def test_legacy_averages_signed_margins_before_subject_classification():
    class Model:
        classes_ = np.array([0, 1])

        def decision_function(self, x):
            return x[:, 0]

    margins = np.array([0.1] * 9 + [-2] + [-0.1] * 9 + [2])
    predicted, averaged = runner.subject_prediction(Model(), margins[:, None], 2, True)
    np.testing.assert_array_equal(predicted, [0, 1])
    np.testing.assert_allclose(averaged, [-0.11, 0.11])


def test_epoch_features_fit_only_on_training_subjects(monkeypatch):
    captured = []

    class Scaler:
        def transform(self, values):
            return values

    def fit(training):
        captured.append(training)
        return None, Scaler()

    monkeypatch.setattr(runner, "fit_features", fit)
    monkeypatch.setattr(runner, "tangent_features", lambda data, _: np.zeros((len(data), 760)))
    matrices = {"a": np.full((4, 10, 2, 2), 1), "b": np.full((4, 10, 2, 2), 2),
                "c": np.full((4, 10, 2, 2), 9)}
    train, test = runner.fold_features(matrices, {"train": ["a", "b"], "test": ["c"]}, True)
    assert train.shape == (20, 760)
    assert test.shape == (10, 760)
    assert captured[0].shape == (20, 4, 2, 2)
    np.testing.assert_array_equal(captured[0][:, 0, 0, 0], [1] * 10 + [2] * 10)
