"""Exercise the installed public API with and without the optional encoder."""

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from Smarties import TextClassifier


TEXTS = ["étoile lune", "fusée lune", "orbite lune",
         "football but", "équipe but", "ballon but"]
LABELS = ["espace"] * 3 + ["sport"] * 3


def test_batch_single_and_scores(tmp_path):
    model = TextClassifier().fit(iter(TEXTS), iter(LABELS))
    queries = ["lune", "but"]
    predictions = model.predict(queries)
    scores = model.predict_proba(queries)
    assert predictions.tolist() == ["espace", "sport"]
    assert predictions.tolist() == [model.predict([query])[0] for query in queries]
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(model.classes_[scores.argmax(axis=1)], predictions)
    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    np.testing.assert_allclose(joblib.load(artifact).predict_proba(queries), scores)


def test_sklearn_cross_validation_and_integer_labels():
    model = TextClassifier(max_features=100)
    assert clone(model).get_params() == model.get_params()
    assert min(cross_val_score(model, TEXTS, [10] * 3 + [42] * 3, cv=3)) == 1
    with pytest.raises(NotFittedError):
        model.predict(["lune"])


@pytest.mark.parametrize("documents", [
    "lune", [], [None], ["  "], [b"bytes"], {"lune": "sport"}, np.array([["lune"]]),
])
def test_invalid_documents(documents):
    with pytest.raises((TypeError, ValueError)):
        TextClassifier().fit(documents, LABELS)


def test_failed_refit_preserves_fitted_state():
    model = TextClassifier().fit(TEXTS, LABELS)
    with pytest.raises(ValueError):
        model.fit(["one", "two"], [0])
    with pytest.raises(ValueError):
        model.fit(["one", "two"], [0, 0])
    assert model.predict(["lune"]).tolist() == ["espace"]


def test_method_and_encoder_validation(tmp_path):
    with pytest.raises(ValueError, match="method"):
        TextClassifier(method="unknown").fit(TEXTS, LABELS)
    with pytest.raises(ValueError, match="local directory"):
        TextClassifier(method="hybrid", encoder=tmp_path / "missing").fit(TEXTS, LABELS)


@pytest.mark.parametrize("method", ["embedding", "hybrid"])
def test_semantic_methods_train_and_reload_offline(method, tmp_path, monkeypatch):
    model2vec = pytest.importorskip("model2vec")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tokens = ["[UNK]", "lune", "étoile", "fusée", "orbite", "but", "équipe", "ballon", "football"]
    tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(tokens)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    vectors = np.array([[0, 0]] + [[1, 0]] * 4 + [[0, 1]] * 4, dtype=np.float32)
    encoder_path = tmp_path / "encoder"
    model2vec.StaticModel(vectors, tokenizer).save_pretrained(encoder_path)
    model = TextClassifier(method=method, encoder=encoder_path).fit(TEXTS, LABELS)

    def forbid_reload(*args, **kwargs):
        raise AssertionError("predict must reuse the fitted encoder")

    monkeypatch.setattr(model2vec.StaticModel, "from_pretrained", forbid_reload)
    assert model.predict(["orbite", "équipe"]).tolist() == ["espace", "sport"]
    artifact = tmp_path / "semantic.joblib"
    joblib.dump(model, artifact)
    assert joblib.load(artifact).predict(["orbite", "équipe"]).tolist() == ["espace", "sport"]


def test_zero_weights_are_removed_before_vocabulary_and_class_discovery():
    reference = TextClassifier().fit(TEXTS, LABELS)
    weighted = TextClassifier().fit(TEXTS + ["outlier"], LABELS + ["other"],
                                    sample_weight=iter([1] * 6 + [0]))
    np.testing.assert_array_equal(weighted.classes_, reference.classes_)
    np.testing.assert_allclose(weighted.predict_proba(TEXTS), reference.predict_proba(TEXTS),
                               atol=1e-6)


def test_weights_influence_identical_documents():
    texts = ["same"] * 8
    labels = [1] * 4 + [2] * 4
    first = TextClassifier().fit(texts, labels, sample_weight=[1] * 4 + [0.2] * 4)
    second = TextClassifier().fit(texts, labels, sample_weight=[0.2] * 4 + [1] * 4)
    assert first.predict(["same"])[0] == 1
    assert second.predict(["same"])[0] == 2


@pytest.mark.parametrize("weights", [[1], [0] * 6, [-1] * 6, [np.inf] * 6, [np.nan] * 6,
                                      [[1]] * 6, {1, 2}, "123456"])
def test_failed_weight_validation_preserves_existing_model(weights):
    model = TextClassifier().fit(TEXTS, LABELS)
    old = model.pipeline_
    with pytest.raises((TypeError, ValueError)):
        model.fit(TEXTS, LABELS, sample_weight=weights)
    assert model.pipeline_ is old


def test_rejects_unordered_data_and_silent_label_coercion():
    with pytest.raises(TypeError):
        TextClassifier().fit(set(TEXTS), LABELS)
    with pytest.raises(TypeError):
        TextClassifier().fit(TEXTS, set(LABELS))
    with pytest.raises(ValueError, match="mix"):
        TextClassifier().fit(TEXTS, [1, "1", 1, 2, 2, 2])


def test_legacy_encoder_runs_in_process_and_wrong_batch_size_is_rejected():
    from Smarties.classifier import _StaticEmbeddings

    class Encoder:
        def encode(self, texts, use_multiprocessing=True):
            assert use_multiprocessing is False
            return [[3, 4]]

    embeddings = _StaticEmbeddings("unused")
    embeddings.model_ = Encoder()
    np.testing.assert_allclose(embeddings.transform(["one"]), [[0.6, 0.8]])
    with pytest.raises(ValueError, match="per document"):
        embeddings.transform(["one", "two"])
