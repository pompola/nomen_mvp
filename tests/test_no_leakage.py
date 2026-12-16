"""AC-13 / FR-15: тестовые пары не участвуют ни в обучении, ни в подборе параметров."""
from nomenmatch.pipeline import load_model


def test_eval_model_trained_only_on_train_year(cfg, data):
    _, train, test, _, _ = data
    m = load_model(cfg, final=False)
    assert set(m.train_ids) == set(train.row_id)
    assert not set(m.train_ids) & set(test.row_id)
    assert m.meta["years"] == [cfg["split"]["train_year"]]


def test_split_is_chronological(cfg, data):
    _, train, test, _, _ = data
    assert set(train.year) == {cfg["split"]["train_year"]} and set(test.year) == {cfg["split"]["test_year"]}


def test_tuning_uses_only_train(cfg, data):
    """Параметры подбираются функцией, которая получает только обучающую выборку."""
    import inspect
    from nomenmatch import pipeline
    src = inspect.getsource(pipeline.cmd_tune)
    assert "split_train_test" in src and "train, _, _" in src
