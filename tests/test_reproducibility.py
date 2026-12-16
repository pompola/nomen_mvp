"""AC-14: одинаковая конфигурация — одинаковый результат."""
from nomenmatch.k1 import K1Model


def test_two_fits_give_same_predictions(cfg, data):
    _, train, test, _, _ = data
    a = K1Model(cfg, C=30, boost=5).fit(train)
    b = K1Model(cfg, C=30, boost=5).fit(train)
    reqs = list(test.src[:40])
    pa = [p.top_texts() for p in a.predict_many(reqs, with_analog=False)]
    pb = [p.top_texts() for p in b.predict_many(reqs, with_analog=False)]
    assert pa == pb
