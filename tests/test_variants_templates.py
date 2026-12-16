from nomenmatch.variants import split_variants
from nomenmatch.templates import make_template, fill_template
from nomenmatch.components import parse
from nomenmatch.metrics import canon


def test_split_glued_and_or():
    cell = ("Труба электросварная И1-530х10-К52 ТУ 24.20.21-016-53570464-2020Труба электросварная 530х10-К52-1 "
            "ТУ 24.20.21.000-132-00186654-2019, , с наружным покрытием")
    v = split_variants(cell)
    assert len(v) == 2 and v[0].endswith("2020") and v[1].startswith("Труба электросварная 530х10")
    assert len(split_variants("Труба А 1х2 или Труба Б 3х4")) == 2


def test_template_roundtrip_share(data):
    pairs, *_ = data
    ok = 0
    for tgt in pairs.tgt:
        fv = split_variants(tgt)[0]
        tc = parse(fv, target=True)
        tpl = make_template(tgt, tc).split(" или ")[0]
        txt, _ = fill_template(tpl, tc.D, tc.t, tc.klass, tc.group, tc.letter)
        ok += canon(txt) == canon(fv)
    assert ok / len(pairs) >= 0.95, ok / len(pairs)
