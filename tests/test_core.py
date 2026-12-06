"""Model-free tests: data helpers, feedback DB, error-analysis heuristics.  Run: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bikol_nmt import db
from bikol_nmt.common import (ALL_DIRECTIONS, build_examples, is_supported_source, load_pairs, make_source,
                              norm_key, parse_directions)
from bikol_nmt.translator import MockTranslator
from error_analysis import MORPH, OOV, ORDER, categorize
from train import _warmup_arguments

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def test_split_sizes_and_no_leakage():
    sp = {n: load_pairs(DATA / f"{n}.csv") for n in ("train", "validation", "test")}
    assert [len(sp[n]) for n in ("train", "validation", "test")] == [1050, 225, 225]
    for col in ("english", "viga", "southern"):
        train = {norm_key(r[col]) for r in sp["train"]}
        for other in ("validation", "test"):
            assert not train & {norm_key(r[col]) for r in sp[other]}


def test_parse_directions_and_tags():
    assert len(parse_directions("all")) == len(ALL_DIRECTIONS) == 6
    assert parse_directions("bcl_North:eng_Latn") == [("bcl_North", "eng_Latn")]
    assert make_source("Hello", "eng_Latn", "bcl_North") == "<2viga> Hello"
    assert make_source("Hello", "eng_Latn", "bcl_South") == "<2south> Hello"
    assert make_source("Hello", "bcl_North", "eng_Latn") == "<from_viga> Hello"
    assert make_source("Hello", "bcl_South", "eng_Latn") == "<from_south> Hello"
    assert make_source("Hello", "bcl_North", "bcl_South") == "<from_viga> <2south> Hello"
    assert make_source("Hello", "eng_Latn", "bcl_North", use_tag=False) == "Hello"


def test_mock_translation_does_not_add_debug_prefix():
    result = MockTranslator().translate(["Hello"], "bcl_North", "eng_Latn")
    assert result == [{"text": "Hello", "confidence": 0.5}]


def test_unrelated_single_word_is_not_supported():
    assert is_supported_source("quantum", "eng_Latn") is False


def test_build_examples_skips_identical_dialect_pairs():
    rows = [{"id": "a", "english": "x", "viga": "Same.", "southern": "same"},
            {"id": "b", "english": "y", "viga": "Uran.", "southern": "Ulan."}]
    ex = build_examples(rows, [("bcl_North", "bcl_South")])
    assert [e["id"] for e in ex] == ["b"]
    assert len(build_examples(rows, [("eng_Latn", "bcl_North")])) == 2


def test_verified_parallel_corpus_lookup():
    from bikol_nmt.common import find_verified_translation
    assert find_verified_translation("How is the weather today?", "eng_Latn", "bcl_North") == "Ano daw ang panahon nintuyan?"
    assert find_verified_translation("How is the weather today?", "eng_Latn", "bcl_South") == "Inano ang panahon ngonyan?"


def test_feedback_db_roundtrip(tmp_path):
    p = str(tmp_path / "fb.db")
    fid = db.add_feedback("Hi", "eng_Latn", "bcl_North", "wrong", "right", "c", 0.4, path=p)
    db.add_feedback("Yo", "eng_Latn", "bcl_South", "bad", path=p)
    assert fid == 1 and len(db.list_feedback(p)) == 2
    assert len(db.list_feedback(p, only_corrected=True)) == 1
    assert db.export_csv(str(tmp_path / "o.csv"), path=p) == 1
    assert db.get_latest_correction("  hi ", "eng_Latn", "bcl_North", path=p) == "right"


def test_error_categories():
    vocab = {"magayon", "ang", "panahon"}
    assert categorize("magayon xyzzy", "bueno ya", "bueno xyzzy", vocab)[0] == OOV
    assert categorize("magayon ang panahon", "malipot ang hangin ngonyan", "ngonyan ang hangin malipot", vocab)[0] == ORDER
    assert categorize("magayon ang panahon", "nagluto siya kahapon", "naglutu siya kahapon", vocab)[0] == MORPH


def test_training_warmup_argument_supports_transformers_versions():
    class RatioArguments:
        def __init__(self, warmup_ratio=0):
            pass

    class StepsArguments:
        def __init__(self, warmup_steps=0):
            pass

    assert _warmup_arguments(RatioArguments, 100, 10, 2, 0.06) == {"warmup_ratio": 0.06}
    assert _warmup_arguments(StepsArguments, 100, 10, 2, 0.06) == {"warmup_steps": 2}
