"""pipeline/dictionary_args.py: the five arguments of dictionary mode (--encoder --threads --encoder-timeout --byte-table --byte-table-sha256),
each required with --dictionary, none with a default, none allowed with --tokenizer.

  python -m pytest teams/01-data-a/shards/tests/test_dictionary_args.py -q
"""
import argparse
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "pipeline"))
import dictionary_args as da  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="an encoder is a program: not tested where a file has no execute bit")


@pytest.fixture
def program(tmp_path):
    path = tmp_path / "supertok_enc"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def args(**kw):
    return argparse.Namespace(**{"dictionary": None, "tokenizer": None, **{k: None for k in da.ARGUMENTS}, **kw})


def whole(program, **kw):
    return args(dictionary=Path("d"), encoder=program, threads=2, encoder_timeout=30.0, byte_table=Path("t"), byte_table_sha256="0" * 64, **kw)


def test_a_whole_dictionary_mode_and_a_tokenizer_mode_have_no_problem(program):
    assert da.arguments_problem(whole(program)) is None
    assert da.arguments_problem(args(tokenizer=Path("t.json"))) is None


@pytest.mark.parametrize("name", list(da.ARGUMENTS))
def test_each_argument_is_required_with_a_dictionary(program, name):
    a = whole(program)
    setattr(a, name, None)
    assert da.arguments_problem(a) == f"--dictionary needs {da.ARGUMENTS[name]} too (no argument has a default)"


def test_every_missing_one_is_named(program):
    assert da.arguments_problem(args(dictionary=Path("d"))) == \
        "--dictionary needs --encoder, --threads, --encoder-timeout, --byte-table, --byte-table-sha256 too (no argument has a default)"


@pytest.mark.parametrize("name", list(da.ARGUMENTS))
def test_none_of_them_goes_with_a_tokenizer(name):
    a = args(tokenizer=Path("t.json"))
    setattr(a, name, "x")
    assert da.arguments_problem(a) == f"{da.ARGUMENTS[name]} belong to --dictionary"


@pytest.mark.parametrize("threads", [0, -1, True, "2", 1.5])
def test_threads_is_a_whole_number_of_1_or_more(program, threads):
    a = whole(program)
    a.threads = threads
    assert "is not a whole number of 1 or more" in da.arguments_problem(a)


@pytest.mark.parametrize("timeout", [0, -1, True, "5", float("nan"), float("inf")])
def test_the_timeout_is_a_finite_number_of_seconds_above_0(program, timeout):
    a = whole(program)
    a.encoder_timeout = timeout
    assert "is not a number of seconds above 0" in da.arguments_problem(a)


def test_the_encoder_is_a_file_that_can_be_run(program, tmp_path):
    a = whole(program)
    a.encoder = tmp_path / "gone"
    assert da.arguments_problem(a) == f"the encoder {tmp_path / 'gone'} is not a file"
    program.chmod(0o644)
    a.encoder = program
    assert "is not a program (it cannot be run)" in da.arguments_problem(a)


def test_the_words_are_what_the_arguments_read_back(program):
    ap = argparse.ArgumentParser()
    da.add_arguments(ap)
    a = ap.parse_args(da.argv(whole(program)))
    assert (a.encoder, a.threads, a.encoder_timeout, a.byte_table, a.byte_table_sha256) == (program, 2, 30.0, Path("t"), "0" * 64)


def test_nothing_has_a_default():
    ap = argparse.ArgumentParser()
    da.add_arguments(ap)
    a = ap.parse_args([])
    assert all(getattr(a, k) is None for k in da.ARGUMENTS)
