"""run_shards.py in dictionary mode (KE2's #1540) and the pinned plain byte table: its two arguments reach every writer and the verifier, the
pin is checked once before anything is written, and they have no default. (That the runner records the table's pin and the encoder's sha256 in
its settings, and compares them on a rerun, is the provenance step.)

The dictionary, byte table and encoder are the stand-ins of dictionary_stand_in.py (the encoder a program that runs the fake: skipped on
Windows); the streamed part is test_streaming_provenance.py's.

  python -m pytest teams/01-data-a/shards/tests/test_run_shards_byte_table.py -q
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402,F401  (puts shards/ and pipeline/ on the path)
import run_shards as rs  # noqa: E402
import shard_writer as sw  # noqa: E402
from test_streaming_provenance import cfg, run, table  # noqa: E402,F401
from test_writer_byte_table import GOOD, clean_env, dic, part  # noqa: E402,F401  (the stand-ins and the streamed part)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
PART = "train/pk-a/part-00000.parquet"


def argv(dic, work, cfg, table, out, *, pin=None, drop=(), extra=("--in-process",), encoder=None, threads="2", timeout="60", byte_table=None):
    words = ["--input", str(work / "01-f2"), "--manifest", str(cfg.parent.parent / "pipeline_manifest.json"),
             "--dictionary", str(dic.package), "--encoder", str(encoder or dic.program), "--threads", threads, "--encoder-timeout", timeout,
             "--byte-table", str(byte_table or dic.byte_table), "--byte-table-sha256", pin or dic.pin,
             "--vocab-size", str(len(dic.rows)), "--eos-id", str(dic.eos_id), "--tokenizer-sha256", dic.dictionary_sha256,
             "--special-start", str(dic.eos_id), "--special-end", str(dic.eos_id + 1),
             "--forced-rows", str(len(dic.forced)), "--forced-start", str(dic.forced_start), "--forced-placeholders", str(dic.package / "MANIFEST.json"),
             "--dataset-version", "corpus-v1", "--pack-table", str(table), "--out", str(out), *extra]
    for name in drop:
        i = words.index(name)
        words = words[:i] + words[i + 2:]
    return words


def summary_of(out):
    return json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))


def test_the_runner_writes_a_part_and_verifies_its_own_summary(tmp_path, cfg, table, dic):
    """#1540's runner could not: its settings recorded the p1536 sha as tokenizer_sha256 and the verifier compared it with the dictionary's."""
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out)) == 0
    s = summary_of(out)
    assert s["verified"] is True and s["problems"] == [] and s["parts"][PART]["status"] == "written" and s["parts"][PART]["docs"] == len(GOOD)


def test_each_writer_process_gets_the_dictionary_arguments(tmp_path, cfg, table, dic):
    """With a process per part (no --in-process) the part is written by a shard_writer of its own; it can only do so with all five arguments."""
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out, extra=())) == 0
    assert summary_of(out)["verified"] is True and summary_of(out)["parts"][PART]["status"] == "written"


def test_the_settings_name_the_four_pins_and_what_the_run_used(tmp_path, cfg, table, dic):
    import hashlib
    work, out = part(tmp_path, cfg), tmp_path / "out"
    rs.main(argv(dic, work, cfg, table, out))
    rec = summary_of(out)["settings"]
    assert rec["tokenizer_sha256"] == hashlib.sha256((dic.package / "tokenizer_p1536.json").read_bytes()).hexdigest() != rec["dictionary_sha256"]
    assert rec["dictionary_sha256"] == dic.dictionary_sha256 and rec["byte_table_sha256"] == dic.pin
    assert rec["encoder_sha256"] == hashlib.sha256(dic.program.read_bytes()).hexdigest() and (rec["threads"], rec["encoder_timeout"]) == (2, 60.0)
    manifest = json.loads((out / "parts" / "train" / "pk-a" / "part-00000.parquet.json").read_text(encoding="utf-8"))
    assert (manifest["tokenizer_sha256"], manifest["dictionary_sha256"], manifest["encoder_sha256"]) == \
        (rec["tokenizer_sha256"], rec["dictionary_sha256"], rec["encoder_sha256"])


# --- a rerun into the same --out -----------------------------------------------------------------------------------------------------
def test_a_rerun_with_the_same_pins_is_accepted_and_threads_and_the_timeout_may_change(tmp_path, cfg, table, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    assert rs.main(argv(dic, work, cfg, table, out)) == 0
    first = summary_of(out)["parts"][PART]
    assert rs.main(argv(dic, work, cfg, table, out, threads="1", timeout="90")) == 0   # they change no id: the same run
    assert summary_of(out)["parts"][PART]["shards"] == first["shards"]


def test_another_encoder_is_refused(tmp_path, cfg, table, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    rs.main(argv(dic, work, cfg, table, out))
    other = tmp_path / "other_supertok_enc"
    other.write_text(dic.program.read_text(encoding="utf-8") + "\n# another build\n", encoding="utf-8")
    other.chmod(0o755)
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(argv(dic, work, cfg, table, out, encoder=other))


def test_another_byte_table_pin_is_refused(tmp_path, cfg, table, dic):
    import hashlib
    import shutil
    work, out = part(tmp_path, cfg), tmp_path / "out"
    rs.main(argv(dic, work, cfg, table, out))
    moved = tmp_path / "byte_table_2"
    shutil.copytree(dic.byte_table, moved)
    lines = (moved / "byte_table.sha256").read_text(encoding="utf-8").splitlines()
    (moved / "byte_table.sha256").write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n", encoding="utf-8")   # the same files and hashes, another record
    pin = hashlib.sha256((moved / "byte_table.sha256").read_bytes()).hexdigest()
    assert pin != dic.pin
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(argv(dic, work, cfg, table, out, pin=pin, byte_table=moved))


def test_a_summary_without_the_four_pins_cannot_be_continued_in_dictionary_mode(tmp_path, cfg, table, dic):
    """A summary #1540's runner wrote has none of them: a rerun is refused, and so is its verification."""
    work, out = part(tmp_path, cfg), tmp_path / "out"
    rs.main(argv(dic, work, cfg, table, out))
    summary = summary_of(out)
    for key in ("dictionary_sha256", "encoder_sha256", "byte_table_sha256", "threads", "encoder_timeout"):
        del summary["settings"][key]
    (out / "shards_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SystemExit, match="was made with"):
        rs.main(argv(dic, work, cfg, table, out))
    import provenance
    import verify_shards as vs
    from test_verifier_byte_table import spec_of
    problems, _ = vs.verify(out, None, None, table, summary, spec=spec_of(dic), final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=dic.package,
                            encoder=dic.program, threads=2, encoder_timeout=60, byte_table_folder=dic.byte_table, byte_table_sha256=dic.pin)
    assert [p for p in problems if "records no" in p] == [f"the summary records no {k}: a dictionary run pins it" for k in ("dictionary_sha256", "encoder_sha256", "byte_table_sha256")]


def test_the_part_manifest_of_a_finished_part_must_be_there_in_a_streamed_folder(tmp_path, cfg, table, dic):
    import provenance
    import verify_shards as vs
    from test_verifier_byte_table import spec_of
    work, out = part(tmp_path, cfg), tmp_path / "out"
    rs.main(argv(dic, work, cfg, table, out))
    (out / "parts" / "train" / "pk-a" / "part-00000.parquet.json").unlink()
    problems, _ = vs.verify(out, None, None, table, summary_of(out), spec=spec_of(dic), final=work / "01-f2", f2_set=provenance.f2_pin(), dictionary=dic.package,
                            encoder=dic.program, threads=2, encoder_timeout=60, byte_table_folder=dic.byte_table, byte_table_sha256=dic.pin)
    assert "parts/train/pk-a/part-00000.parquet.json: the part manifest of a finished part is missing" in problems


def test_the_writers_command_line_carries_the_pin(tmp_path, cfg, table, dic, monkeypatch):
    seen = []
    real = rs.write_one
    monkeypatch.setattr(rs, "write_one", lambda path, a, row, index: (seen.append((a.byte_table, a.byte_table_sha256)), real(path, a, row, index))[1])
    rs.main(argv(dic, part(tmp_path, cfg), cfg, table, tmp_path / "out"))
    assert seen == [(dic.byte_table, dic.pin)]


def nothing_written(out):
    return not out.exists() or not any(out.iterdir())


def test_a_wrong_pin_is_refused_before_any_part_is_written(tmp_path, cfg, table, dic):
    work, out = part(tmp_path, cfg), tmp_path / "out"
    with pytest.raises(SystemExit, match="run_shards: .*is not the pin.*Nothing was written"):
        rs.main(argv(dic, work, cfg, table, out, pin="0" * 64))
    assert nothing_written(out)


def test_a_changed_table_is_refused_before_any_part_is_written(tmp_path, cfg, table, dic):
    path = dic.byte_table / "byte_table_bytes.bin"
    data = bytearray(path.read_bytes())
    data[300] ^= 1
    path.write_bytes(bytes(data))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="its sha256 is not the one in byte_table.sha256.*Nothing was written"):
        rs.main(argv(dic, part(tmp_path, cfg), cfg, table, out))
    assert nothing_written(out)


@pytest.mark.parametrize("drop, message", [("--encoder", "needs --encoder too"), ("--threads", "needs --threads too"), ("--encoder-timeout", "needs --encoder-timeout too"),
                                           ("--byte-table", "needs --byte-table too"), ("--byte-table-sha256", "needs --byte-table-sha256 too")])
def test_the_dictionary_arguments_have_no_default(tmp_path, cfg, table, dic, drop, message, monkeypatch):
    monkeypatch.setenv("SUPERTOK_ENC", str(dic.program))   # the old fallback: not read any more
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=message):
        rs.main(argv(dic, part(tmp_path, cfg), cfg, table, out, drop=[drop]))
    assert nothing_written(out)


def test_a_tokenizer_json_takes_no_byte_table(tmp_path, cfg, table, dic):
    words = argv(dic, part(tmp_path, cfg), cfg, table, tmp_path / "out", drop=["--dictionary", "--encoder", "--threads", "--encoder-timeout"])
    with pytest.raises(SystemExit, match="belong to --dictionary"):
        rs.main(words + ["--tokenizer", str(dic.package / "tokenizer_p1536.json")])
