"""The arguments of dictionary mode, in one place: --encoder, --threads, --encoder-timeout, --byte-table, --byte-table-sha256.

The shard writer, run_shards.py and verify_shards.py read the same five. Each is required with --dictionary and none has a default (TSAI, 6 Dec:
no stage value has a default in the code), so the encoder is the file given (not $SUPERTOK_ENC, not the PATH), the thread count and the time an
encoder may take are the run's, and the byte table is the pinned one. With --tokenizer none of them may be given.

  --encoder           the supertok_enc binary (a file that can be run)
  --threads           the encoder's threads (a whole number of 1 or more)
  --encoder-timeout   seconds a batch (sent, encoded and read back) and the encoder's stop may take; then it is killed (a number above 0)
  --byte-table        the folder of the plain byte table: its three files and byte_table.sha256
  --byte-table-sha256 the sha256 of that folder's byte_table.sha256, the one value that pins the table (pipeline/byte_table.py)
"""
import math
import os
from pathlib import Path

ARGUMENTS = {"encoder": "--encoder", "threads": "--threads", "encoder_timeout": "--encoder-timeout", "byte_table": "--byte-table",
             "byte_table_sha256": "--byte-table-sha256"}


def add_arguments(ap):
    """The five arguments, none with a default."""
    ap.add_argument("--encoder", type=Path, default=None, help="dictionary mode: KE2's supertok_enc binary (no $SUPERTOK_ENC or PATH lookup)")
    ap.add_argument("--threads", type=int, default=None, help="dictionary mode: the encoder's threads")
    ap.add_argument("--encoder-timeout", type=float, default=None,
                    help="dictionary mode: seconds a batch of documents and the encoder's stop may take before the encoder is killed")
    ap.add_argument("--byte-table", type=Path, default=None, help="dictionary mode: the folder of the plain byte table (its three files and byte_table.sha256)")
    ap.add_argument("--byte-table-sha256", default=None, help="dictionary mode: the sha256 of that folder's byte_table.sha256 (the one value that pins the table)")


def arguments_problem(a):
    """Why the arguments do not go with the mode (--dictionary needs all five and takes sensible values; --tokenizer takes none), or None."""
    given = [ARGUMENTS[k] for k in ARGUMENTS if getattr(a, k, None) is not None]
    if getattr(a, "dictionary", None) is None:
        return f"{', '.join(given)} belong to --dictionary" if given else None
    missing = [ARGUMENTS[k] for k in ARGUMENTS if getattr(a, k, None) is None]
    if missing:
        return f"--dictionary needs {', '.join(missing)} too (no argument has a default)"
    if isinstance(a.threads, bool) or not isinstance(a.threads, int) or a.threads < 1:
        return f"--threads {a.threads!r} is not a whole number of 1 or more"
    if not isinstance(a.encoder_timeout, (int, float)) or isinstance(a.encoder_timeout, bool) or not math.isfinite(a.encoder_timeout) or not a.encoder_timeout > 0:
        return f"--encoder-timeout {a.encoder_timeout!r} is not a number of seconds above 0"
    if not Path(a.encoder).is_file():
        return f"the encoder {a.encoder} is not a file"
    if not os.access(a.encoder, os.X_OK):
        return f"the encoder {a.encoder} is not a program (it cannot be run)"
    return None


def argv(a):
    """The command-line words of the five arguments, for a script that starts the writer."""
    return ["--encoder", str(a.encoder), "--threads", str(a.threads), "--encoder-timeout", str(a.encoder_timeout),
            "--byte-table", str(a.byte_table), "--byte-table-sha256", a.byte_table_sha256]
