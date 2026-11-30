"""Write the v22 decode kernel: the bound of v20 without the division.

The v20 kernel bounds the index of a page id with the number of pages of the
sequence, and it computes that number with a running time integer division,
because the page size is a running time value.  The operator level measured
v20 at three to eighteen per cent slower than the champion.

This script writes the v22 source, which is the v20 source with the division
replaced by a shift:  the page size is a power of two in every build of the
campaign, so the shift of the page size is exact and the division is not
needed.  The v22 source is a probe, not a candidate:  it tells the division
apart from the value that the bound needs, because v22 still needs the value
and v21 does not.

usage:
    python make_v22_source.py [v20 source] [v22 source]
"""

from __future__ import annotations

import pathlib
import sys


REPO = pathlib.Path(__file__).resolve().parent
DEFAULT_SRC = REPO / "mma_decode_kernel_v20.cpp"
DEFAULT_OUT = REPO / "mma_decode_kernel_v22.cpp"


OLD = """  const int seq_pages = (page_size > 0 && seq_len > 0)
                            ? ((seq_len + page_size - 1) / page_size)
                            : 0;"""

NEW = """  const int seq_pages = (page_size > 0 && seq_len > 0)
                            ? ((ps_shift >= 0)
                                   ? ((seq_len + page_size - 1) >> ps_shift)
                                   : ((seq_len + page_size - 1) / page_size))
                            : 0;"""


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    src_path = pathlib.Path(argv[0]) if len(argv) > 0 else DEFAULT_SRC
    out_path = pathlib.Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    raw = src_path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    src = raw.replace("\r\n", "\n")
    old = OLD.replace("\n", nl)
    new = NEW.replace("\n", nl)
    if src.count(OLD) != 1:
        raise SystemExit("the bound of v20 is not the one this script knows")
    out = src.replace(OLD, NEW)
    data = out.replace("\n", nl).encode("utf-8")
    out_path.write_bytes(data)
    print("wrote %s (%d bytes) out of %s" % (out_path, len(data), src_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
