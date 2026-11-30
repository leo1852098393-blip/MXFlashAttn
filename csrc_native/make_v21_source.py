"""Write the v21 decode kernel out of the frozen v16 source.

The v20 kernel bounded the index of a page id with the number of pages of the
sequence, and the operator level measured that bound to be expensive: three to
eighteen per cent slower than the champion, at every shape of the batch axis.
The bound of v20 needs a running time integer division, because the page size
is a running time value, and it needs a value of its own, which is live beside
everything else the decode keeps in registers.

The bound of v21 asks a different question and needs nothing new.

A page belongs to a sequence when its first key is inside the sequence, so the
page id of a tile may be read exactly when the tile has a key inside the
sequence, that is when the first key of the tile is below the length of the
sequence.  The kernel already holds the first key of the tile and the length
of the sequence:  the first key is the argument of the helper and the length
is what the mask of the softmax uses.  So the check costs one comparison and
one register that is already there, it adds no division, and it adds no
dependency that the kernel did not already have.

The page id of the second page of a tile is read under the same rule, with the
first key of that page.

The rule is exact.  A tile whose first key is below the length of the
sequence has at least one key to attend to, and the page of that key is a page
the request owns.  A tile whose first key is at or above the length of the
sequence has none, and its page id is not read:  the value that the helper
returns is then the zero page, which is inside the cache, and the keys of that
tile are masked out of the softmax anyway.

The v16 source is frozen:  this script writes the v21 source out of it.

usage:
    python make_v21_source.py [v16 source] [v21 source]
"""

from __future__ import annotations

import pathlib
import sys


REPO = pathlib.Path(__file__).resolve().parent
DEFAULT_SRC = REPO / "mma_decode_kernel_v16.cpp"
DEFAULT_OUT = REPO / "mma_decode_kernel_v21.cpp"


def _nl(text: str) -> str:
    """The newline the source uses, so the patterns match whatever it is."""
    return "\r\n" if "\r\n" in text else "\n"


def _patch(text: str, old: str, new: str, count: int | None, what: str) -> str:
    """Replace a pattern, refusing to guess how often it occurs."""
    nl = _nl(text)
    old = old.replace("\n", nl)
    new = new.replace("\n", nl)
    found = text.count(old)
    if count is not None and found != count:
        raise SystemExit("%s: expected %d occurrence(s), found %d"
                         % (what, count, found))
    if found == 0:
        raise SystemExit("%s: the pattern is not in the source" % what)
    return text.replace(old, new)


def make(src: str) -> str:
    """Return the v21 source out of the v16 source."""
    # 1. the helper that reads the page ids of a tile
    text = _patch(
        src,
        """static __device__ __forceinline__ void load_page_ids(
    const int *__restrict__ block_table, int bt_base, int bt_stride, bool paged,
    int page_size, int max_pages, int ps_shift, int k0, int &p_lo, int &blk0, int &blk1) {
  p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
  blk0 = 0;
  blk1 = 0;
  if (!paged) return;
  if (p_lo >= 0 && p_lo < bt_stride)
    blk0 = clamp_page_id(block_table[bt_base + p_lo], max_pages);
  if (p_lo + 1 >= 0 && p_lo + 1 < bt_stride)
    blk1 = clamp_page_id(block_table[bt_base + p_lo + 1], max_pages);
}""",
        """static __device__ __forceinline__ void load_page_ids(
    const int *__restrict__ block_table, int bt_base, int bt_stride, bool paged,
    int page_size, int max_pages, int seq_len, int ps_shift, int k0,
    int &p_lo, int &blk0, int &blk1) {
  /* v21: a page belongs to the sequence when its first key is inside the
   * sequence, so the page id of a tile may be read exactly when the tile has
   * a key inside the sequence.  The first key of the tile is the argument of
   * this helper and the length of the sequence is what the mask of the
   * softmax uses, so the check costs one comparison and no value that the
   * decode does not already hold:  no division, and no dependency that the
   * decode did not already have.
   *
   * The v16 kernel reads the page id of a tile that is past the end of the
   * sequence, because it bounds the index with the stride of the row and a
   * row of a service is as long as the pool allows.  The page id it reads
   * there belongs to a request that is gone, or to no pool at all, and the
   * address it turns into is outside the cache:  the read faults and the
   * engine dies. */
  p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
  blk0 = 0;
  blk1 = 0;
  if (!paged) return;
  if (p_lo >= 0 && p_lo < bt_stride && k0 < seq_len)
    blk0 = clamp_page_id(block_table[bt_base + p_lo], max_pages);
  const int k1 = (ps_shift >= 0) ? ((p_lo + 1) << ps_shift)
                                 : ((p_lo + 1) * page_size);
  if (p_lo + 1 >= 0 && p_lo + 1 < bt_stride && k1 < seq_len)
    blk1 = clamp_page_id(block_table[bt_base + p_lo + 1], max_pages);
}""",
        1,
        "load_page_ids",
    )

    # 2. the staging helper reads a page id of its own when the tile is larger
    #    than a page:  the same rule applies there
    text = _patch(
        text,
        """        const int blk = block_table[bt_base + pg];""",
        """        const int pgk = (ps_shift >= 0) ? (pg << ps_shift) : (pg * page_size);
        const int blk = (pg >= 0 && pg < bt_stride && pgk < seq_len)
                            ? block_table[bt_base + pg] : 0;""",
        1,
        "load_kv_tile page id read",
    )

    # 3. the call sites: the helper needs the length of the sequence, which the
    #    kernel already holds
    text = _patch(
        text,
        """load_page_ids(block_table, bt_base, bt_stride, paged, page_size, max_pages,""",
        """load_page_ids(block_table, bt_base, bt_stride, paged, page_size, max_pages, seq_len,""",
        None,
        "load_page_ids call sites",
    )

    # 4. nothing else changes:  the kernel keeps the stride of the row, the
    #    length of the sequence and the shift of the page size as they were
    return text


def check(src: str, v21: str) -> None:
    """Refuse to write a source that does not hold the rule."""
    if "k0 < seq_len" not in v21:
        raise SystemExit("v21: the rule of the page is missing")
    if "load_page_ids(block_table, bt_base, bt_stride, paged, page_size, max_pages, seq_len," not in v21:
        raise SystemExit("v21: a call site does not pass the length")
    if "max_pages, ps_shift," in v21:
        raise SystemExit("v21: a call site still passes the shift where the "
                         "length belongs")
    if "int page_size, int max_pages, int seq_len, int ps_shift, int k0," not in v21:
        raise SystemExit("v21: the order of the arguments of the helper does "
                         "not match the order of the call sites")
    if "page_bound" in v21 or "seq_pages" in v21:
        raise SystemExit("v21: the bound of v20 is still in the source")
    if "(seq_len + page_size - 1) / page_size" in v21:
        raise SystemExit("v21: the division of the bound of v20 is still in "
                         "the source")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    src_path = pathlib.Path(argv[0]) if len(argv) > 0 else DEFAULT_SRC
    out_path = pathlib.Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    raw = src_path.read_bytes().decode("utf-8")
    src = raw.replace("\r\n", "\n")
    v21 = make(src)
    check(src, v21)
    data = v21.replace("\n", _nl(v21)).encode("utf-8")
    out_path.write_bytes(data)
    print("wrote %s (%d bytes) out of %s" % (out_path, len(data), src_path))
    print("  %d call sites of load_page_ids"
          % v21.count("load_page_ids(block_table, bt_base, bt_stride, paged, "
                      "page_size, max_pages, seq_len,"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
