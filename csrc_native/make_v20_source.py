"""Write the v20 decode kernel out of the frozen v16 source.

The v16 source is frozen: it is the source of the measured champion and of the
published evidence, so it is not edited.  This script writes the v20 source
out of it, and the change is one bound.

The fault
---------
A service hands the decode a block table whose rows are as long as the pool
allows, while only the first pages of a row belong to the request that owns it.
The slots of a row that the request does not use hold the page ids of the
requests that used the row before.  The v16 kernel bounds the *index* of a
page id with the stride of the row, so a page id that is read past the end of
the sequence is a page id of a previous request, or a page id no pool holds at
all.

The prologue of a split reads the page ids of the tile it stages before it
knows whether the split has any tile at all.  A split count above one cuts a
sequence into slices that do not divide it, so the last slices start past the
end of the sequence.  Their prologue reads a page id that belongs to nobody,
turns it into an address, and the read faults: the whole engine dies with an
illegal memory access, not with a wrong number.

The bisect that pinned this down is in the operator level probe: the fault
needs all three of a split count above one, a row wider than the sequence
needs, and a page id outside the pool in the tail of the row.  Remove any one
and the fault is gone.  The champion build (v17) faults as well, so this is
not a property of the swizzled layout.

The fix
-------
The pages of a request are the first pages of its row, so a page id read
inside the bound of the pages of the *sequence* is a page this request owns,
and the address it produces is inside the cache by construction.  The v20
kernel therefore bounds the index of a page id with

    page_bound = min( ceil(seq_len / page_size), bt_stride )

instead of with the stride of the row.  The value of the page id is not
touched, so the kernel does not gain the dependency on the load that the pool
clamp (MXFA_CLAMP_PAGE) costs: that clamp was measured at +34 % at a batch of
sixty four and +27 % at a batch of one, and it was rejected.  The bound here
comes from the sequence length, which the kernel already has, and the only
extra work is one integer division and one comparison per CTA.

The change is an identity in the geometry of the operator bench, because the
bench builds the rows of its block table exactly as long as the sequence
needs: the bound of the row and the bound of the sequence are the same number
there.  The champion therefore keeps its speed, and the fix only shows where
the two bounds differ, which is the service.

usage:
    python make_v20_source.py [v16 source] [v20 source]
"""

from __future__ import annotations

import pathlib
import sys


REPO = pathlib.Path(__file__).resolve().parent
DEFAULT_SRC = REPO / "mma_decode_kernel_v16.cpp"
DEFAULT_OUT = REPO / "mma_decode_kernel_v20.cpp"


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
    """Return the v20 source out of the v16 source."""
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
    const int *__restrict__ block_table, int bt_base, int page_bound, bool paged,
    int page_size, int max_pages, int ps_shift, int k0, int &p_lo, int &blk0, int &blk1) {
  /* v20: the bound is the number of pages of the sequence, and not the
   * stride of the row.  The pages of a request are the first pages of its
   * row, so a page id read inside this bound is a page this request owns and
   * the address it produces is inside the cache by construction.  The v16
   * kernel bounds the index with the stride of the row, so a split that
   * starts past the end of the sequence reads a page id of a request that is
   * gone, or of no pool at all, and the read faults.  The value of the page
   * id is not touched, so this bound costs no dependency on the load. */
  p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
  blk0 = 0;
  blk1 = 0;
  if (!paged) return;
  if (p_lo >= 0 && p_lo < page_bound)
    blk0 = clamp_page_id(block_table[bt_base + p_lo], max_pages);
  if (p_lo + 1 >= 0 && p_lo + 1 < page_bound)
    blk1 = clamp_page_id(block_table[bt_base + p_lo + 1], max_pages);
}""",
        1,
        "load_page_ids",
    )

    # 2. the staging helper: the bound of the page id index it reads itself
    text = _patch(
        text,
        """    const int *__restrict__ block_table, int bt_base, int bt_stride, bool paged,
    int page_size, int ps_shift, int seq_len, int Hkv, int k0, int rem,""",
        """    const int *__restrict__ block_table, int bt_base, int page_bound, bool paged,
    int page_size, int ps_shift, int seq_len, int Hkv, int k0, int rem,""",
        1,
        "load_kv_tile signature",
    )
    text = _patch(
        text,
        """        const int blk = block_table[bt_base + pg];""",
        """        const int blk = (pg >= 0 && pg < page_bound) ? block_table[bt_base + pg] : 0;""",
        1,
        "load_kv_tile page id read",
    )

    # 3. the call sites: they pass the bound of the page id, not the row stride
    #    (the sites break the line at different places, so the pattern stops
    #    before the line break and covers all of them)
    text = _patch(
        text,
        """load_page_ids(block_table, bt_base, bt_stride, paged, page_size, max_pages,""",
        """load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages,""",
        None,
        "load_page_ids call sites",
    )
    text = _patch(
        text,
        """kbase, vbase, block_table, bt_base, bt_stride, paged, page_size,""",
        """kbase, vbase, block_table, bt_base, page_bound, paged, page_size,""",
        None,
        "load_kv_tile call sites",
    )

    # 4. the bound itself, computed once per CTA
    text = _patch(
        text,
        """  const int bt_base = (int)((size_t)bid * bt_stride);""",
        """  const int bt_base = (int)((size_t)bid * bt_stride);
  /* v20: the number of pages this sequence owns, and the bound of the index
   * of a page id.  The pages of a request are the first pages of its row, so
   * a page id read inside this bound is a page this request owns.  A split
   * that starts past the end of the sequence reads no page id at all, and
   * its address falls inside the cache: the v16 kernel read the page id of
   * the row there, which is a page of a request that is gone. */
  const int seq_pages = (page_size > 0 && seq_len > 0)
                            ? ((seq_len + page_size - 1) / page_size)
                            : 0;
  const int page_bound = (seq_pages < bt_stride) ? seq_pages : bt_stride;""",
        1,
        "the declaration of the bound",
    )

    # 5. the bound has to be known before the prologue reads the first page ids
    return text


def check(src: str, v20: str) -> None:
    """Refuse to write a source that still holds the old bound."""
    if "int bt_base, int bt_stride, bool paged" in v20:
        raise SystemExit("v20: a helper still bounds with the row stride")
    if "load_page_ids(block_table, bt_base, bt_stride" in v20:
        raise SystemExit("v20: a call site of load_page_ids still passes the "
                         "row stride")
    if "bt_base, bt_stride, paged" in v20:
        raise SystemExit("v20: a call site of load_kv_tile still passes the "
                         "row stride")
    if v20.count("page_bound") < 10:
        raise SystemExit("v20: the bound does not appear often enough")
    if "const int page_bound = (seq_pages < bt_stride) ? seq_pages : bt_stride;" not in v20:
        raise SystemExit("v20: the declaration of the bound is missing")
    if "bt_stride" in v20.split("static __device__ __forceinline__ void load_page_ids(")[1].split("}")[0]:
        raise SystemExit("v20: load_page_ids still mentions the row stride")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    src_path = pathlib.Path(argv[0]) if len(argv) > 0 else DEFAULT_SRC
    out_path = pathlib.Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    raw = src_path.read_bytes().decode("utf-8")
    src = raw.replace("\r\n", "\n")
    v20 = make(src)
    check(src, v20)
    data = v20.replace("\n", _nl(v20)).encode("utf-8")
    out_path.write_bytes(data)
    print("wrote %s (%d bytes) out of %s" % (out_path, len(data), src_path))
    print("  %d call sites of load_page_ids, %d of load_kv_tile"
          % (v20.count("load_page_ids(block_table, bt_base, page_bound"),
             v20.count("kbase, vbase, block_table, bt_base, page_bound")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
