"""s12 -- build `chapters/tables.md`, the manuscript's own Tables 1-7.

Why this exists. `chapters/captions.md` carries seven complete main-table captions and
no grids, and the assembled `submission/manuscript.md` contains zero pipe tables: the
paper's primary results existed only as captions describing objects that were not in
the document. This script emits the grids, by the same route as
`analysis/s11_supplement_tables.py`: the source of each table is read from the caption's
own heading line (`### Table 1 [source: \u0060tables.md\u0060 Table 1, abridged]`), the rows are
copied out of `results/tables.md`, and the emitted dimensions are measured afterwards
rather than assumed.

Four of the seven are straight verbatim copies. Three are not, and their caption is the
specification:

  * **Table 1** -- "abridged". Two captions jointly say what the abridgement is: Table 1's
    own ("per-fold values are retained in the main table for `davis/colddrug`; for the
    other five cells they are in Table S1") and Table S1's ("main-text Table 1 ... omits
    the concordance index, the noise floor, and the per-fold values for the five cells
    other than `davis/colddrug`"). The two DISAGREE about the noise floor -- Table 1's
    caption says every mean is printed beside it -- so the noise floor is KEPT here and
    the conflict is reported rather than resolved. Only the concordance column is
    dropped, and the per-fold column only from the five cells.
  * **Table 4** -- "Table 2b summary and Table 2c": three panels, since the sources have
    three different shapes. No panel is re-keyed; panel (b) is a two-row verbatim subset
    of Table 2b's grid, selected by matching the two tests the caption names.
Table 7's bracket used to read "Tables 13a and 13b, as one table" and is now Table 13c.
That pointer was stale, and emitting what it named would have shipped the paper's
calibration table with `[PLACEHOLDER -- to be filled by citation-verifier]` in the
literature-value column of all four published rows, under a caption asserting that the
published values are present with the paper, table and row each was read from. Table 13c
records in its own first line that it IS "the table design § 11.6 calls 'Table 7'".
The objects 13a and 13b still hold -- the per-run provenance of the published and
superseded runs -- and the Table 7 note says so and points at them.

**Two write-time traps, both found by measurement rather than assumption, both of which
every script in `analysis/` that writes a tracked text file can fall into:**

  1. `Path.write_text` and a bare `open(..., "w")` translate "\\n" to `os.linesep`, so on
     Windows they rewrite an LF file as CRLF in full. A seven-paragraph change then
     appears in review as a whole-file diff. Hence `newline="\\n"` here and in
     `s11_supplement_tables.py` -- **not redundant, do not remove.**
  2. A diff over `read_text()` is blind to exactly that, because universal newlines
     normalise it away. When `results/tables.md` was regenerated for the `\\|E(k)\\|`
     fix, the text-level diff showed one changed line and would have shown one changed
     line just the same if the whole file's line endings had been rewritten underneath
     it. **Gate a regeneration of a results artefact at the byte level** (153,744 ->
     153,746 bytes, CRLF count unchanged at 942, one differing line), not the text level.

Usage:
  python -I s12_manuscript_tables.py [--check] [--verify]

Writes `chapters/tables.md` only. Never writes under `results/`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import s11_supplement_tables as s11  # noqa: E402  (shared markdown helpers)

EXP = HERE.parents[1]
PROJECT = EXP.parent
CHAPTERS = PROJECT / "chapters"
CAPTIONS = CHAPTERS / "captions.md"
TABLES_MD = EXP / "results" / "tables.md"
OUT = CHAPTERS / "tables.md"

CAPTION_HEAD_RE = re.compile(r"^### Table (\d+) \[sources?: (.+?)\]\s*$", re.MULTILINE)
# Any source id in the bracket. Matching `Table (\d+[a-z]?)` missed Table 7 entirely,
# whose bracket reads "Tables 13a and 13b" -- the plural -- and the builder's hard-coded
# ids hid the miss. Every builder now takes the parsed list, so a parse failure is loud.
SRC_IN_BRACKET_RE = re.compile(r"\b(\d+[a-z]?)\b")


# --------------------------------------------------------------------------- #
# reading the sources
# --------------------------------------------------------------------------- #
def caption_specs() -> dict:
    """manuscript table number -> {'sources': [...], 'spec': <the bracket text>}.

    Read from `captions.md`'s own heading lines. The brackets are the only statement of
    what each manuscript table is made of, and reading them here is what caught Table 1's
    'abridged' and Table 7's 'as one table'.
    """
    text = CAPTIONS.read_text(encoding="utf-8")
    out = {}
    for m in CAPTION_HEAD_RE.finditer(text):
        n, spec = m.group(1), m.group(2)
        out[int(n)] = {"sources": SRC_IN_BRACKET_RE.findall(spec), "spec": spec}
    return out


def tables_md_text() -> str:
    return TABLES_MD.read_text(encoding="utf-8")


def source_section(text: str, table_id: str) -> str:
    """The text of one `## Table N` / `### Table Nb` section of results/tables.md.

    Bounded by the next heading of the SAME level, so `## Table 1` keeps its six
    `### dataset / regime` sub-blocks (they are part of Table 1, not sections of
    their own) while `### Table 2b` still stops at `### Table 2c`.
    """
    pat = re.compile(r"^(#{2,3}) Table " + re.escape(table_id)
                     + r" \u2014 ", re.MULTILINE)
    m = pat.search(text)
    if not m:
        raise SystemExit(f"results/tables.md has no Table {table_id}")
    level = len(m.group(1))
    nxt = re.compile(r"^#{2," + str(level) + r"} ", re.MULTILINE)
    end = len(text)
    for m2 in nxt.finditer(text, m.end()):
        end = m2.start()
        break
    return text[m.start():end]


def only_table(text: str, table_id: str) -> dict:
    """The single largest markdown table of one source section."""
    ts = s11.find_tables(source_section(text, table_id).splitlines())
    if not ts:
        raise SystemExit(f"Table {table_id}: no markdown table in that section")
    return max(ts, key=lambda d: d["n_rows"])


def pick_table(text: str, table_id: str, n_rows: int) -> dict:
    """The table of a section having exactly `n_rows` data rows."""
    ts = [t for t in s11.find_tables(source_section(text, table_id).splitlines())
          if t["n_rows"] == n_rows]
    if len(ts) != 1:
        raise SystemExit(f"Table {table_id}: {len(ts)} tables with {n_rows} rows")
    return ts[0]


# --------------------------------------------------------------------------- #
# row surgery (Table 1 only)
# --------------------------------------------------------------------------- #
CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")


def cells(line: str) -> list[str]:
    """A markdown row's cells, splitting only on UNescaped pipes."""
    return [c.strip() for c in CELL_SPLIT_RE.split(line.strip())[1:-1]]


def row(cs: list[str]) -> str:
    return "| " + " | ".join(cs) + " |"


def drop_columns(t: dict, names: list[str]) -> dict:
    """Return a copy of table `t` without the named columns.

    Cell contents are the source's own strings; only the re-join is this script's.
    Indices are resolved from the header, never hard-coded, so a column added upstream
    cannot silently shift which one is dropped.
    """
    head = cells(t["header"])
    idx = []
    for nm in names:
        if nm not in head:
            raise SystemExit(f"column {nm!r} not in header: {head}")
        idx.append(head.index(nm))
    keep = [i for i in range(len(head)) if i not in idx]
    out_rows = []
    for ln in t["rows"]:
        cs = cells(ln)
        if len(cs) != len(head):
            raise SystemExit(f"row has {len(cs)} cells, header has {len(head)}: {ln}")
        out_rows.append(row([cs[i] for i in keep]))
    return {"header": row([head[i] for i in keep]),
            "sep": "|" + "---|" * len(keep),
            "rows": out_rows, "n_rows": len(out_rows), "n_cols": len(keep)}


# --------------------------------------------------------------------------- #
# the seven tables
# --------------------------------------------------------------------------- #
def render(t: dict) -> list[str]:
    return [t["header"], t["sep"]] + t["rows"]


def need(sources: list[str], k: int, n: int) -> list[str]:
    if len(sources) != k:
        raise SystemExit(f"Table {n}: caption names {len(sources)} sources "
                         f"{sources}, this builder expects {k}")
    return sources


def build_t1(text: str, sources: list[str]) -> tuple[list[str], list[tuple]]:
    """Table 1, abridged: the six per-cell blocks of results/tables.md Table 1.

    Drops `CI (concordance)` from every block and `per-fold MSE` from the five blocks
    other than `davis/colddrug`, which the caption keeps. The noise floor is kept; see
    the module docstring for the caption conflict that decision reports.
    """
    src = need(sources, 1, 1)[0]
    sec = source_section(text, src).splitlines()
    labels = [ln for ln in sec if ln.startswith("### ")]
    ts = s11.find_tables(sec)
    if len(ts) != 6 or len(labels) != 6:
        raise SystemExit(f"Table 1: expected 6 blocks, found {len(ts)} tables / "
                         f"{len(labels)} labels")
    lines, dims = [], []
    for label, t in zip(labels, ts):
        name = label[4:].strip()
        drop = ["CI (concordance)"]
        if name != "davis / colddrug":
            drop.append("per-fold MSE")
        a = drop_columns(t, drop)
        lines += [f"**{name}**", ""] + render(a) + [""]
        dims.append((name, a["n_rows"], a["n_cols"]))
    return lines, dims


def build_t4(text: str, sources: list[str]) -> tuple[list[str], list[tuple]]:
    """Table 4: the four-member family, the two deciding rows, and row 4a's detail."""
    s_fam, s_detail = need(sources, 2, 4)
    fam = pick_table(text, s_fam, 4)          # the convention summary
    grid = pick_table(text, s_fam, 36)        # the per-test grid
    detail = pick_table(text, s_detail, 8)    # row 4a, quantity/value

    # The two rows the caption names, selected by their own cells -- not by position.
    want = [("davis / coldtarget", "M3_mlp", "C2_ligand_only"),
            ("kiba / random", "M3_mlp", "C1b_rf_ecfp_aac")]
    chosen = []
    for key in want:
        hits = [ln for ln in grid["rows"] if tuple(cells(ln)[:3]) == key]
        if len(hits) != 1:
            raise SystemExit(f"Table 4: {len(hits)} grid rows match {key}")
        chosen.append(hits[0])
    two = {"header": grid["header"], "sep": grid["sep"], "rows": chosen,
           "n_rows": len(chosen), "n_cols": grid["n_cols"]}

    lines = (["**(a) The four-member counterfactual family.**", ""] + render(fam) + [""]
             + ["**(b) The two rows the ruling decides** (verbatim rows of the 36-test "
                "grid; the full grid is Table S5).", ""] + render(two) + [""]
             + ["**(c) Row 4a in detail** (`davis/coldtarget M3_mlp` vs "
                "`C2_ligand_only`).", ""] + render(detail) + [""])
    dims = [("(a) family", fam["n_rows"], fam["n_cols"]),
            ("(b) deciding rows", two["n_rows"], two["n_cols"]),
            ("(c) row 4a detail", detail["n_rows"], detail["n_cols"])]
    return lines, dims


def build_verbatim(text: str, sources: list[str], n: int) -> tuple[list[str],
                                                                  list[tuple]]:
    src = need(sources, 1, n)[0]
    t = only_table(text, src)
    return render(t) + [""], [(f"tables.md Table {src}", t["n_rows"], t["n_cols"])]


SPECIAL = {1: build_t1, 4: build_t4}

NOTES = {
    1: "`M2_graphdta` rows are printed in full but are **not calibration-supported** "
       "(Table 7); no claim about GraphDTA as published rests on any row of them. "
       "Per-fold values are retained for `davis/colddrug` only; for the other five "
       "cells they are in Table S1. The concordance index is in Table S1.",
    4: "Row 4b's interval, p-value and sign census are test 21 of Table 2; "
       "`results/tables.md` Table 2c states them in prose rather than in a grid, and "
       "they are not retyped here. The SD-convention hinge row the caption also names, "
       "`davis/random M1_deepdta` vs `C1b_rf_ecfp_aac`, is in Table S5 with all 36 "
       "tests under all four conventions.",
    7: "The published figures, the per-row attribution and the gaps are this table's "
       "own columns. The **published R6 runs** it compares are the four fixed-budget "
       "runs of `results/tables.md` Table 13a, and the **superseded patience-stopped "
       "runs** named in the first locked sentence are Table 13b: neither block of "
       "per-run provenance (budget mode, best epoch, run id, our floor on that split) "
       "is reproduced here, and both are in Table 13a/13b of the deposit. The "
       "correlation columns the caption records as deliberately unfilled are columns "
       "of those two tables, not of this one.",
}


def build_all() -> tuple[list[str], list[tuple]]:
    text = tables_md_text()
    specs = caption_specs()
    if sorted(specs) != list(range(1, 8)):
        raise SystemExit(f"captions.md declares tables {sorted(specs)}, expected 1-7")
    lines = [
        "# Tables",
        "",
        "Main Tables 1-7. **Captions are in `chapters/captions.md`**, keyed by the same "
        "number; they are not repeated here, so the two files describe each object once "
        "each. Every grid below is emitted by `experiment/analysis/"
        "s12_manuscript_tables.py` from `experiment/results/tables.md`; no value is "
        "transcribed by hand. The source object and any abridgement are named under each "
        "heading.",
        "",
        "---",
        "",
    ]
    report = []
    for n in range(1, 8):
        spec = specs[n]
        lines += [f"## Table {n}", "",
                  # `spec` already names the file, e.g. "`tables.md` Table 1, abridged";
                  # prefixing it printed the filename twice.
                  f"*Source: {spec['spec']}. "
                  f"Caption: `chapters/captions.md` \u2192 Table {n}.*", ""]
        if n in SPECIAL:
            body, dims = SPECIAL[n](text, spec["sources"])
        else:
            body, dims = build_verbatim(text, spec["sources"], n)
        lines += body
        if n in NOTES:
            lines += [NOTES[n], ""]
        report.append((n, spec["sources"], dims))
    return lines, report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="measure, write nothing")
    ap.add_argument("--verify", action="store_true",
                    help="re-read chapters/tables.md and re-measure it")
    args = ap.parse_args()

    if args.verify:
        return verify()

    lines, report = build_all()
    print(f"{'tbl':4} {'source(s)':18} panel / block                 rows x cols")
    for n, srcs, dims in report:
        for i, (name, r, c) in enumerate(dims):
            print(f"{('T%d' % n) if i == 0 else '':4} "
                  f"{(','.join(srcs)) if i == 0 else '':18} {name:28}  {r:3} x {c:2}")
    if args.check:
        print("\n--check: nothing written")
        return 0
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nwrote", OUT)
    return verify()


def verify() -> int:
    """Re-read the written file and measure it; check the verbatim rows are identical."""
    text = tables_md_text()
    out = OUT.read_text(encoding="utf-8")
    secs = s11.section_bounds(out, re.compile(r"^## Table (\d+)$", re.MULTILINE),
                              s11.ANY_H2_RE)
    print("\nre-read from", OUT)
    rc = 0
    for n in sorted(secs, key=int):
        a, b = secs[n]
        ts = s11.find_tables(out[a:b].splitlines())
        shapes = ", ".join(f"{t['n_rows']}x{t['n_cols']}" for t in ts)
        print(f"  Table {n:2}: {len(ts)} grid(s), {shapes}")
    # Verbatim tables must still be line-identical to their source objects.
    specs = caption_specs()
    for n in (2, 3, 5, 6, 7):
        src = specs[n]["sources"][0]
        s = only_table(text, src)
        a, b = secs[str(n)]
        t = max(s11.find_tables(out[a:b].splitlines()), key=lambda d: d["n_rows"])
        same = render(s) == render(t)
        print(f"  Table {n} vs tables.md Table {src:3}: line-identical={same}")
        rc |= 0 if same else 4
    return rc


if __name__ == "__main__":
    sys.exit(main())
