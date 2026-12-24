"""s11 -- fill the exported-table stubs in `chapters/supplement.md` from the artefacts.

Why this exists. Seven supplementary tables total ~2,900 numeric cells. Transcribing
them by hand would introduce exactly the class of error the apparatus exists to prevent:
a single wrong digit in a supplement is indistinguishable from fabrication to a reader
who checks it against the deposit. So the writer left a stub naming each table's source
object and its dimensions, and this script emits the rows from that source instead.

What it does, per stub:

  1. reads the stub's own `*Source: ...*` line to resolve which object in
     `results/tables.md` it names -- never a list kept anywhere else;
  2. extracts that object's markdown rows **verbatim** (header, separator and data
     lines are copied byte for byte out of `results/tables.md`; nothing is reformatted,
     so no value passes through a format string on this path);
  3. substitutes the rows for the stub's placeholder paragraph only, leaving the
     caption and every constraint note around it untouched;
  4. re-reads the written file and measures each emitted table's row and column count
     against the dimensions the stub declared, reporting what it measured.

Table S1 is the one exception and is built from the CSVs rather than copied: its stub
declares 82 rows, and `results/tables.md` Table 1 prints only the 54 rows of the six
main-grid cells. The 82-row superset exists only in `results/main_table.csv`. See
`build_s1` for the column mapping and `REPORT NOTES` in the run output.

Usage:
  python -I s11_supplement_tables.py [--supplement PATH] [--tables PATH]
                                     [--check] [--verify-only]

  --check        emit and measure, write nothing
  --verify-only  do not emit; re-measure the tables already in the supplement and
                 re-compare each one, line by line, against its source object

Writes `chapters/supplement.md` in place. Writes nothing under `results/`.

**`newline="\\n"` on the write is load-bearing -- do not remove it as redundant.**
`Path.write_text` and a bare `open(..., "w")` translate "\\n" to `os.linesep`, so on
Windows the first run of this script rewrote all 689 lines of the supplement as CRLF
while every other file in `chapters/` is LF. A seven-paragraph change then appears in
review as a whole-file diff, which is invisible in a summary and unreviewable in a
diff. Every script in `analysis/` that writes a tracked text file can fall into this.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve()
EXP = HERE.parents[1]
PROJECT = EXP.parent
RESULTS = EXP / "results"
SUPPLEMENT = PROJECT / "chapters" / "supplement.md"
TABLES_MD = RESULTS / "tables.md"

# The placeholder paragraph the writer left behind, e.g.
#   **[TO BE EXPORTED. 22 rows x 10 columns.]**
# S1's stub closes `.**]` rather than `]**`, so both orders are accepted; matching only
# one silently skipped it, which is why the mismatch report also lists stubs not found.
STUB_RE = re.compile(r"\*\*\[TO BE EXPORTED.*?(?:\]\*\*|\*\*\])", re.DOTALL)
DIMS_RE = re.compile(r"(\d+)\s*rows\s*[x\u00d7]\s*(\d+)\s*columns")
SECTION_RE = re.compile(r"^## Table (S\d+[a-z]?) \u2014 ", re.MULTILINE)
SOURCE_RE = re.compile(r"`results/tables\.md`\s*Table\s*(\d+[a-z]?)")
SEP_RE = re.compile(r"^\|[\s:|\-]+\|\s*$")


# --------------------------------------------------------------------------- #
# markdown helpers
# --------------------------------------------------------------------------- #
def n_cols(sep_line: str) -> int:
    """Column count of a markdown table, read from its separator row.

    The separator is authoritative: a header cell may itself contain an unescaped
    `|` (Table 8's `|E(k)|` does), which makes the header split into more fields
    than the table has columns.
    """
    return len(sep_line.strip().strip("|").split("|"))


def find_tables(lines: list[str]) -> list[dict]:
    """Every markdown table in `lines`.

    `char_start`/`char_end` are offsets into "\\n".join(lines), so a caller holding the
    section's own text can splice a table out of it. The supplement is LF-only (see the
    `newline="\\n"` note in `main`), so a line costs len(line) + 1 characters.
    """
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln) + 1
    out, i = [], 0
    while i < len(lines) - 1:
        if lines[i].lstrip().startswith("|") and SEP_RE.match(lines[i + 1]):
            start = i
            header, sep = lines[i], lines[i + 1]
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(lines[j])
                j += 1
            out.append({"header": header, "sep": sep, "rows": rows,
                        "start": start, "end": j, "n_rows": len(rows),
                        "n_cols": n_cols(sep),
                        "char_start": starts[start],
                        "char_end": starts[j - 1] + len(lines[j - 1])})
            i = j
        else:
            i += 1
    return out


ANY_H2_RE = re.compile(r"^## ", re.MULTILINE)          # supplement section break
ANY_H23_RE = re.compile(r"^#{2,3} ", re.MULTILINE)     # tables.md, which uses ### too


def section_bounds(text: str, pattern: re.Pattern,
                   stop: re.Pattern | None = None) -> dict:
    """heading id -> (start, end) character offsets of each section.

    A section ends at the next heading, matching `pattern` or not. Bounding only on
    matching headings let the last one run to end of file, so `Table S16` swallowed
    the `## Supplementary figures` list and the verifier measured that table instead
    of S16's own.
    """
    stops = {m.start() for m in pattern.finditer(text)}
    if stop is not None:
        stops |= {m.start() for m in stop.finditer(text)}
    stops.add(len(text))
    out = {}
    for m in pattern.finditer(text):
        pos = m.start()
        out[m.group(1)] = (pos, min(s for s in stops if s > pos))
    return out


def tables_md_sections(text: str) -> dict:
    """source id ('1', '2b', ...) -> list of markdown tables in that section."""
    pat = re.compile(r"^#{2,3} Table (\d+[a-z]?) \u2014 ", re.MULTILINE)
    out = {}
    for name, (a, b) in section_bounds(text, pat, ANY_H23_RE).items():
        out[name] = find_tables(text[a:b].splitlines())
    return out


# --------------------------------------------------------------------------- #
# Table S1: built from the CSVs, because tables.md Table 1 holds only 54 of its 82 rows
# --------------------------------------------------------------------------- #
def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(s: str, nd: int) -> str:
    """Format one CSV field. The digits come from the file; only the width is ours."""
    if s is None or s == "":
        return "\u2014"
    return f"{float(s):.{nd}f}"


# A generated note is marked so `--replace` can find and supersede it instead of
# stacking a second copy under the table.
NOTE_MARK = "<!-- s11:note"


def wrap(text: str, width: int = 95) -> str:
    """Wrap a generated paragraph to the width the rest of the supplement uses."""
    return textwrap.fill(text, width=width, break_long_words=False,
                         break_on_hyphens=False)


def build_s1() -> dict:
    """All 82 rows of `main_table.csv`, with Table 1's columns.

    Column mapping, so a reader can check every cell against a named file and field:

      dataset, regime, arm, setting                 main_table.csv, verbatim
      fold MSE mean +- SD                           mse_mean, mse_sd
      per-fold MSE                                  per_fold.csv mse, ordered by fold
      pooled MSE / BCa 95 % CI / n_units            stats.csv, the 54 grouped_bootstrap
                                                    rows with an empty setting_b
      CI (concordance)                              main_table.csv ci_mean
      const-predictor floor, noise floor            const_floor_mse_mean,
                                                    noise_floor_mse_mean
      n_folds_flagged                               n_folds_flagged, flagged_folds
      quarantine_status / budget / params           quarantine_status,
                                                    training_budget_mode, params_source

    Pooled MSE, the BCa interval and n_units are stored for the 54 main-grid
    (dataset, regime, setting) cells only; the 23 A5 and 8 calibration rows have no
    such artefact and their cells are left em-dashed rather than computed here.
    """
    mt = read_csv_rows(RESULTS / "main_table.csv")
    pf = read_csv_rows(RESULTS / "per_fold.csv")
    st = read_csv_rows(RESULTS / "stats.csv")

    # `training_budget_mode` is part of the key: the four published R6 calibration rows
    # and the four superseded patience-stopped ones share (dataset, regime, arm,
    # setting) and differ only in the budget mode. Without it each of those eight rows
    # listed both runs' per-fold MSE and attributed the other's value to itself.
    folds: dict[tuple, list[tuple[int, str]]] = {}
    for r in pf:
        key = (r["dataset"], r["regime"], r["arm"], r["setting"],
               r["training_budget_mode"])
        folds.setdefault(key, []).append((int(r["fold"]), r["mse"]))

    pooled: dict[tuple, dict] = {}
    for r in st:
        if r["analysis"] == "grouped_bootstrap" and not r["setting_b"]:
            pooled[(r["dataset"], r["regime"], r["setting_a"])] = r

    header = ("| dataset | regime | arm | setting | fold MSE mean \u00b1 SD | per-fold MSE "
              "| pooled MSE | BCa 95 % CI | n_units | CI (concordance) "
              "| const-predictor floor | noise floor | n_folds_flagged "
              "| quarantine_status / training_budget_mode / params_source |")
    sep = "|" + "---|" * 14

    rows, missing = [], []
    for r in mt:
        key = (r["dataset"], r["regime"], r["arm"], r["setting"],
               r["training_budget_mode"])
        fl = folds.get(key)
        if not fl:
            missing.append(key)
            per_fold_txt = "\u2014"
        else:
            per_fold_txt = ", ".join(num(m, 6) for _, m in sorted(fl))
        pr = pooled.get((r["dataset"], r["regime"], r["setting"]))
        if pr is not None:
            pooled_txt = num(pr["estimate"], 6)
            ci_txt = f"[{num(pr['ci_low'], 6)}, {num(pr['ci_high'], 6)}]"
            units_txt = pr["n_units"]
        else:
            pooled_txt = ci_txt = units_txt = "\u2014"
        nflag = r["n_folds_flagged"]
        if nflag not in ("", "0") and r["flagged_folds"]:
            nflag = f"{nflag} (folds {r['flagged_folds']})"
        status = " / ".join(x for x in (r["quarantine_status"],
                                        r["training_budget_mode"],
                                        r["params_source"]) if x)
        # A single-fold cell (the eight R6 calibration rows) has no fold-to-fold SD;
        # printing `mean +- -` would invite reading the dash as a zero spread.
        mean_sd = num(r["mse_mean"], 6)
        if r["mse_sd"]:
            mean_sd = f"{mean_sd} \u00b1 {num(r['mse_sd'], 6)}"
        rows.append(((r["dataset"], r["regime"], r["arm"], r["setting"]),
                     "| " + " | ".join([
                         r["dataset"], r["regime"], r["arm"] or "\u2014", r["setting"],
                         mean_sd,
                         per_fold_txt, pooled_txt, ci_txt, units_txt,
                         num(r["ci_mean"], 4),
                         num(r["const_floor_mse_mean"], 6),
                         num(r["noise_floor_mse_mean"], 6),
                         str(nflag), status]) + " |"))

    if missing:
        raise SystemExit(f"no per_fold.csv rows for {len(missing)} cells: {missing[:5]}")

    n_published = len(rows)
    n_pooled = sum(1 for r in mt
                   if (r["dataset"], r["regime"], r["setting"]) in pooled)
    n_a5 = sum(1 for k, _ in rows if k[1].startswith("a5-"))
    n_cal = sum(1 for k, _ in rows if k[1] == "published6")
    absent = absent_rows(mt, pf, pooled)
    rows += absent
    # `main_table.csv` is written in (dataset, regime, arm, setting) order, verified
    # here, so sorting puts each absent cell in its natural position instead of in an
    # appendix -- `C2_ligand_only` between `C1b_rf_ecfp_aac` and `C3_target_only`.
    published_keys = [k for k, _ in rows[:n_published]]
    if published_keys != sorted(published_keys):
        raise SystemExit("main_table.csv is not in (dataset, regime, arm, setting) "
                         "order, so sorting here would reorder the published rows")
    # Stable, so the two calibration rows that share a cell key -- published and
    # superseded differ only in training_budget_mode -- keep their file order.
    rows.sort(key=lambda kv: kv[0])

    note = (
        "**What this table holds, counted by `analysis/s11_supplement_tables.py` from "
        f"the files named above.** {n_published} published rows \u2014 every row of "
        f"`main_table.csv` \u2014 plus {len(absent)} majority-quarantined cells that "
        "`main_table.csv` has no row for, shown as `\u2014 (absent)` in their natural "
        "position so that the flag is kept rather than lost. Those "
        f"{len(absent)} publish no mean under G5 and are **not** counted among the "
        f"{n_published}, which is the same {n_published} the Methods states. The first "
        "three columns, `dataset`, `regime` and `arm`, are Table 1's section headings "
        "made explicit: Table 1 prints six per-cell blocks, and flattening them into "
        "one grid promotes those headings to columns. `pooled MSE`, `BCa 95 % CI` and "
        f"`n_units` are em-dashed in {n_published - n_pooled} of the {n_published} "
        f"published rows because the grouped bootstrap was run over the {n_pooled} "
        f"main-grid cells only: no such artefact exists on disk for the {n_a5} A5 rows "
        f"or the {n_cal} calibration rows, so those cells are empty for want of a "
        "measurement, not because a measured value is being withheld."
    )
    return {"header": header, "sep": sep, "rows": [ln for _, ln in rows],
            "n_rows": len(rows), "n_cols": n_cols(sep),
            "suffix": f"{NOTE_MARK} S1 -->\n" + wrap(note),
            "provenance": "results/main_table.csv + results/per_fold.csv + "
                          f"results/stats.csv + results/aggregate_integrity.json "
                          f"({n_published} published + {len(absent)} absent)"}


def absent_rows(mt: list[dict], pf: list[dict], pooled: dict) -> list[tuple]:
    """The majority-quarantined cells, which have no row in `main_table.csv`.

    `tables.md` Table 1 prints these as `\u2014 (absent)`, and the supplement's own
    conventions block promises that such a cell "keeps its flag" -- which a cell with
    no row keeps nothing of. Built from `aggregate_integrity.json`, where the flag
    census lives; the two floors are copied from a sibling row of the same
    (dataset, regime, arm) block, after checking every sibling agrees, so no mean is
    computed here and no quarantined mean is published.
    """
    ai = json.loads((RESULTS / "aggregate_integrity.json").read_text(encoding="utf-8"))
    have = {(r["dataset"], r["regime"], r["arm"], r["setting"]) for r in mt}
    flagged: dict[tuple, list[int]] = {}
    for r in pf:
        if (r.get("training_failure") or "").lower() == "true":
            k = (r["dataset"], r["regime"], r["arm"], r["setting"])
            flagged.setdefault(k, []).append(int(r["fold"]))

    out = []
    for c in ai["quarantined_cells"]:
        if c.get("quarantine_status") != "quarantined_majority":
            continue
        key = (c["dataset"], c["regime"], c["arm"] or "", c["setting"])
        if key in have:
            continue
        sibs = [r for r in mt if (r["dataset"], r["regime"], r["arm"]) == key[:3]]
        if not sibs:
            raise SystemExit(f"{key}: no sibling row to read the floors from")
        for fld in ("const_floor_mse_mean", "noise_floor_mse_mean"):
            if len({s[fld] for s in sibs}) != 1:
                raise SystemExit(f"{key}: siblings disagree on {fld}")
        const_f = num(sibs[0]["const_floor_mse_mean"], 6)
        noise_f = num(sibs[0]["noise_floor_mse_mean"], 6)
        pr = pooled.get((c["dataset"], c["regime"], c["setting"]))
        # n_units is a property of the evaluation set, not of the withheld mean, and
        # Table 1 prints it for these cells; the pooled MSE and its interval are NOT
        # printed, because publishing them would re-admit the mean G5 withholds.
        units_txt = pr["n_units"] if pr is not None else "\u2014"
        ff = ",".join(str(x) for x in sorted(flagged.get(key, [])))
        k, n = c["n_failed_folds"], c["n_folds_present"]
        ab = "\u2014 (absent)"
        bm = c.get("training_budget_mode") or "\u2014"
        status = (f"**QUARANTINED** quarantined_majority / {bm} \u2014 G5: {k}/{n} folds "
                  f"flagged `does_not_beat_constant_predictor_on_val` (folds {ff}) "
                  f"\u2014 a MAJORITY, no mean is published")
        out.append((key, "| " + " | ".join([
            c["dataset"], c["regime"], c["arm"] or "\u2014", c["setting"],
            ab, ab, ab, ab, units_txt, ab, const_f, noise_f,
            f"{k}/{n} (folds {ff})", status]) + " |"))
    return out


BUILDERS = {"S1": build_s1}


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def resolve_stubs(sup_text: str, src_sections: dict) -> list[dict]:
    """One record per stub: its id, declared dims, named source and emitted rows."""
    out = []
    for name, (a, b) in section_bounds(sup_text, SECTION_RE, ANY_H2_RE).items():
        body = sup_text[a:b]
        m = STUB_RE.search(body)
        if not m:
            continue
        dims = DIMS_RE.search(m.group(0))
        declared = (int(dims.group(1)), int(dims.group(2))) if dims else None
        srcm = SOURCE_RE.search(body)
        rec = {"id": name, "declared": declared,
               "source_id": srcm.group(1) if srcm else None,
               "stub_span": (a + m.start(), a + m.end()),
               "stub_text": m.group(0), "note": ""}
        if name in BUILDERS:
            built = BUILDERS[name]()
            rec.update(built)
            rec["provenance"] = built["provenance"]
        elif rec["source_id"] is None:
            rec["note"] = "stub names no results/tables.md object"
            rec["n_rows"] = rec["n_cols"] = None
        else:
            cands = src_sections.get(rec["source_id"])
            if not cands:
                rec["note"] = f"no Table {rec['source_id']} in results/tables.md"
                rec["n_rows"] = rec["n_cols"] = None
            else:
                # The section may hold several markdown tables (Table 2b holds four);
                # the grid is the largest of them.
                t = max(cands, key=lambda d: d["n_rows"])
                rec.update({k: t[k] for k in ("header", "sep", "rows",
                                              "n_rows", "n_cols")})
                rec["provenance"] = (f"results/tables.md Table {rec['source_id']}, "
                                     f"copied verbatim "
                                     f"({len(cands)} table(s) in that section)")
        out.append(rec)
    return out


def render(rec: dict) -> str:
    """The table, plus any generated note that belongs under it."""
    out = "\n".join([rec["header"], rec["sep"]] + rec["rows"])
    if rec.get("suffix"):
        out += "\n\n" + rec["suffix"]
    return out


def substitute(sup_text: str, recs: list[dict]) -> str:
    """Replace each stub's placeholder paragraph with its table, back to front."""
    for rec in sorted(recs, key=lambda r: r["stub_span"][0], reverse=True):
        if rec.get("rows") is None:
            continue
        a, b = rec["stub_span"]
        sup_text = sup_text[:a] + render(rec) + sup_text[b:]
    return sup_text


def resolve_written(sup_text: str, src_sections: dict, ids: list[str]) -> list[dict]:
    """Records for tables already written, so they can be re-emitted in place.

    Needed when the source changes under a table that is already in the document: the
    `|E(k)|` fix to `analysis/s6_outputs.py` changes Table 8's header, and S9 is a
    verbatim copy of it. Re-running the stub path cannot help -- the stub is gone --
    and re-copying by hand is the thing this script exists to avoid. Only the ids
    named on the command line are touched; the writer's own tables are never in that
    list unless somebody puts them there.
    """
    out = []
    for name, (a, b) in section_bounds(sup_text, SECTION_RE, ANY_H2_RE).items():
        if name not in ids:
            continue
        body = sup_text[a:b]
        ts = find_tables(body.splitlines())
        if not ts:
            raise SystemExit(f"{name}: no table to replace")
        t = max(ts, key=lambda d: d["n_rows"])
        srcm = SOURCE_RE.search(body)
        # Swallow a note this script generated last time, so re-emitting supersedes it
        # rather than leaving two copies under one table.
        end = t["char_end"]
        tail = body[end:]
        mk = tail.find(f"{NOTE_MARK} {name} -->")
        if mk != -1 and not tail[:mk].strip():
            par = tail.find("\n\n", mk)
            end += (par if par != -1 else len(tail))
        rec = {"id": name, "declared": (t["n_rows"], t["n_cols"]),
               "source_id": srcm.group(1) if srcm else None,
               "stub_span": (a + t["char_start"], a + end), "note": ""}
        if name in BUILDERS:
            rec.update(BUILDERS[name]())
        else:
            cands = src_sections.get(srcm.group(1)) if srcm else None
            if not cands:
                raise SystemExit(f"{name}: source not resolved")
            s = max(cands, key=lambda d: d["n_rows"])
            rec.update({k: s[k] for k in ("header", "sep", "rows",
                                          "n_rows", "n_cols")})
            rec["provenance"] = (f"results/tables.md Table {srcm.group(1)}, "
                                 "re-copied verbatim")
        out.append(rec)
    missing = [i for i in ids if i not in {r["id"] for r in out}]
    if missing:
        raise SystemExit(f"no such supplement section: {missing}")
    return out


def measure_written(sup_text: str) -> dict:
    """id -> the table actually present in each supplement section, as written."""
    out = {}
    for name, (a, b) in section_bounds(sup_text, SECTION_RE, ANY_H2_RE).items():
        ts = find_tables(sup_text[a:b].splitlines())
        out[name] = max(ts, key=lambda d: d["n_rows"]) if ts else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--supplement", type=Path, default=SUPPLEMENT)
    ap.add_argument("--tables", type=Path, default=TABLES_MD)
    ap.add_argument("--check", action="store_true", help="measure, write nothing")
    ap.add_argument("--verify-only", action="store_true",
                    help="re-measure and re-compare what is already written")
    ap.add_argument("--replace", default="",
                    help="comma-separated supplement ids (e.g. S1,S9) whose table is "
                         "already written and is to be re-emitted from source")
    args = ap.parse_args()

    sup_text = args.supplement.read_text(encoding="utf-8")
    src_sections = tables_md_sections(args.tables.read_text(encoding="utf-8"))

    if args.verify_only:
        return verify_only(sup_text, src_sections)

    if args.replace:
        ids = [x.strip() for x in args.replace.split(",") if x.strip()]
        recs = resolve_written(sup_text, src_sections, ids)
        print("re-emitting in place; 'declared' below is what the file held before")
    else:
        recs = resolve_stubs(sup_text, src_sections)
        n_marks = sup_text.count("TO BE EXPORTED")
        print(f"'TO BE EXPORTED' occurrences in the supplement: {n_marks}; "
              f"stubs resolved: {len(recs)}")
        if n_marks != len(recs):
            print("  WARNING: a stub was not matched by STUB_RE and is left alone")
    if not recs:
        print("no TO BE EXPORTED stub left in", args.supplement)
        return 0

    print(f"{'stub':5} {'source':8} {'declared':>10} {'emitted':>10}  provenance")
    ok = True
    for rec in recs:
        dec = ("%d x %d" % rec["declared"]) if rec["declared"] else "?"
        got = ("%d x %d" % (rec["n_rows"], rec["n_cols"])
               if rec.get("n_rows") else "NOT RESOLVED")
        flag = "" if dec == got else "   <-- MISMATCH"
        ok &= (dec == got)
        print(f"{rec['id']:5} {str(rec['source_id']):8} {dec:>10} {got:>10}  "
              f"{rec.get('provenance', rec['note'])}{flag}")

    if args.check:
        print("\n--check: nothing written")
        return 0 if ok else 2

    new_text = substitute(sup_text, recs)
    # newline="\n" explicitly: `write_text` translates to os.linesep, which on Windows
    # rewrote all 689 lines of the supplement as CRLF while every other chapter in
    # `chapters/` is LF -- a whole-file diff for a seven-paragraph change.
    with args.supplement.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(new_text)
    print("\nwrote", args.supplement)

    # Re-read from disk and measure what is actually there now.
    print("\nre-read and measured in the written file:")
    written = measure_written(args.supplement.read_text(encoding="utf-8"))
    for rec in recs:
        t = written.get(rec["id"])
        got = f"{t['n_rows']} x {t['n_cols']}" if t else "NO TABLE"
        dec = ("%d x %d" % rec["declared"]) if rec["declared"] else "?"
        print(f"  {rec['id']:5} declared {dec:>10}   measured {got:>10}"
              f"{'' if dec == got else '   <-- MISMATCH'}")
    return 0 if ok else 2


# U+2212 MINUS SIGN as well as ASCII hyphen: the supplement typesets negatives with the
# former and `results/tables.md` with the latter, and reading only one of them reported
# every negative cell of S7 and S15 as a mismatch when only the glyph differs.
NUM_RE = re.compile(r"[-\u2212]?\d+(?:\.\d+)?")


def numeric_tokens(lines: list[str]) -> list[str]:
    """Every numeric token of a table's data rows, normalised, as a sorted multiset.

    Used to check the writer's hand-transcribed tables: those legitimately differ from
    `results/tables.md` in wording, column count and column order, so a line-by-line
    comparison says nothing, but a digit that changed in transcription shows up here.
    """
    toks = []
    for ln in lines:
        for m in NUM_RE.finditer(ln):
            t = m.group(0).replace("\u2212", "-")
            toks.append(t.rstrip("0").rstrip(".") if "." in t else t)
    return sorted(toks)


def verify_only(sup_text: str, src_sections: dict) -> int:
    """Re-compare every table in the supplement against the object its stub names.

    Verbatim-emitted tables must be line-identical. Hand-transcribed ones cannot be,
    so they are checked on their numeric tokens instead and reported separately.
    """
    rc = 0
    for name, (a, b) in section_bounds(sup_text, SECTION_RE, ANY_H2_RE).items():
        body = sup_text[a:b]
        srcm = SOURCE_RE.search(body)
        ts = find_tables(body.splitlines())
        if not ts or not srcm:
            continue
        t = max(ts, key=lambda d: d["n_rows"])
        tag = f"  {name:5} vs tables.md Table {srcm.group(1):3} {t['n_rows']:3} x " \
              f"{t['n_cols']:2}"
        # Before the source lookup: `tables.md` Table 1 is split into six
        # `### dataset / regime` sub-sections and so holds no table of its own.
        if name in BUILDERS:
            # Built from the CSVs, not copied: `tables.md` Table 1 holds 54 of its 82
            # rows, so neither a line nor a token comparison against it is meaningful.
            built = BUILDERS[name]()
            same = ([built["header"], built["sep"]] + built["rows"]
                    == [t["header"], t["sep"]] + t["rows"])
            print(f"{tag}  built from {built['provenance']}; "
                  f"reproduces what is written: {same}")
            rc |= 0 if same else 4
            continue
        cands = src_sections.get(srcm.group(1)) or []
        if not cands:
            print(f"{tag}  no table in the named source section")
            continue
        s = max(cands, key=lambda d: d["n_rows"])
        if ([s["header"], s["sep"]] + s["rows"]
                == [t["header"], t["sep"]] + t["rows"]):
            print(f"{tag}  verbatim: line-identical to source")
            continue
        # Not emitted by this script: a hand-transcribed table. Compare the digits.
        got, want = numeric_tokens(t["rows"]), numeric_tokens(s["rows"])
        if got == want:
            print(f"{tag}  hand-written: layout differs, all {len(got)} numeric "
                  "tokens agree with source")
            continue
        extra = [x for x in got if got.count(x) > want.count(x)]
        absent = [x for x in want if want.count(x) > got.count(x)]
        if not extra:
            # The supplement prints a column subset (S10 and S13 drop the run-id and
            # reason columns). Every number it does print occurs in the source, which
            # is the property that matters: nothing was introduced.
            print(f"{tag}  hand-written: a strict subset, {len(got)} of {len(want)} "
                  "source tokens, none introduced")
            continue
        print(f"{tag}  hand-written: {len(got)} tokens vs {len(want)} in source; "
              f"only-in-supplement {sorted(set(extra))[:8]}; "
              f"only-in-source {sorted(set(absent))[:8]}")
        rc |= 4
    return rc


if __name__ == "__main__":
    sys.exit(main())
