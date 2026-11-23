"""Build the plausibility review pack (design note Section 9; protocol Section 3.3).

    python scripts/make_review_pack.py --db data/synthetic/synthetic.db \
        --out docs/evidence/review_pack_v1.xlsx

Draws 30 profiles stratified by entity and profile type and 10 briefs stratified
by opportunity type, with a fixed seed so every rater receives the same set.
Raters see only the text and a few labels; nothing about generation.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

N_PROFILES, N_BRIEFS, SEED = 30, 10, 2026
HEAD = PatternFill("solid", fgColor="1F3A34")
INPUT = PatternFill("solid", fgColor="FFF2CC")
WRAP = Alignment(wrap_text=True, vertical="top")

INSTRUCTIONS = [
    ("Plausibility review", True),
    ("Thank you for taking ten minutes on this. You are looking at invented profiles and briefs "
     "for a matching tool. None of them describe real people, properties or clients.", False),
    ("", False),
    ("What to do", True),
    ("For each row, read the text and give a plausibility rating from 1 to 5 in the yellow "
     "column:", False),
    ("5 = could be a real entry in a roster or brief as written", False),
    ("4 = plausible with minor oddities", False),
    ("3 = recognisable but clearly artificial in places", False),
    ("2 = several details do not make sense together", False),
    ("1 = would never appear in practice", False),
    ("The comment column is optional but the most useful thing you can give us: anything that "
     "jars, is missing, or would be described differently by someone who does this for a "
     "living.", False),
    ("", False),
    ("Please rate on your own, without comparing notes with other reviewers, and do not look "
     "anything up. First impressions are what we want.", False),
    ("Return the file by email when done. Kean Manuel, EMEA Tech & AI.", False),
]


def _sheet(wb, name, headers, widths):
    ws = wb.create_sheet(name)
    for i, (h, w) in enumerate(zip(headers, widths, strict=True), 1):
        c = ws.cell(row=1, column=i, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = WRAP
        ws.column_dimensions[c.column_letter].width = w
    ws.freeze_panes = "A2"
    return ws


def _fill(ws, frame, rating_col, comment_col):
    for r, row in enumerate(frame.itertuples(index=False), 2):
        for c, v in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=v)
            cell.alignment = WRAP
        ws.cell(row=r, column=rating_col).fill = INPUT
        ws.cell(row=r, column=comment_col).fill = INPUT
        ws.row_dimensions[r].height = 120
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5")
    ws.add_data_validation(dv)
    col = ws.cell(row=1, column=rating_col).column_letter
    dv.add(f"{col}2:{col}{len(frame) + 1}")


def stratified(frame: pd.DataFrame, by: list[str], n: int, rng: np.random.Generator):
    groups = frame.groupby(by, sort=True)
    per = max(1, n // groups.ngroups)
    picked = pd.concat(
        [g.sample(min(per, len(g)), random_state=int(rng.integers(0, 1 << 31))) for _, g in groups]
    )
    if len(picked) < n:
        rest = frame.drop(picked.index)
        extra = rest.sample(n - len(picked), random_state=int(rng.integers(0, 1 << 31)))
        picked = pd.concat([picked, extra])
    return picked.sample(frac=1, random_state=int(rng.integers(0, 1 << 31))).head(n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("data/synthetic/synthetic.db"))
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/review_pack_v1.xlsx"))
    ap.add_argument("--key", type=Path, default=Path("data/synthetic/review_pack_v1_key.csv"))
    args = ap.parse_args(argv)
    rng = np.random.default_rng(SEED)
    con = sqlite3.connect(args.db)
    prof = pd.read_sql(
        "SELECT profile_id, owning_entity_id, profile_type, display_name, bio_text FROM profile",
        con,
    )
    opp = pd.read_sql(
        "SELECT opportunity_id, owning_entity_id, opportunity_type, title, brief_text "
        "FROM opportunity",
        con,
    )
    con.close()

    p = stratified(prof, ["owning_entity_id", "profile_type"], N_PROFILES, rng)
    o = stratified(opp, ["opportunity_type"], N_BRIEFS, rng)

    p_view = pd.DataFrame(
        {
            "Ref": [f"P{i:02d}" for i in range(1, len(p) + 1)],
            "Type": p.profile_type.str.replace("_", " ").to_numpy(),
            "Profile text": p.bio_text.to_numpy(),
            "Plausibility (1-5)": None,
            "Comment": None,
        }
    )
    o_view = pd.DataFrame(
        {
            "Ref": [f"B{i:02d}" for i in range(1, len(o) + 1)],
            "Type": o.opportunity_type.str.replace("_", " ").to_numpy(),
            "Brief text": o.brief_text.to_numpy(),
            "Plausibility (1-5)": None,
            "Comment": None,
        }
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 100
    for i, (t, bold) in enumerate(INSTRUCTIONS, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(bold=bold, size=13 if i == 1 else 11)
        c.alignment = WRAP
    _fill(_sheet(wb, "Profiles", list(p_view.columns), [7, 14, 90, 14, 45]), p_view, 4, 5)
    _fill(_sheet(wb, "Briefs", list(o_view.columns), [7, 18, 90, 14, 45]), o_view, 4, 5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)

    # Key: which synthetic record each Ref refers to (kept out of the pack, in data/, git-ignored)
    key = pd.concat(
        [
            pd.DataFrame({"ref": p_view.Ref, "record_id": p.profile_id.to_numpy(),
                          "entity": p.owning_entity_id.to_numpy()}),
            pd.DataFrame({"ref": o_view.Ref, "record_id": o.opportunity_id.to_numpy(),
                          "entity": o.owning_entity_id.to_numpy()}),
        ]
    )
    args.key.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(args.key, index=False)
    print(f"pack: {args.out}  ({len(p)} profiles, {len(o)} briefs)\nkey:  {args.key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
