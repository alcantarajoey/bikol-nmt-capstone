"""Task 4.3: pick the 30-50 worst translations and categorise them.

    python error_analysis.py --predictions results/predictions_lora.csv --n 40

Categories (from the project brief):
  1. Untranslated Tokens (OOV)
  2. Morphological / Prefix Errors
  3. Word Order / Syntactic Discrepancies
  (+ "Other / lexical choice" for anything the heuristics cannot place)

The category is a heuristic SUGGESTION. The output CSV has an empty `manual_category` column:
review every row, correct the label, and report the manual counts in your write-up.
"""
import argparse
import csv
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from bikol_nmt.common import LANGS, load_pairs

TOKEN_RE = re.compile(r"\w+(?:['\-]\w+)*", re.UNICODE)
OOV, MORPH, ORDER, OTHER = ("Untranslated Tokens (OOV)", "Morphological / Prefix Error",
                            "Word Order / Syntactic", "Other / lexical choice")


def toks(s):
    return [t.lower() for t in TOKEN_RE.findall(s)]


def categorize(source, ref, hyp, src_vocab):
    s, r, h = toks(source), toks(ref), toks(hyp)
    unseen = [t for t in s if t not in src_vocab]
    copied = [t for t in unseen if t in h and t not in r]
    if copied or not h:
        return OOV, f"copied unseen source tokens: {', '.join(copied) or '(empty output)'}"
    rc, hc = Counter(r), Counter(h)
    overlap = sum((rc & hc).values()) / max(len(r), len(h), 1)
    if overlap >= 0.8 and r != h:
        return ORDER, f"token overlap {overlap:.2f} but different order"
    miss_h = [t for t in h if t not in rc]
    miss_r = [t for t in r if t not in hc]
    pairs = []
    for a in miss_h:
        best = max(miss_r, key=lambda b: SequenceMatcher(None, a, b).ratio(), default=None)
        if best and SequenceMatcher(None, a, best).ratio() >= 0.6:
            pairs.append(f"{a} ≠ {best}")
    if pairs:
        return MORPH, "; ".join(pairs[:4])
    return OTHER, ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", default="results/predictions_lora.csv")
    p.add_argument("--train_csv", default="data/processed/train.csv")
    p.add_argument("--n", type=int, default=40, help="brief asks for 30-50")
    p.add_argument("--directions", default="eng_Latn->bcl_North,eng_Latn->bcl_South",
                   help="comma-separated direction names to analyse")
    p.add_argument("--out_dir", default="results")
    a = p.parse_args()

    with open(a.predictions, newline="", encoding="utf-8") as f:
        preds = [r for r in csv.DictReader(f) if r["direction"] in a.directions.split(",")]
    train = load_pairs(a.train_csv)
    vocab = {k: {t for r in train for t in toks(r[LANGS[k]["column"]])} for k in LANGS}

    bad = [r for r in preds if toks(r["hypothesis"]) != toks(r["reference"])]
    for r in bad:
        r["sim"] = SequenceMatcher(None, r["hypothesis"].lower(), r["reference"].lower()).ratio()
    bad.sort(key=lambda r: r["sim"])
    chosen = bad[:a.n]
    for r in chosen:
        src_code = r["direction"].split("->")[0]
        r["auto_category"], r["evidence"] = categorize(r["source"], r["reference"], r["hypothesis"], vocab[src_code])
        r["manual_category"] = ""

    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)
    fields = ["direction", "id", "source", "reference", "hypothesis", "sim", "auto_category", "evidence", "manual_category"]
    with open(out_dir / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)

    counts = Counter(r["auto_category"] for r in chosen)
    md = [f"# Linguistic error analysis ({len(chosen)} worst translations of {len(bad)} imperfect, "
          f"{len(preds)} total)\n", "Auto-labelled by heuristics; verify via the `manual_category` column.\n",
          "| Category | Count | Share |", "|---|---|---|"]
    md += [f"| {c} | {n} | {100 * n / len(chosen):.0f}% |" for c, n in counts.most_common()]
    for cat in counts:
        md += ["", f"### {cat}"]
        for r in [x for x in chosen if x["auto_category"] == cat][:3]:
            md += [f"- **src:** {r['source']}  \n  **ref:** {r['reference']}  \n  **hyp:** {r['hypothesis']}  \n  _{r['evidence']}_"]
    (out_dir / "error_analysis_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
