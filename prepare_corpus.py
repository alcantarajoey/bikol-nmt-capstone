"""Phase 1 (Tasks 1.2-1.4): clean, split and analyse the Viga / Southern Bikol / English weather corpus.

Usage: python prepare_corpus.py <Weather_1.xlsx> <out_dir>
"""
import json
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import openpyxl

SEED = 42
COLS = {"en": "English", "bcl_north": "Viga", "bcl_south": "Southern Bicol (Baras)"}
TOKEN_RE = re.compile(r"\w+(?:['\-]\w+)*", re.UNICODE)


def normalize(text):
    """Task 1.2: unicode NFC, strip HTML/control chars, unify quotes, collapse spaces."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[\u0000-\u001f\u007f​﻿]", " ", t)
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = t.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.?!;])", r"\1", t)
    return t


def key(text):
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def tokens(text):
    return [w.lower() for w in TOKEN_RE.findall(text)]


def main(xlsx, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ws = openpyxl.load_workbook(xlsx).active
    header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    header_indexes = {
        str(value).strip().casefold(): index
        for index, value in enumerate(header)
        if value is not None
    }
    try:
        columns = {key: header_indexes[label.casefold()] for key, label in COLS.items()}
    except KeyError as exc:
        expected = ", ".join(COLS.values())
        raise ValueError(f"Excel workbook must contain the dialect columns: {expected}") from exc
    raw = list(ws.iter_rows(min_row=2, values_only=True))
    log = Counter()

    sentences, lexicon = [], []
    for r in raw:
        en, n, s = (normalize(r[columns[key]]) for key in ("en", "bcl_north", "bcl_south"))
        alt_n, alt_s = normalize(r[3]), normalize(r[4])
        if len(en.split()) >= 3 or re.search(r"[.?!]$", en):
            sentences.append((en, n, s))
        else:
            lexicon.append((en, n, s, alt_n, alt_s))
    log["raw_rows"] = len(raw)
    log["sentence_rows"] = len(sentences)
    log["lexicon_rows"] = len(lexicon)

    clean, seen = [], set()
    for en, n, s in sentences:
        if not (en and n and s):
            log["dropped_incomplete_sentence"] += 1
            continue
        k = (key(en), key(n), key(s))
        if k in seen:
            log["dropped_duplicate_sentence"] += 1
            continue
        seen.add(k)
        clean.append({"english": en, "viga": n, "southern": s})
    for i, row in enumerate(clean):
        row["id"] = f"s{i + 1:04d}"
    log["clean_sentences"] = len(clean)
    log["sentences_missing_final_punct"] = sum(
        1 for r in clean for c in ("english", "viga", "southern") if r[c][-1] not in ".?!")
    log["identical_viga_southern"] = sum(1 for r in clean if key(r["viga"]) == key(r["southern"]))

    lex, lseen = [], set()
    for en, n, s, an, as_ in lexicon:
        if not en or not (n or s):
            log["dropped_incomplete_lexicon"] += 1
            continue
        k = (key(en), key(n), key(s))
        if k in lseen:
            log["dropped_duplicate_lexicon"] += 1
            continue
        lseen.add(k)
        lex.append({"english": en, "viga": n, "southern": s, "viga_alt": an, "southern_alt": as_})
    log["clean_lexicon"] = len(lex)

    parent = list(range(len(clean)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for col in ("english", "viga", "southern"):
        first = {}
        for i, r in enumerate(clean):
            k = key(r[col])
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    groups = defaultdict(list)
    for i in range(len(clean)):
        groups[find(i)].append(i)
    glist = list(groups.values())
    random.Random(SEED).shuffle(glist)
    n_total = len(clean)
    targets = {"train": round(n_total * 0.70), "validation": round(n_total * 0.15)}
    split_of, counts = {}, Counter()
    for g in glist:
        if counts["train"] < targets["train"]:
            name = "train"
        elif counts["validation"] < targets["validation"]:
            name = "validation"
        else:
            name = "test"
        for i in g:
            split_of[i] = name
        counts[name] += len(g)
    splits = defaultdict(list)
    for i, r in enumerate(clean):
        r["split"] = split_of[i]
        splits[split_of[i]].append(r)

    audit = {}
    train_keys = {c: {key(r[c]) for r in splits["train"]} for c in ("english", "viga", "southern")}
    for sp in ("validation", "test"):
        exact = sum(1 for r in splits[sp] for c in train_keys if key(r[c]) in train_keys[c])
        audit[f"{sp}_exact_overlap_with_train"] = exact
        sims = []
        tr_en = [key(r["english"]) for r in splits["train"]]
        for r in splits[sp]:
            q = key(r["english"])
            sims.append(max(SequenceMatcher(None, q, t).ratio() for t in tr_en))
        audit[f"{sp}_max_english_similarity_to_train"] = round(max(sims), 3)
        audit[f"{sp}_pct_english_similarity_ge_0.9"] = round(100 * sum(s >= 0.9 for s in sims) / len(sims), 2)

    import csv
    fields = ["id", "english", "viga", "southern"]
    for sp, rows in splits.items():
        with open(out / f"{sp}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with open(out / "parallel_corpus_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["split"], extrasaction="ignore")
        w.writeheader()
        w.writerows(clean)
    with open(out / "lexicon_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["english", "viga", "southern", "viga_alt", "southern_alt"])
        w.writeheader()
        w.writerows(lex)

    langs = {"english": "English", "viga": "Viga (N. Bikol)", "southern": "Southern Bikol"}
    stats = {}
    for c, name in langs.items():
        toks_by_row = [tokens(r[c]) for r in clean]
        flat = [t for ts in toks_by_row for t in ts]
        lens = [len(ts) for ts in toks_by_row]
        cnt = Counter(flat)
        tr = Counter(t for r in splits["train"] for t in tokens(r[c]))
        oov = {}
        for sp in ("validation", "test"):
            sp_toks = [t for r in splits[sp] for t in tokens(r[c])]
            oov[sp] = round(100 * sum(t not in tr for t in sp_toks) / len(sp_toks), 2)
        stats[c] = {
            "language": name,
            "tokens": len(flat), "types": len(cnt),
            "type_token_ratio": round(len(cnt) / len(flat), 4),
            "hapax_pct_of_types": round(100 * sum(v == 1 for v in cnt.values()) / len(cnt), 1),
            "len_mean": round(statistics.mean(lens), 2), "len_median": statistics.median(lens),
            "len_sd": round(statistics.pstdev(lens), 2), "len_min": min(lens), "len_max": max(lens),
            "oov_rate_vs_train_pct": oov,
            "lengths": lens, "vocab": cnt,
        }
    v, s = stats["viga"]["vocab"], stats["southern"]["vocab"]
    en = stats["english"]["vocab"]
    inter = set(v) & set(s)
    overlap = {
        "viga_vs_southern_type_jaccard": round(len(inter) / len(set(v) | set(s)), 4),
        "pct_viga_types_in_southern": round(100 * len(inter) / len(v), 1),
        "pct_southern_types_in_viga": round(100 * len(inter) / len(s), 1),
        "pct_viga_tokens_in_southern_vocab": round(100 * sum(c for t, c in v.items() if t in s) / sum(v.values()), 1),
        "pct_viga_types_shared_with_english": round(100 * len(set(v) & set(en)) / len(v), 1),
        "pct_southern_types_shared_with_english": round(100 * len(set(s) & set(en)) / len(s), 1),
        "sentence_pairs_identical_viga_southern_pct": round(100 * log["identical_viga_southern"] / len(clean), 1),
    }
    only_v = [t for t, c in v.most_common() if t not in s][:25]
    only_s = [t for t, c in s.most_common() if t not in v][:25]

    summary = {
        "log": dict(log), "split_sizes": dict(counts),
        "leakage_audit": audit, "overlap": overlap,
        "top_viga_only": only_v, "top_southern_only": only_s,
        "stats": {c: {k: x for k, x in d.items() if k not in ("lengths", "vocab")} for c, d in stats.items()},
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    colors = {"english": "#4C78A8", "viga": "#E45756", "southern": "#54A24B"}
    maxlen = max(max(d["lengths"]) for d in stats.values())
    bins = range(1, maxlen + 2)
    for c, d in stats.items():
        ax.hist(d["lengths"], bins=bins, histtype="step", linewidth=2, color=colors[c],
                label=f"{d['language']} (mean {d['len_mean']})")
    ax.set_xlabel("Sentence length (tokens)")
    ax.set_ylabel("Number of sentences")
    ax.set_title("Sentence length distribution (n=%d pairs)" % len(clean))
    ax.legend(frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "sentence_length_distribution.png")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
