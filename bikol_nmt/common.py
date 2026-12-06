"""Shared language config and data helpers (no heavy ML imports here)."""
import csv
import json
import re
from pathlib import Path
from functools import lru_cache

DEFAULT_BASE_MODEL = "facebook/nllb-200-distilled-600M"
CONFIG_NAME = "bikol_nmt_config.json"

# NLLB has no Catanduanes Bikol token; the shared Tagalog token is paired with
# separate control tags so the two local dialects remain distinguishable.
LANGS = {
    "eng_Latn": {"name": "English", "nllb": "eng_Latn", "column": "english",
                 "source_tag": None, "tag": None},
    "bcl_North": {"name": "Northern Bikol (Viga)", "nllb": "tgl_Latn", "column": "viga",
                  "source_tag": "<from_viga>", "tag": "<2viga>"},
    "bcl_South": {"name": "Southern Bikol (Baras)", "nllb": "tgl_Latn", "column": "southern",
                  "source_tag": "<from_south>", "tag": "<2south>"},
}
ALL_DIRECTIONS = [(s, t) for s in LANGS for t in LANGS if s != t]


def is_dialect_pair(src, tgt):
    return src != "eng_Latn" and tgt != "eng_Latn"


def direction_name(src, tgt):
    return f"{src}->{tgt}"


def parse_directions(spec):
    """'all' or 'bcl_North:eng_Latn,eng_Latn:bcl_North' -> list of (src, tgt)."""
    if not spec or spec == "all":
        return list(ALL_DIRECTIONS)
    out = []
    for part in spec.split(","):
        src, tgt = part.strip().split(":")
        if src not in LANGS or tgt not in LANGS or src == tgt:
            raise ValueError(f"Bad direction '{part}'. Valid codes: {list(LANGS)}")
        out.append((src, tgt))
    return out


def make_source(text, src, tgt, use_tag=True):
    if not use_tag:
        return text
    tags = [LANGS[src]["source_tag"], LANGS[tgt]["tag"]]
    return " ".join([tag for tag in tags if tag] + [text])


def norm_key(text):
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


TOKEN_RE = re.compile(r"\w+(?:['\-]\w+)*", re.UNICODE)


@lru_cache(maxsize=None)
def known_source_tokens(src):
    """Return vocabulary learned from the parallel corpus and lexicon for a source language."""
    if src not in LANGS:
        return frozenset()
    project_dir = Path(__file__).resolve().parent.parent
    source_col = LANGS[src]["column"]
    tokens = set()

    lexicon_path = project_dir / "data" / "processed" / "lexicon_clean.csv"
    if lexicon_path.exists():
        with open(lexicon_path, newline="", encoding="utf-8") as f:
            lexicon_col = "english" if src == "eng_Latn" else source_col
            for row in csv.DictReader(f):
                tokens.update(t.lower() for t in TOKEN_RE.findall(row.get(lexicon_col, "")))

    corpus_path = project_dir / "data" / "processed" / "parallel_corpus_clean.csv"
    if corpus_path.exists():
        with open(corpus_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tokens.update(t.lower() for t in TOKEN_RE.findall(row.get(source_col, "")))

    return frozenset(tokens)


def is_supported_source(text, src):
    """Return True only for an available single word or exact corpus phrase."""
    words = [t.lower() for t in TOKEN_RE.findall(text)]
    if not words:
        return False
    if len(words) == 1:
        return words[0] in known_source_tokens(src)

    # Multiword inputs are accepted only when they match a corpus phrase exactly.
    if src not in LANGS:
        return False
    source_col = LANGS[src]["column"]
    key = norm_key(text)
    corpus_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "parallel_corpus_clean.csv"
    if not corpus_path.exists():
        return False
    with open(corpus_path, newline="", encoding="utf-8") as f:
        return any(norm_key(row.get(source_col, "")) == key for row in csv.DictReader(f))


def find_verified_translation(text, src, tgt, csv_path=None):
    """Return the exact parallel-corpus translation for a normalized source phrase."""
    if src not in LANGS or tgt not in LANGS or src == tgt:
        return None
    source_col = LANGS[src]["column"]
    target_col = LANGS[tgt]["column"]
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "parallel_corpus_clean.csv"
    key = norm_key(text)
    if not key:
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = row.get(source_col, "")
            if norm_key(source) == key:
                return row.get(target_col, "").strip() or None
    return None


def load_pairs(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_examples(rows, directions, use_tag=True):
    """Expand parallel rows into per-direction examples.

    For dialect-to-dialect directions, rows whose Viga and Southern text are identical are skipped
    (they only teach copying and would inflate scores).
    """
    examples = []
    for src, tgt in directions:
        for r in rows:
            s, t = r[LANGS[src]["column"]], r[LANGS[tgt]["column"]]
            if not s or not t:
                continue
            if is_dialect_pair(src, tgt) and norm_key(s) == norm_key(t):
                continue
            examples.append({
                "id": r["id"], "src_lang": src, "tgt_lang": tgt,
                "direction": direction_name(src, tgt),
                "source_raw": s, "source": make_source(s, src, tgt, use_tag), "target": t,
            })
    return examples


def read_adapter_config(adapter_dir):
    p = Path(adapter_dir) / CONFIG_NAME
    return json.loads(p.read_text()) if p.exists() else {}
