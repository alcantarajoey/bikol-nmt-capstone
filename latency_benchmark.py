"""Deliverable: latency analysis table (inference time per token length). Target: < 300 ms.

    python latency_benchmark.py --adapter_dir outputs/run1/adapter [--quantize]
Measures single-request (batch size 1) latency after warm-up, bucketed by source token length.
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

from bikol_nmt.common import DEFAULT_BASE_MODEL, LANGS, load_pairs

BUCKETS = [(1, 8), (9, 12), (13, 16), (17, 24), (25, 999)]


def pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--adapter_dir", default="outputs/run1/adapter")
    p.add_argument("--test_csv", default="data/processed/test.csv")
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--per_bucket", type=int, default=20)
    p.add_argument("--quantize", action="store_true", help="int8 dynamic quantization (CPU)")
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()

    from bikol_nmt.translator import Translator
    tr = Translator(args.base_model, adapter_dir=args.adapter_dir, quantize=args.quantize)
    rows = load_pairs(args.test_csv)
    src, tgt = "eng_Latn", "bcl_North"
    tr.translate(["warm up sentence"], src, tgt, num_beams=args.num_beams)

    samples = {b: [] for b in BUCKETS}
    for r in rows:
        text = r[LANGS[src]["column"]]
        n_tok = tr.count_tokens(text, src, tgt)
        for lo, hi in BUCKETS:
            if lo <= n_tok <= hi and len(samples[(lo, hi)]) < args.per_bucket:
                samples[(lo, hi)].append((text, n_tok))
    table = []
    for (lo, hi), items in samples.items():
        if not items:
            continue
        lat, out_tok = [], []
        for text, _ in items:
            t0 = time.perf_counter()
            res = tr.translate([text], src, tgt, num_beams=args.num_beams, batch_size=1)
            lat.append((time.perf_counter() - t0) * 1000)
            out_tok.append(len(tr.tokenizer(res[0]["text"]).input_ids))
        label = f"{lo}-{hi}" if hi < 999 else f"{lo}+"
        table.append({"input_tokens": label, "n": len(items), "mean_ms": round(statistics.mean(lat), 1),
                      "p50_ms": round(pct(lat, 0.5), 1), "p95_ms": round(pct(lat, 0.95), 1),
                      "ms_per_output_token": round(sum(lat) / sum(out_tok), 1),
                      "under_300ms": statistics.mean(lat) < 300})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "latency_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    cfg = f"device={tr.device}, beams={args.num_beams}, quantized={args.quantize}, direction={src}->{tgt}"
    md = [f"# Latency analysis ({cfg})\n", "| Input tokens | N | Mean ms | P50 ms | P95 ms | ms / output token | Mean < 300 ms |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {r['input_tokens']} | {r['n']} | {r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | "
           f"{r['ms_per_output_token']} | {'yes' if r['under_300ms'] else 'no'} |" for r in table]
    (out_dir / "latency_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
