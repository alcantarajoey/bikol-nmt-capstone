"""Task 4.1 / 4.2: BLEU, chrF++ and TER on the held-out test set; zero-shot baseline vs LoRA model.

    python evaluate.py --adapter_dir outputs/run1/adapter
Writes results/benchmark_table.{md,csv} and results/predictions_<system>.csv
"""
import argparse
import csv
import gc
import random
from pathlib import Path

from bikol_nmt.common import (DEFAULT_BASE_MODEL, build_examples, direction_name, load_pairs,
                              parse_directions)

METRICS = ["BLEU", "chrF++", "TER"]


def compute_metrics(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF, TER
    return {"BLEU": BLEU().corpus_score(hyps, [refs]).score,
            "chrF++": CHRF(word_order=2).corpus_score(hyps, [refs]).score,
            "TER": TER().corpus_score(hyps, [refs]).score}


def bootstrap_ci(hyps, refs, n, seed=0):
    rng = random.Random(seed)
    draws = {m: [] for m in METRICS}
    for _ in range(n):
        idx = [rng.randrange(len(hyps)) for _ in hyps]
        sc = compute_metrics([hyps[i] for i in idx], [refs[i] for i in idx])
        for m in METRICS:
            draws[m].append(sc[m])
    lo, hi = int(0.025 * n), int(0.975 * n) - 1
    return {m: (sorted(v)[lo], sorted(v)[hi]) for m, v in draws.items()}


def run_system(name, translator, test_rows, directions, args, out_dir):
    results, preds = {}, []
    for src, tgt in directions:
        ex = build_examples(test_rows, [(src, tgt)], use_tag=False)
        hyps = [r["text"] for r in translator.translate(
            [e["source_raw"] for e in ex], src, tgt, num_beams=args.num_beams, batch_size=args.batch_size)]
        refs = [e["target"] for e in ex]
        d = direction_name(src, tgt)
        results[d] = {"n": len(ex), **compute_metrics(hyps, refs)}
        if args.bootstrap:
            results[d]["ci"] = bootstrap_ci(hyps, refs, args.bootstrap)
        preds += [{"system": name, "direction": d, "id": e["id"], "source": e["source_raw"],
                   "reference": e["target"], "hypothesis": h} for e, h in zip(ex, hyps)]
        print(f"[{name}] {d}: " + "  ".join(f"{m}={results[d][m]:.2f}" for m in METRICS))
    with open(out_dir / f"predictions_{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    return results


def write_tables(all_res, directions, out_dir, bootstrap):
    systems = list(all_res)
    dirs = [direction_name(s, t) for s, t in directions]
    rows = []
    for d in dirs:
        for sysname in systems:
            r = all_res[sysname][d]
            row = {"direction": d, "system": sysname, "n": r["n"], **{m: round(r[m], 2) for m in METRICS}}
            if "ci" in r:
                for m in METRICS:
                    row[f"{m}_ci95"] = f"{r['ci'][m][0]:.2f}-{r['ci'][m][1]:.2f}"
            rows.append(row)
    with open(out_dir / "benchmark_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Empirical Evaluation Matrix (held-out test set)\n",
             "BLEU and chrF++ higher is better; TER lower is better.\n",
             "| Direction | N | Metric | Zero-shot | LoRA | Δ (LoRA − zero-shot) |", "|---|---|---|---|---|---|"]
    if len(systems) == 2:
        zs, lo = systems
        for d in dirs:
            for m in METRICS:
                a, b = all_res[zs][d][m], all_res[lo][d][m]
                lines.append(f"| {d} | {all_res[zs][d]['n']} | {m} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
        lines += ["", "**Macro-average over directions**", "", "| Metric | Zero-shot | LoRA | Δ |", "|---|---|---|---|"]
        for m in METRICS:
            a = sum(all_res[zs][d][m] for d in dirs) / len(dirs)
            b = sum(all_res[lo][d][m] for d in dirs) / len(dirs)
            lines.append(f"| {m} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
    else:
        lines = ["| Direction | System | N | BLEU | chrF++ | TER |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['direction']} | {r['system']} | {r['n']} | {r['BLEU']} | {r['chrF++']} | {r['TER']} |" for r in rows]
    if bootstrap:
        lines += ["", f"95% bootstrap CIs ({bootstrap} resamples) are in benchmark_table.csv."]
    (out_dir / "benchmark_table.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--adapter_dir", default="outputs/run1/adapter")
    p.add_argument("--test_csv", default="data/processed/test.csv")
    p.add_argument("--directions", default="all")
    p.add_argument("--num_beams", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--bootstrap", type=int, default=0, help="resamples for 95%% CIs (e.g. 200); 0 = off")
    p.add_argument("--skip_zeroshot", action="store_true")
    p.add_argument("--out_dir", default="results")
    args = p.parse_args()

    from bikol_nmt.translator import Translator
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    rows = load_pairs(args.test_csv)
    directions = parse_directions(args.directions)

    systems = [] if args.skip_zeroshot else [("zero-shot", None)]
    systems.append(("lora", args.adapter_dir))
    all_res = {}
    for name, adapter in systems:
        tr = Translator(args.base_model, adapter_dir=adapter)
        all_res[name] = run_system(name, tr, rows, directions, args, out_dir)
        del tr
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    write_tables(all_res, directions, out_dir, args.bootstrap)


if __name__ == "__main__":
    main()
