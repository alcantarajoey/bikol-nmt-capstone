import argparse
import csv
import inspect
import json
import math
from pathlib import Path

from bikol_nmt.common import (CONFIG_NAME, DEFAULT_BASE_MODEL, LANGS, build_examples, load_pairs,
                              parse_directions)


def _warmup_arguments(training_args_type, train_size, batch_size, epochs, ratio):
    parameters = inspect.signature(training_args_type.__init__).parameters
    if "warmup_ratio" in parameters:
        return {"warmup_ratio": ratio}
    if "warmup_steps" not in parameters:
        raise RuntimeError("Transformers TrainingArguments supports neither warmup_ratio nor warmup_steps")
    steps_per_epoch = math.ceil(train_size / batch_size)
    return {"warmup_steps": math.ceil(steps_per_epoch * epochs * ratio)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--train_csv", default="data/processed/train.csv")
    p.add_argument("--val_csv", default="data/processed/validation.csv")
    p.add_argument("--output_dir", default="outputs/run1")
    p.add_argument("--directions", default="all",
                   help="'all' or e.g. 'bcl_North:eng_Latn,eng_Latn:bcl_North'")
    p.add_argument("--epochs", type=int, default=20, help="spec range: 15-30")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--r", type=int, default=16, help="spec range: 8-16")
    p.add_argument("--alpha", type=int, default=32, help="spec range: 16-32")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--patience", type=int, default=5, help="early-stop on val loss; 0 disables")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def lora_targets(model_name):
    return ["q", "v"] if "t5" in model_name.lower() else ["q_proj", "v_proj"]


def tokenize_examples(tokenizer, examples, max_len):
    """Tokenise per direction so src_lang/tgt_lang language tokens are set correctly."""
    from datasets import Dataset
    feats = []
    for direction in sorted({e["direction"] for e in examples}):
        group = [e for e in examples if e["direction"] == direction]
        tokenizer.src_lang = LANGS[group[0]["src_lang"]]["nllb"]
        tokenizer.tgt_lang = LANGS[group[0]["tgt_lang"]]["nllb"]
        enc = tokenizer([e["source"] for e in group], text_target=[e["target"] for e in group],
                        max_length=max_len, truncation=True)
        for i in range(len(group)):
            feats.append({"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                          "labels": enc["labels"][i]})
    return Dataset.from_list(feats)


def main():
    a = parse_args()
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    set_seed(a.seed)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    directions = parse_directions(a.directions)

    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    train_ex = build_examples(load_pairs(a.train_csv), directions, use_tag=True)
    val_ex = build_examples(load_pairs(a.val_csv), directions, use_tag=True)
    print(f"train examples: {len(train_ex)} | validation examples: {len(val_ex)} | directions: {len(directions)}")
    train_ds = tokenize_examples(tokenizer, train_ex, a.max_len)
    val_ds = tokenize_examples(tokenizer, val_ex, a.max_len)

    model = AutoModelForSeq2SeqLM.from_pretrained(a.base_model)
    lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.r, lora_alpha=a.alpha,
                      lora_dropout=a.dropout, target_modules=lora_targets(a.base_model), bias="none")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training_args = dict(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size * 2,
        learning_rate=a.lr,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        label_names=["labels"],
        report_to="none",
        seed=a.seed,
    )
    training_args.update(
        _warmup_arguments(Seq2SeqTrainingArguments, len(train_ds), a.batch_size, a.epochs, a.warmup_ratio)
    )
    args = Seq2SeqTrainingArguments(**training_args)
    callbacks = [EarlyStoppingCallback(early_stopping_patience=a.patience)] if a.patience > 0 else []
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
        callbacks=callbacks)
    trainer.train()

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    (adapter_dir / CONFIG_NAME).write_text(json.dumps({
        "base_model": a.base_model, "max_len": a.max_len, "use_tag": True,
        "directions": [f"{s}:{t}" for s, t in directions],
        "lora": {"r": a.r, "alpha": a.alpha, "dropout": a.dropout, "lr": a.lr, "epochs": a.epochs}}, indent=2))
    size_mb = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file()) / 1e6
    print(f"adapter saved to {adapter_dir} ({size_mb:.1f} MB)")

    hist = {}
    for rec in trainer.state.log_history:
        ep = round(rec.get("epoch", 0))
        if "loss" in rec:
            hist.setdefault(ep, {})["train_loss"] = rec["loss"]
        if "eval_loss" in rec:
            hist.setdefault(ep, {})["val_loss"] = rec["eval_loss"]
    res = Path("results")
    res.mkdir(exist_ok=True)
    with open(res / "loss_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        for ep in sorted(hist):
            w.writerow([ep, hist[ep].get("train_loss"), hist[ep].get("val_loss")])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eps = sorted(hist)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
        ax.plot(eps, [hist[e].get("train_loss") for e in eps], marker="o", label="train loss")
        ax.plot(eps, [hist[e].get("val_loss") for e in eps], marker="o", label="validation loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("LoRA fine-tuning: train vs validation loss")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(res / "loss_curves.png")
    except Exception as e:
        print("could not plot loss curves:", e)


if __name__ == "__main__":
    main()
