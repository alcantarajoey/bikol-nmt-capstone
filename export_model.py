"""Task 2.4: merge the LoRA adapter into the base model for low-latency inference (optionally int8).

    python export_model.py --adapter_dir outputs/run1/adapter --out_dir outputs/run1/merged
    python export_model.py --adapter_dir outputs/run1/adapter --out_dir outputs/run1/merged_int8 --quantize
Serving normally just loads the adapter (main.py merges it at startup); this is for a standalone model.
"""
import argparse

from bikol_nmt.common import DEFAULT_BASE_MODEL


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--adapter_dir", default="outputs/run1/adapter")
    p.add_argument("--out_dir", default="outputs/run1/merged")
    p.add_argument("--quantize", action="store_true", help="save an int8 dynamic-quantized state dict (CPU)")
    a = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model = AutoModelForSeq2SeqLM.from_pretrained(a.base_model)
    model = PeftModel.from_pretrained(model, a.adapter_dir).merge_and_unload()
    AutoTokenizer.from_pretrained(a.base_model).save_pretrained(a.out_dir)
    if a.quantize:
        q = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        torch.save(q.state_dict(), f"{a.out_dir}/model_int8.pt")
    else:
        model.save_pretrained(a.out_dir)
    print("exported to", a.out_dir)


if __name__ == "__main__":
    main()
