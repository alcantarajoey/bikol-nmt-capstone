"""Inference wrapper shared by evaluate.py, latency_benchmark.py and the FastAPI service."""
import math

from .common import DEFAULT_BASE_MODEL, LANGS, make_source, read_adapter_config


class Translator:
    """Base NLLB model, optionally with a LoRA adapter (merged for low-latency inference)."""

    def __init__(self, base_model=DEFAULT_BASE_MODEL, adapter_dir=None, device=None,
                 merge=True, quantize=False, use_tag=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cpu" if quantize else (device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = read_adapter_config(adapter_dir) if adapter_dir else {}
        self.use_tag = (adapter_dir is not None) if use_tag is None else use_tag
        self.max_len = int(cfg.get("max_len", 64))
        self.mode = "lora" if adapter_dir else "zero-shot"

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForSeq2SeqLM.from_pretrained(base_model)
        if adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_dir)
            if merge:
                model = model.merge_and_unload()
        if quantize:
            model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        elif self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()

    def count_tokens(self, text, src="eng_Latn", tgt="eng_Latn"):
        return len(self.tokenizer(make_source(text, src, tgt, self.use_tag)).input_ids)

    def translate(self, texts, src, tgt, num_beams=4, max_new_tokens=None, batch_size=16):
        """Returns a list of {'text', 'confidence'}; confidence = exp(mean token log-prob) in (0, 1]."""
        torch = self.torch
        self.tokenizer.src_lang = LANGS[src]["nllb"]
        forced_bos = self.tokenizer.convert_tokens_to_ids(LANGS[tgt]["nllb"])
        results = []
        for i in range(0, len(texts), batch_size):
            batch = [make_source(t, src, tgt, self.use_tag) for t in texts[i:i + batch_size]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                 max_length=self.max_len * 2).to(self.device)
            with torch.inference_mode():
                out = self.model.generate(
                    **enc, forced_bos_token_id=forced_bos, num_beams=num_beams,
                    max_new_tokens=max_new_tokens or self.max_len * 2,
                    return_dict_in_generate=True, output_scores=True)
            decoded = self.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
            for text, conf in zip(decoded, self._confidence(out, num_beams)):
                results.append({"text": text.strip(), "confidence": conf})
        return results

    def _confidence(self, out, num_beams):
        torch = self.torch
        if num_beams > 1 and getattr(out, "sequences_scores", None) is not None:
            logp = out.sequences_scores.float().tolist()
            return [min(1.0, math.exp(x)) for x in logp]
        scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        gen = out.sequences[:, -scores.shape[1]:]
        mask = (gen != self.tokenizer.pad_token_id).float()
        mean_lp = (scores.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
        return [min(1.0, math.exp(x)) for x in mean_lp.tolist()]


class MockTranslator:
    """Model-free stand-in so the API and web UI can be developed/demoed without a GPU or adapter."""

    mode = "mock"

    def translate(self, texts, src, tgt, **_):
        return [{"text": t, "confidence": 0.5} for t in texts]
