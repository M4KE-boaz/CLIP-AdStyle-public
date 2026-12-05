"""Korean -> English style-query translation for the demo (local-only, pinned revision).

The CLIP text encoder is English-only and frozen, so Korean queries are translated
before retrieval/generation. The translation model is the same local Qwen3-VL snapshot
used for captioning; nothing is downloaded. Translation quality is NOT evaluated.
"""

import re
import threading

HANGUL = re.compile("[ᄀ-ᇿ㄰-㆏가-힯]")

PROMPT = (
    "Translate the following Korean text into natural English. It describes the "
    "background style of a product photo. Translate faithfully: do not add any "
    "colors, lighting, materials or other details that are not in the Korean text. "
    "Output only the English translation.\n\nKorean: {text}"
)


def contains_hangul(text):
    return bool(HANGUL.search(text or ""))


class QwenTranslator:
    """Lazy greedy translator. Deterministic output is cached per input text."""

    def __init__(self, model_id, revision, *, device=None, max_new_tokens=64):
        if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
            raise ValueError("translation model revision must be a pinned 40-hex commit")
        self.model_id, self.revision = model_id, revision
        self.device, self.max_new_tokens = device, max_new_tokens
        self._model = self._processor = None
        self._cache = {}
        self._lock = threading.Lock()

    def _load(self):
        import torch
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        if self.device:
            device = self.device
        elif torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        # bf16 halves memory (~8GB for 4B) on CUDA and CPU; MPS uses fp16.
        dtype = torch.float16 if device == "mps" else torch.bfloat16
        # Text-only: the tokenizer avoids the vision/video processor (torchvision) stack.
        self._processor = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=True
        )
        self._model = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id,
                revision=self.revision,
                local_files_only=True,
                dtype=dtype,
            )
            .to(device)
            .eval()
        )
        self.device = device

    def translate(self, text):
        text = text.strip()
        with self._lock:
            if text in self._cache:
                return self._cache[text]
            if self._model is None:
                self._load()
            import torch

            messages = [{"role": "user", "content": PROMPT.format(text=text)}]
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                out = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                )
            new_tokens = out[0, inputs["input_ids"].shape[1]:]
            result = self._processor.decode(new_tokens, skip_special_tokens=True)
            result = " ".join(result.strip().strip('"').split())
            self._cache[text] = result
            return result

    def close(self):
        with self._lock:
            self._model = self._processor = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
