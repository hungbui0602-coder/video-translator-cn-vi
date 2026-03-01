from __future__ import annotations

import logging
from typing import List

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.cache import TranslationCache

logger = logging.getLogger(__name__)

NLLB_MODEL = "facebook/nllb-200-distilled-600M"
M2M_MODEL = "facebook/m2m100_418M"


class OfflineTranslator:
    def __init__(self, model_type: str, device: str, cache: TranslationCache) -> None:
        self.model_type = model_type
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.cache = cache

        if model_type == "nllb":
            model_name = NLLB_MODEL
            self.src_lang = "zho_Hans"
            self.tgt_lang = "vie_Latn"
        elif model_type == "m2m100":
            model_name = M2M_MODEL
            self.src_lang = "zh"
            self.tgt_lang = "vi"
        else:
            raise ValueError("translate_model must be one of: nllb, m2m100")

        logger.info("Loading translation model %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def translate_batch(self, texts: List[str], batch_size: int = 8) -> List[str]:
        outputs: List[str] = [""] * len(texts)

        uncached_indexes: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            cached = self.cache.get(text)
            if cached:
                outputs[i] = cached
            else:
                uncached_indexes.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            logger.info("Translating %d uncached segments", len(uncached_texts))
            for i in tqdm(range(0, len(uncached_texts), batch_size), desc="Translating"):
                batch = uncached_texts[i : i + batch_size]
                translated = self._translate(batch)
                for src, dst, idx in zip(batch, translated, uncached_indexes[i : i + batch_size]):
                    fixed = self._post_process_vi(dst)
                    outputs[idx] = fixed
                    self.cache.set(src, fixed)

            self.cache.save()

        return outputs

    def _translate(self, batch: List[str]) -> List[str]:
        if self.model_type == "nllb":
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            forced_bos = self.tokenizer.convert_tokens_to_ids(self.tgt_lang)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                max_length=256,
                num_beams=4,
            )
        else:
            self.tokenizer.src_lang = self.src_lang
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.get_lang_id(self.tgt_lang),
                max_length=256,
                num_beams=4,
            )

        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    @staticmethod
    def _post_process_vi(text: str) -> str:
        t = " ".join(text.strip().split())
        if t and t[-1] not in ".!?…":
            t += "."
        return t
