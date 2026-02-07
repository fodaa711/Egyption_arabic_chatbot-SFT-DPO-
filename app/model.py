import torch
import yaml
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


@dataclass
class Loaded:
    model: object
    tokenizer: object


class LLMEngine:
    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.base_model = self.cfg["base_model"]
        self.system_prompt = self.cfg["prompting"]["system"]
        self.use_chat_template = bool(self.cfg["prompting"].get("use_chat_template", True))
        self.gen_cfg = self.cfg["generation"]

        self.sft_dir = self.cfg["adapters"]["sft"]
        self.dpo_dir = self.cfg["adapters"]["dpo"]

        self.sft = self._load_with_adapter(self.sft_dir)
        self.dpo = self._load_with_adapter(self.dpo_dir)

    def _bnb(self):
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    def _load_base(self):
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            device_map="auto",
            quantization_config=self._bnb(),
            trust_remote_code=True,
        )
        base.eval()
        return base

    def _load_tokenizer_from(self, folder: str):
        tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        return tok

    def _load_with_adapter(self, adapter_dir: str) -> Loaded:
        base = self._load_base()
        tok = self._load_tokenizer_from(adapter_dir)
        model = PeftModel.from_pretrained(base, adapter_dir)
        model.eval()
        return Loaded(model=model, tokenizer=tok)

    def _build_inputs(self, tok, user_text: str):
        # Prefer official chat template if available.
        # Many modern tokenizers expose apply_chat_template.
        if self.use_chat_template and hasattr(tok, "apply_chat_template"):
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_text},
            ]
            return tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        # Fallback prompt (generic)
        prompt = f"{self.system_prompt}\n\nUser: {user_text}\nAssistant:"
        return tok(prompt, return_tensors="pt")["input_ids"]

    @torch.inference_mode()
    def generate(self, prompt: str, which: str, max_tokens: int | None):
        which = which.lower().strip()
        if which not in ("sft", "dpo"):
            raise ValueError("which must be 'sft' or 'dpo'")

        loaded = self.dpo if which == "dpo" else self.sft
        model, tok = loaded.model, loaded.tokenizer

        input_ids = self._build_inputs(tok, prompt).to(model.device)

        max_new = int(max_tokens or self.gen_cfg["max_new_tokens"])

        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new,
            do_sample=bool(self.gen_cfg.get("do_sample", True)),
            temperature=float(self.gen_cfg.get("temperature", 0.7)),
            top_p=float(self.gen_cfg.get("top_p", 0.9)),
            repetition_penalty=float(self.gen_cfg.get("repetition_penalty", 1.1)),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

        gen_tokens = out[0][input_ids.shape[-1]:]
        text = tok.decode(gen_tokens, skip_special_tokens=True).strip()
        return text
