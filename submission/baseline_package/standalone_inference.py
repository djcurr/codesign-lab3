#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from runtime_model import TransformerLanguageModel, build_config_from_checkpoint


PACKAGE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PACKAGE_DIR / "best_model.pt"
TOKENIZER_PATH = PACKAGE_DIR / "tokenizer.json"


def maybe_set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def total_artifact_size_bytes(paths: list[Path]) -> int:
    return sum(path.stat().st_size for path in paths if path.exists() and path.is_file())


class ByteBPETokenizerWrapper:
    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path))
        vocab = self.tokenizer.get_vocab()
        self.token_to_id = dict(vocab)
        self.id_to_token = {idx: tok for tok, idx in vocab.items()}
        self.pad_token_id = self._find_token_id("<PAD>", "<|endoftext|>", default=0)
        self.bos_token_id = self._find_token_id("<BOS>", "<|im_start|>", "<s>", default=1)
        self.eos_token_id = self._find_token_id("<EOS>", "<|im_end|>", "</s>", default=2)
        self.vocab_size = len(vocab)

    def _find_token_id(self, *candidates: str, default: int | None = None) -> int:
        for token in candidates:
            if token in self.token_to_id:
                return self.token_to_id[token]
        if default is not None:
            return default
        raise KeyError(f"Could not find any token from {candidates}")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self.tokenizer.encode(text).ids
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
            ids = [idx for idx in ids if idx not in special]
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def strip_module_prefix(state_dict: dict) -> dict:
    if not state_dict or not all(key.startswith("module.") for key in state_dict.keys()):
        return state_dict
    return {key[len("module."):]: value for key, value in state_dict.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone inference entry point for baseline submission")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt text")
    parser.add_argument("--max_new_tokens", type=int, default=64, help="Maximum number of new tokens")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 uses greedy decoding)")
    parser.add_argument("--top_k", type=int, default=0, help="Top-k filtering")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p filtering")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_json", type=str, default=None, help="Optional path to save JSON output")
    return parser.parse_args()


def generate(model: TransformerLanguageModel, input_ids: torch.Tensor, max_new_tokens: int, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    generated = input_ids
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(generated)[:, -1, :]
            logits = logits / max(temperature, 1e-5)

            if top_k > 0:
                k = min(top_k, logits.size(-1))
                top_k_values, _ = torch.topk(logits, k, dim=-1)
                threshold = top_k_values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)

            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                remove_mask = torch.zeros_like(remove, dtype=torch.bool)
                remove_mask.scatter_(dim=-1, index=sorted_indices, src=remove)
                logits = logits.masked_fill(remove_mask, torch.finfo(logits.dtype).min)

            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1)
            else:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            generated = torch.cat([generated, next_token.unsqueeze(-1)], dim=-1)
            if (next_token == model.config.eos_token_id).all():
                break
    return generated


def main() -> int:
    args = parse_args()
    maybe_set_seed(args.seed)
    device = resolve_device(args.device)

    tokenizer = ByteBPETokenizerWrapper(TOKENIZER_PATH)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    config = build_config_from_checkpoint(
        checkpoint=checkpoint,
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    model = TransformerLanguageModel(config)
    model.load_state_dict(strip_module_prefix(checkpoint["model_state_dict"]))
    model.to(device)
    model.eval()

    encoded_prompt = tokenizer.encode(args.prompt, add_special_tokens=True)
    input_ids = torch.tensor([encoded_prompt], dtype=torch.long, device=device)

    start = time.perf_counter()
    generated_ids = generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_time_sec = time.perf_counter() - start

    full_ids = generated_ids[0].tolist()
    response_ids = full_ids[len(encoded_prompt):]
    generated_text = tokenizer.decode(full_ids, skip_special_tokens=True)
    response_text = tokenizer.decode(response_ids, skip_special_tokens=True)
    num_generated_tokens = len(response_ids)
    seconds_per_generated_token = wall_time_sec / num_generated_tokens if num_generated_tokens > 0 else None
    tokens_per_second = num_generated_tokens / wall_time_sec if wall_time_sec > 0 and num_generated_tokens > 0 else None

    result = {
        "submission_name": "lab3-modern",
        "prompt": args.prompt,
        "generated_text": generated_text,
        "response_text": response_text,
        "num_generated_tokens": num_generated_tokens,
        "wall_time_sec": wall_time_sec,
        "seconds_per_generated_token": seconds_per_generated_token,
        "tokens_per_second": tokens_per_second,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "artifact_size_bytes": total_artifact_size_bytes([CHECKPOINT_PATH, TOKENIZER_PATH, PACKAGE_DIR / "runtime_model.py", PACKAGE_DIR / "standalone_inference.py"]),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "extra": {
            "checkpoint_file": CHECKPOINT_PATH.name,
            "tokenizer_file": TOKENIZER_PATH.name,
        },
    }

    json_text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_text + "\n", encoding="utf-8")
    print(json_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
