
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

from model import create_model_from_config
from tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parent

DEFAULT_MODEL = ROOT / "models" / "McConversationBot-V2-62.1M" / "pretrained.pt"
DEFAULT_TOKENIZER = ROOT / "data" / "v15" / "tokenizer.json"

SPECIAL_TOKENS = {
    "<|user|>": 4096,
    "<|assistant|>": 4097,
    "<|end|>": 4098,
}

MAX_CONTEXT_FALLBACK = 512


def section(title: str) -> None:
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


def resolve_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return bool(value)


def load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found:\n{path}")

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Unsupported checkpoint format: {type(checkpoint).__name__}"
        )

    return checkpoint


def resolve_model_path(value: str | None) -> Path:
    if value:
        path = resolve_path(value)

        if path.is_dir():
            candidates = [
                path / "final.pt",
                path / "model.pt",
                path / "instruct.pt",
                path / "pretrained.pt",
                path / "pretrain.pt",
                path / "best.pt",
                path / "checkpoint.pt",
                path / "instruct" / "best.pt",
                path / "instruct" / "final.pt",
                path / "instruct" / "checkpoint.pt",
            ]

            for candidate in candidates:
                if candidate.is_file():
                    return candidate

            raise FileNotFoundError(
                f"No recognized checkpoint found in:\n{path}"
            )

        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found:\n{path}")

        return path

    if DEFAULT_MODEL.is_file():
        return DEFAULT_MODEL

    candidates: list[Path] = []

    for directory in (ROOT / "models", ROOT / "checkpoints"):
        if directory.is_dir():
            candidates.extend(directory.rglob("pretrained.pt"))

    if candidates:
        return max(candidates, key=lambda candidate: candidate.stat().st_mtime)

    raise FileNotFoundError(
        "No model checkpoint was found. Use --model to specify one."
    )


def get_model_config(
    checkpoint: dict[str, Any],
    checkpoint_path: Path,
) -> dict[str, Any]:
    raw = checkpoint.get("model_config")

    if not isinstance(raw, dict):
        raw = checkpoint.get("config")

    if not isinstance(raw, dict):
        config_path = checkpoint_path.parent / "model_config.json"
        if config_path.is_file():
            with config_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)

    if not isinstance(raw, dict):
        raise RuntimeError(
            "The checkpoint does not contain a usable model_config."
        )

    config = dict(raw)

    aliases = {
        "vocab_size": ("vocab_size", "vocabulary_size"),
        "n_embed": ("n_embed", "embedding_dim", "n_embd"),
        "n_head": ("n_head", "num_heads", "n_heads"),
        "n_layer": ("n_layer", "num_layers", "n_layers"),
        "block_size": ("block_size", "context_length", "max_seq_len"),
        "dropout": ("dropout", "dropout_rate"),
    }

    for target, names in aliases.items():
        if config.get(target) is None:
            for name in names:
                if config.get(name) is not None:
                    config[target] = config[name]
                    break

    integer_fields = (
        "vocab_size",
        "n_embed",
        "n_head",
        "n_layer",
        "block_size",
        "mlp_hidden_size",
        "n_kv_head",
    )

    missing = [key for key in integer_fields[:5] if config.get(key) is None]
    if missing:
        raise RuntimeError(
            "Checkpoint configuration is incomplete. Missing: "
            + ", ".join(missing)
        )

    for key in integer_fields:
        if config.get(key) is not None:
            try:
                config[key] = int(config[key])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid integer config field {key!r}: {config[key]!r}"
                ) from exc

    try:
        config["dropout"] = float(config.get("dropout", 0.05))
        config["rope_theta"] = float(config.get("rope_theta", 10000.0))
        config["mlp_ratio"] = float(config.get("mlp_ratio", 2.6666667))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Invalid numeric value in model configuration."
        ) from exc

    defaults = {
        "bias": False,
        "use_rmsnorm": True,
        "use_rope": True,
        "use_swiglu": True,
        "use_gqa": False,
        "use_sdpa": True,
        "architecture": "orangeglasses_gpt",
    }

    for key, value in defaults.items():
        config.setdefault(key, value)

    config.setdefault("n_kv_head", config["n_head"])
    config.setdefault("mlp_hidden_size", 1728)

    for key in (
        "bias",
        "use_rmsnorm",
        "use_rope",
        "use_swiglu",
        "use_gqa",
        "use_sdpa",
    ):
        config[key] = parse_bool(config[key])

    return config


def get_state_dict(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    for key in ("model", "model_state_dict", "state_dict", "weights"):
        state = checkpoint.get(key)
        if isinstance(state, dict) and state:
            if all(isinstance(value, torch.Tensor) for value in state.values()):
                return state

    if checkpoint and all(
        isinstance(value, torch.Tensor) for value in checkpoint.values()
    ):
        return checkpoint

    raise RuntimeError("Could not locate model weights in the checkpoint.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def find_tokenizer_path(
    requested: str | None,
    checkpoint: dict[str, Any],
    model_path: Path,
) -> Path:
    candidates: list[Path] = []

    if requested:
        candidates.append(resolve_path(requested))

    checkpoint_tokenizer = checkpoint.get("tokenizer_path")
    if isinstance(checkpoint_tokenizer, str) and checkpoint_tokenizer:
        candidates.append(resolve_path(checkpoint_tokenizer))

    candidates.extend([
        model_path.parent / "tokenizer.json",
        model_path.parent.parent / "tokenizer.json",
        DEFAULT_TOKENIZER,
        ROOT / "data" / "tokenizer.json",
    ])

    for version in range(30, 0, -1):
        candidates.append(ROOT / "data" / f"v{version}" / "tokenizer.json")

    seen: set[str] = set()

    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Tokenizer not found. Supply --tokenizer with the correct tokenizer.json path."
    )


def load_tokenizer(path: Path) -> BPETokenizer:
    tokenizer = BPETokenizer(str(path))

    if not callable(getattr(tokenizer, "encode", None)):
        raise RuntimeError("BPETokenizer does not provide an encode() method.")

    if not callable(getattr(tokenizer, "decode", None)):
        raise RuntimeError("BPETokenizer does not provide a decode() method.")

    return tokenizer


def encode_text(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text)

    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    elif isinstance(encoded, tuple):
        encoded = list(encoded)
    elif not isinstance(encoded, list):
        encoded = list(encoded)

    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]

    return [int(token) for token in encoded]


def decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    if not token_ids:
        return ""

    try:
        result = tokenizer.decode(token_ids)
    except (TypeError, ValueError):
        result = tokenizer.decode(torch.tensor(token_ids, dtype=torch.long))

    return result if isinstance(result, str) else str(result)


def get_special_token_ids(
    tokenizer_path: Path,
    config: dict[str, Any],
) -> dict[str, int]:
    result = dict(SPECIAL_TOKENS)

    try:
        with tokenizer_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, json.JSONDecodeError):
        raw = {}

    def inspect_mapping(value: Any) -> None:
        if not isinstance(value, dict):
            return

        for token, token_id in value.items():
            if token in result:
                try:
                    result[token] = int(token_id)
                except (TypeError, ValueError):
                    pass

    inspect_mapping(raw.get("special_tokens"))
    inspect_mapping(raw.get("vocab"))

    model_data = raw.get("model")
    if isinstance(model_data, dict):
        inspect_mapping(model_data.get("vocab"))

    added_tokens = raw.get("added_tokens")
    if isinstance(added_tokens, list):
        for item in added_tokens:
            if not isinstance(item, dict):
                continue
            token = item.get("content")
            token_id = item.get("id")
            if token in result and token_id is not None:
                try:
                    result[token] = int(token_id)
                except (TypeError, ValueError):
                    pass

    inspect_mapping(config.get("special_tokens"))

    return result


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")

    return device


def load_model(
    model_path: Path,
    tokenizer_path: Path,
    device: torch.device,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    section("LOADING CHECKPOINT")

    checkpoint = load_checkpoint(model_path)
    config = get_model_config(checkpoint, model_path)
    state_dict = get_state_dict(checkpoint)

    print(f"Checkpoint: {model_path}")
    print(
        "Model name: "
        f"{checkpoint.get('model_name', config.get('model_name', 'Unknown'))}"
    )
    print(
        "Checkpoint version: "
        f"{checkpoint.get('version', config.get('model_version', 'Unknown'))}"
    )
    print(f"Architecture: {config['architecture']}")
    print(f"Vocabulary: {config['vocab_size']}")
    print(f"Embedding: {config['n_embed']}")
    print(f"Heads: {config['n_head']}")
    print(f"Layers: {config['n_layer']}")
    print(f"Context: {config['block_size']}")
    print(f"Device: {device}")

    tokenizer = load_tokenizer(tokenizer_path)

    expected_sha = checkpoint.get("tokenizer_sha256")
    if isinstance(expected_sha, str) and expected_sha:
        actual_sha = sha256_file(tokenizer_path)
        if actual_sha.upper() != expected_sha.upper():
            raise RuntimeError(
                "Tokenizer SHA-256 mismatch.\n"
                f"Checkpoint expects: {expected_sha}\n"
                f"Selected tokenizer: {actual_sha}\n"
                f"Selected file: {tokenizer_path}\n"
                "Use the tokenizer that was used during training."
            )

    print(f"Tokenizer: {tokenizer_path}")

    tokenizer_ids = encode_text(tokenizer, "Hello")
    if not tokenizer_ids:
        raise RuntimeError("Tokenizer produced no tokens for a test string.")

    if config["vocab_size"] <= 0:
        raise RuntimeError("Invalid model vocabulary size.")

    if min(tokenizer_ids) < 0 or max(tokenizer_ids) >= config["vocab_size"]:
        raise RuntimeError("Tokenizer emitted an ID outside the model vocabulary.")

    special_ids = get_special_token_ids(tokenizer_path, config)

    for token, expected_id in SPECIAL_TOKENS.items():
        actual = encode_text(tokenizer, token)
        if actual != [special_ids[token]]:
            raise RuntimeError(
                f"Special-token encoding mismatch for {token}: "
                f"expected [{special_ids[token]}], got {actual}"
            )

        if special_ids[token] != expected_id:
            raise RuntimeError(
                f"Unexpected ID for {token}: {special_ids[token]}; "
                f"expected {expected_id}. Check the matching tokenizer."
            )

    model_config = dict(config)

    for key in (
        "vocab_size",
        "n_embed",
        "n_head",
        "n_layer",
        "block_size",
        "mlp_hidden_size",
        "n_kv_head",
    ):
        if model_config.get(key) is not None:
            model_config[key] = int(model_config[key])

    for key in ("dropout", "rope_theta", "mlp_ratio"):
        if model_config.get(key) is not None:
            model_config[key] = float(model_config[key])

    print(
        "Factory vocab_size:",
        repr(model_config["vocab_size"]),
        type(model_config["vocab_size"]).__name__,
    )

    model = create_model_from_config(model_config)
    result = model.load_state_dict(state_dict, strict=False)

    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)

    if missing or unexpected:
        details = []
        if missing:
            details.append("Missing keys:\n" + "\n".join(missing[:30]))
        if unexpected:
            details.append("Unexpected keys:\n" + "\n".join(unexpected[:30]))
        raise RuntimeError(
            "Checkpoint weights do not match the model architecture.\n"
            + "\n\n".join(details)
        )

    model.to(device)
    model.eval()

    parameter_count = sum(p.numel() for p in model.parameters())
    checkpoint_count = checkpoint.get("parameter_count")

    print(f"Parameters: {parameter_count:,}")
    if checkpoint_count is not None:
        print(f"Checkpoint parameter metadata: {int(checkpoint_count):,}")

    print("Weights loaded successfully.")

    metadata = {
        "tokenizer": tokenizer,
        "tokenizer_path": tokenizer_path,
        "special_ids": special_ids,
        "parameter_count": parameter_count,
    }

    del checkpoint, state_dict

    return model, config, metadata


def forward_logits(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    output = model(input_ids)

    if isinstance(output, torch.Tensor):
        logits = output
    elif isinstance(output, (tuple, list)) and output:
        logits = output[0]
    elif isinstance(output, dict):
        logits = output.get("logits")
        if logits is None:
            raise RuntimeError("Model output dictionary contains no logits.")
    else:
        raise RuntimeError(f"Unsupported model output: {type(output).__name__}")

    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        shape = getattr(logits, "shape", None)
        raise RuntimeError(f"Expected 3D tensor logits, got {shape}.")

    return logits


def filter_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.numel():
        return logits

    threshold = torch.topk(logits, top_k).values[-1]
    return logits.masked_fill(logits < threshold, float("-inf"))


def filter_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    remove = cumulative_probs > top_p
    remove[1:] = remove[:-1].clone()
    remove[0] = False

    return logits.scatter(
        0,
        sorted_indices[remove],
        float("-inf"),
    )


@torch.inference_mode()
def generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    device: torch.device,
    context_size: int,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    end_token_id: int | None = None,
    stop_token_ids: set[int] | None = None,
    repetition_penalty: float = 1.0,
) -> str:
    if max_new_tokens < 1:
        return ""
    if temperature < 0:
        raise ValueError("Temperature cannot be negative.")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")
    if repetition_penalty < 1:
        raise ValueError("Repetition penalty must be at least 1.")

    prompt_ids = encode_text(tokenizer, prompt)
    if not prompt_ids:
        raise RuntimeError("The prompt encoded to zero tokens.")

    # These tokens control the conversation format and must never
    # appear as part of the displayed assistant answer.
    stop_ids = set(stop_token_ids or ())
    if end_token_id is not None:
        stop_ids.add(end_token_id)

    generated: list[int] = []
    seen_ids: set[int] = set()

    for _ in range(max_new_tokens):
        context_ids = (prompt_ids + generated)[-context_size:]

        input_tensor = torch.tensor(
            [context_ids],
            dtype=torch.long,
            device=device,
        )

        logits = forward_logits(model, input_tensor)
        next_logits = logits[0, -1, :].float().clone()

        if not torch.isfinite(next_logits).any():
            raise RuntimeError("All next-token logits are non-finite.")

        # Prevent the model from starting a new user or assistant
        # message inside the response. The end token remains available
        # so the model can terminate naturally.
        for token_id in stop_ids:
            if token_id != end_token_id and 0 <= token_id < next_logits.numel():
                next_logits[token_id] = float("-inf")

        if repetition_penalty > 1 and seen_ids:
            for token_id in seen_ids:
                if 0 <= token_id < next_logits.numel():
                    if next_logits[token_id] > 0:
                        next_logits[token_id] /= repetition_penalty
                    else:
                        next_logits[token_id] *= repetition_penalty

        if temperature == 0:
            next_token = int(torch.argmax(next_logits).item())
        else:
            next_logits /= temperature
            next_logits = filter_top_k(next_logits, top_k)
            next_logits = filter_top_p(next_logits, top_p)

            probabilities = torch.softmax(next_logits, dim=-1)

            if (
                not torch.isfinite(probabilities).all()
                or probabilities.sum().item() <= 0
            ):
                raise RuntimeError("Invalid next-token probabilities.")

            next_token = int(
                torch.multinomial(probabilities, num_samples=1).item()
            )

        if next_token in stop_ids:
            break

        generated.append(next_token)
        seen_ids.add(next_token)

    # Decode only generated tokens, never the prompt. Strip any
    # serialized conversation markers if a model emits their text anyway.
    response = decode_tokens(tokenizer, generated)

    for marker in SPECIAL_TOKENS:
        response = response.replace(marker, "")

    return response.strip()


def make_prompt(
    user_message: str,
    history: list[tuple[str, str]],
    *,
    user_token: str = "<|user|>",
    assistant_token: str = "<|assistant|>",
    end_token: str = "<|end|>",
    max_history: int = 8,
) -> str:
    parts: list[str] = []

    if max_history > 0:
        for user_text, assistant_text in history[-max_history:]:
            parts.append(
                f"{user_token}\n{user_text.strip()}\n"
                f"{assistant_token}\n{assistant_text.strip()}\n"
                f"{end_token}\n"
            )

    parts.append(
        f"{user_token}\n{user_message.strip()}\n"
        f"{assistant_token}\n"
    )

    return "".join(parts)


def show_info(
    model_path: Path,
    tokenizer_path: Path,
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    section("MODEL INFORMATION")

    print(f"Checkpoint:         {model_path}")
    print(f"Tokenizer:          {tokenizer_path}")
    print(f"Architecture:       {config['architecture']}")
    print(f"Vocabulary size:    {config['vocab_size']}")
    print(f"Embedding size:     {config['n_embed']}")
    print(f"Attention heads:    {config['n_head']}")
    print(f"Transformer layers: {config['n_layer']}")
    print(f"Context size:       {config['block_size']}")
    print(f"Dropout:            {config['dropout']}")
    print(f"Parameters:         {metadata['parameter_count']:,}")

    print("\nSpecial token IDs:")
    for token, token_id in metadata["special_ids"].items():
        print(f"  {token:<16} {token_id}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="McConversationBot checkpoint inference"
    )

    parser.add_argument("--model", default=None, help="Checkpoint file or directory.")
    parser.add_argument("--tokenizer", default=None, help="Matching tokenizer.json path.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--prompt", default=None, help="Generate one response.")
    parser.add_argument(
        "--max-tokens",
        "--max-new-tokens",
        dest="max_tokens",
        type=int,
        default=100,
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--history-turns", type=int, default=8)
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--show-special-token-ids", action="store_true")

    args = parser.parse_args()

    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1.")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative.")
    if args.temperature < 0:
        parser.error("--temperature cannot be negative.")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1].")
    if args.repetition_penalty < 1:
        parser.error("--repetition-penalty must be at least 1.")
    if args.history_turns < 0:
        parser.error("--history-turns cannot be negative.")

    try:
        model_path = resolve_model_path(args.model)
        checkpoint = load_checkpoint(model_path)

        tokenizer_path = find_tokenizer_path(
            args.tokenizer,
            checkpoint,
            model_path,
        )
        del checkpoint

        device = resolve_device(args.device)

        model, config, metadata = load_model(
            model_path,
            tokenizer_path,
            device,
        )

        tokenizer = metadata["tokenizer"]
        special_ids = metadata["special_ids"]

        if args.info:
            show_info(model_path, tokenizer_path, config, metadata)

        if args.show_special_token_ids:
            section("SPECIAL TOKEN IDS")
            for token, token_id in special_ids.items():
                print(f"{token} = {token_id}")

        if args.info and args.prompt is None:
            return 0

        generation_options = {
            "device": device,
            "context_size": max(
                1,
                int(config.get("block_size", MAX_CONTEXT_FALLBACK)),
            ),
            "max_new_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "end_token_id": special_ids["<|end|>"],
            "stop_token_ids": {
                special_ids["<|user|>"],
                special_ids["<|assistant|>"],
                special_ids["<|end|>"],
            },
            "repetition_penalty": args.repetition_penalty,
        }

        if args.prompt is not None:
            prompt = make_prompt(args.prompt, [])
            response = generate(
                model,
                tokenizer,
                prompt,
                **generation_options,
            )
            print(response)
            return 0

        section("MCCONVERSATIONBOT CHAT")
        print("Type /exit to quit, /clear to clear history.\n")

        history: list[tuple[str, str]] = []

        while True:
            try:
                user_message = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_message:
                continue

            if user_message.lower() in {"/exit", "/quit", "exit", "quit"}:
                print("Goodbye!")
                break

            if user_message.lower() == "/clear":
                history.clear()
                print("Chat history cleared.")
                continue

            prompt = make_prompt(
                user_message,
                history,
                max_history=args.history_turns,
            )

            try:
                response = generate(
                    model,
                    tokenizer,
                    prompt,
                    **generation_options,
                )
            except Exception as exc:
                print(f"\nGeneration error: {exc}", file=sys.stderr)
                continue

            if not response:
                response = "(No response generated.)"

            print(f"Model: {response}\n")
            history.append((user_message, response))

    except Exception as exc:
        print(f"\nINFERENCE ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
