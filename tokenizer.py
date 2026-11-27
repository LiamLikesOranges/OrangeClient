
"""
OrangeGlasses Byte-Level BPE Tokenizer
Production-compatible byte-level BPE tokenizer.

Vocabulary:
    0-255    Raw UTF-8 byte tokens
    256-4095 Learned BPE tokens
    4096     <|user|>
    4097     <|assistant|>
    4098     <|end|>
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence, Union


BASE_VOCAB_SIZE = 256
DEFAULT_BPE_VOCAB_SIZE = 4096

SPECIAL_TOKENS = {
    "<|user|>": 4096,
    "<|assistant|>": 4097,
    "<|end|>": 4098,
}

EXPECTED_TOTAL_VOCAB_SIZE = 4099
TOKENIZER_FORMAT = "OrangeGlasses V3 Tokenizer"
TOKENIZER_TYPE = "BPETokenizer"


class BPETokenizer:
    BASE_VOCAB_SIZE = BASE_VOCAB_SIZE
    DEFAULT_VOCAB_SIZE = DEFAULT_BPE_VOCAB_SIZE
    SPECIAL_TOKENS = dict(SPECIAL_TOKENS)

    def __init__(
        self,
        vocab_size: int | str | Path = DEFAULT_BPE_VOCAB_SIZE,
        special_tokens: dict[str, int] | None = None,
    ):
        # Backward compatibility: BPETokenizer("tokenizer.json")
        if isinstance(vocab_size, (str, Path)):
            loaded = type(self).load(vocab_size)
            self.__dict__.update(loaded.__dict__)
            return

        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError(
                f"vocab_size must be int, got {type(vocab_size).__name__}"
            )

        if vocab_size < self.BASE_VOCAB_SIZE:
            raise ValueError(
                f"vocab_size must be at least {self.BASE_VOCAB_SIZE}, got {vocab_size}"
            )

        self.bpe_vocab_size = vocab_size
        self.special_tokens = (
            dict(self.SPECIAL_TOKENS)
            if special_tokens is None
            else {str(k): int(v) for k, v in special_tokens.items()}
        )

        self._validate_special_tokens()

        self.vocab: dict[int, bytes] = {}
        self.inverse_vocab: dict[bytes, int] = {}

        for token_id in range(self.BASE_VOCAB_SIZE):
            token_bytes = bytes([token_id])
            self.vocab[token_id] = token_bytes
            self.inverse_vocab[token_bytes] = token_id

        self.merges: list[tuple[int, int]] = []
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.bpe_ranks = self.merge_ranks

        self._refresh_special_ids()
        self._merge_lookup = self.merge_ranks

    def _validate_special_tokens(self) -> None:
        if not self.special_tokens:
            raise ValueError("Tokenizer must contain at least one special token.")

        ids = list(self.special_tokens.values())
        if len(ids) != len(set(ids)):
            raise ValueError("Special-token IDs must be unique.")

        for name, token_id in self.special_tokens.items():
            if token_id < 0:
                raise ValueError(f"Special token {name!r} has invalid ID {token_id}.")

        required = ("<|user|>", "<|assistant|>", "<|end|>")
        if all(name in self.special_tokens for name in required):
            user_id = self.special_tokens["<|user|>"]
            assistant_id = self.special_tokens["<|assistant|>"]
            end_id = self.special_tokens["<|end|>"]

            if assistant_id != user_id + 1:
                raise ValueError("<|assistant|> must immediately follow <|user|>.")
            if end_id != assistant_id + 1:
                raise ValueError("<|end|> must immediately follow <|assistant|>.")

    def _build_special_pattern(self) -> None:
        if not self.special_tokens:
            self._special_pattern = None
            return

        tokens = sorted(self.special_tokens, key=len, reverse=True)
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in tokens) + ")"
        )

    def _refresh_special_lookup(self) -> None:
        self._special_by_id = {
            int(token_id): token
            for token, token_id in self.special_tokens.items()
        }

    def _refresh_special_ids(self) -> None:
        self.user_token_id = self.special_tokens.get(
            "<|user|>", self.bpe_vocab_size
        )
        self.assistant_token_id = self.special_tokens.get(
            "<|assistant|>", self.bpe_vocab_size + 1
        )
        self.end_token_id = self.special_tokens.get(
            "<|end|>", self.bpe_vocab_size + 2
        )

        self.vocab_size = self.bpe_vocab_size + len(self.special_tokens)
        self.total_vocab_size = self.vocab_size

        self._validate_special_tokens()
        self._build_special_pattern()
        self._refresh_special_lookup()
        self._merge_lookup = self.merge_ranks

    def train(
        self,
        texts: Iterable[str],
        min_frequency: int = 2,
        verbose: bool = True,
    ) -> None:
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1.")

        if isinstance(texts, str):
            texts = [texts]

        sequences = [
            list(str(text).encode("utf-8"))
            for text in texts
            if text is not None and str(text)
        ]

        if not sequences:
            raise ValueError("Cannot train tokenizer on an empty dataset.")

        target_merges = self.bpe_vocab_size - self.BASE_VOCAB_SIZE
        if target_merges <= 0:
            return

        if verbose:
            print("=" * 70)
            print("TRAINING BYTE-LEVEL BPE TOKENIZER")
            print(f"Base vocabulary : {self.BASE_VOCAB_SIZE}")
            print(f"BPE vocabulary  : {self.bpe_vocab_size}")
            print(f"Target merges   : {target_merges}")
            print(f"Min frequency   : {min_frequency}")
            print("=" * 70)

        for merge_number in range(target_merges):
            pair_counts = Counter()

            for sequence in sequences:
                pair_counts.update(zip(sequence, sequence[1:]))

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < min_frequency:
                break

            left, right = best_pair
            if left not in self.vocab or right not in self.vocab:
                raise RuntimeError(f"Unknown token in merge pair {best_pair}.")

            new_token_id = self.BASE_VOCAB_SIZE + len(self.merges)
            merged_bytes = self.vocab[left] + self.vocab[right]

            self.vocab[new_token_id] = merged_bytes
            self.inverse_vocab[merged_bytes] = new_token_id
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = new_token_id

            new_sequences = []
            for sequence in sequences:
                output = []
                i = 0

                while i < len(sequence):
                    if (
                        i + 1 < len(sequence)
                        and sequence[i] == left
                        and sequence[i + 1] == right
                    ):
                        output.append(new_token_id)
                        i += 2
                    else:
                        output.append(sequence[i])
                        i += 1

                new_sequences.append(output)

            sequences = new_sequences

            if verbose and (
                (merge_number + 1) % 100 == 0
                or merge_number == target_merges - 1
            ):
                print(
                    f"Merge {merge_number + 1}/{target_merges} "
                    f"| frequency={best_count:,}"
                )

        self._refresh_special_ids()

        if verbose:
            print(f"Training complete. Total vocabulary: {self.vocab_size}")

    def _apply_merges(self, tokens: Sequence[int]) -> list[int]:
        if len(tokens) < 2 or not self._merge_lookup:
            return list(tokens)

        values = list(tokens)
        count = len(values)
        prev = [i - 1 for i in range(count)]
        next_node = [i + 1 for i in range(count)]
        prev[0] = -1
        next_node[-1] = -1

        heap: list[tuple[int, int]] = []
        lookup = self._merge_lookup

        for i in range(count - 1):
            rank = lookup.get((values[i], values[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i))

        while heap:
            rank, left = heapq.heappop(heap)
            right = next_node[left]

            if right == -1 or lookup.get((values[left], values[right])) != rank:
                continue

            previous = prev[left]
            following = next_node[right]

            values[left] = rank
            next_node[left] = following

            if following != -1:
                prev[following] = left

            prev[right] = -1
            next_node[right] = -1

            if previous != -1:
                new_rank = lookup.get((values[previous], values[left]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, previous))

            if following != -1:
                new_rank = lookup.get((values[left], values[following]))
                if new_rank is not None:
                    heapq.heappush(heap, (new_rank, left))

        first = 0
        while prev[first] != -1:
            first = prev[first]

        output = []
        current = first
        while current != -1:
            output.append(values[current])
            current = next_node[current]

        return output

    def _apply_merges_reference(self, tokens: Sequence[int]) -> list[int]:
        current = list(tokens)

        for left, right in self.merges:
            new_token_id = self.merge_ranks.get((left, right))
            if new_token_id is None:
                continue

            output = []
            i = 0
            while i < len(current):
                if (
                    i + 1 < len(current)
                    and current[i] == left
                    and current[i + 1] == right
                ):
                    output.append(new_token_id)
                    i += 2
                else:
                    output.append(current[i])
                    i += 1

            current = output
            if len(current) < 2:
                break

        return current

    def _encode_plain_text(self, text: str) -> list[int]:
        if not text:
            return []
        return self._apply_merges(list(text.encode("utf-8", errors="strict")))

    def encode(self, text: str) -> list[int]:
        if text is None:
            return []
        if not isinstance(text, str):
            text = str(text)
        if not text:
            return []

        pattern = self._special_pattern
        if pattern is None:
            return self._encode_plain_text(text)

        output = []
        cursor = 0

        for match in pattern.finditer(text):
            start, end = match.span()
            if start > cursor:
                output.extend(self._encode_plain_text(text[cursor:start]))

            token_id = self.special_tokens.get(match.group(0))
            if token_id is not None:
                output.append(token_id)
            cursor = end

        if cursor < len(text):
            output.extend(self._encode_plain_text(text[cursor:]))

        return output

    def decode(self, tokens: Sequence[int]) -> str:
        if tokens is None:
            return ""

        output = bytearray()

        for token in tokens:
            token_id = int(token)
            special = self._special_by_id.get(token_id)

            if special is not None:
                output.extend(special.encode("utf-8"))
                continue

            token_bytes = self.vocab.get(token_id)
            if token_bytes is None:
                raise ValueError(
                    f"Unknown token ID {token_id}. "
                    f"Tokenizer vocabulary size is {self.vocab_size}."
                )

            output.extend(token_bytes)

        return output.decode("utf-8", errors="replace")

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "format": TOKENIZER_FORMAT,
            "type": TOKENIZER_TYPE,
            "base_vocab_size": self.BASE_VOCAB_SIZE,
            "bpe_vocab_size": self.bpe_vocab_size,
            "vocab_size": self.vocab_size,
            "special_tokens": dict(self.special_tokens),
            "merges": [[int(left), int(right)] for left, right in self.merges],
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        print(f"Tokenizer saved to: {path}")
        print(f"Total vocabulary: {self.vocab_size}")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BPETokenizer":
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Tokenizer path is not a file: {path}")

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Tokenizer JSON is malformed: {path}\nJSON error: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ValueError("Tokenizer JSON root must be an object.")

        tokenizer_format = (
            data.get("format")
            or data.get("tokenizer_format")
            or data.get("type")
            or "Unknown"
        )

        raw_specials = data.get("special_tokens")
        if raw_specials is None:
            raw_specials = data.get("special_token_ids")

        if raw_specials is None:
            special_tokens = dict(cls.SPECIAL_TOKENS)
        elif isinstance(raw_specials, dict):
            special_tokens = {
                str(name): int(token_id)
                for name, token_id in raw_specials.items()
            }
        else:
            raise ValueError("Tokenizer special_tokens must be a JSON object.")

        bpe_vocab_size = data.get("bpe_vocab_size")

        if bpe_vocab_size is None:
            for key in ("base_bpe_vocab_size", "merge_vocab_size", "bpe_size"):
                if data.get(key) is not None:
                    bpe_vocab_size = data[key]
                    break

        if bpe_vocab_size is None:
            stored_size = data.get("vocab_size", data.get("total_vocab_size"))

            if stored_size is None:
                bpe_vocab_size = (
                    min(special_tokens.values())
                    if special_tokens
                    else DEFAULT_BPE_VOCAB_SIZE
                )
            else:
                stored_size = int(stored_size)
                highest_special = max(special_tokens.values(), default=-1)
                lowest_special = min(special_tokens.values(), default=stored_size)

                bpe_vocab_size = (
                    lowest_special
                    if highest_special < stored_size
                    else stored_size
                )

        try:
            bpe_vocab_size = int(bpe_vocab_size)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid BPE vocabulary size: {bpe_vocab_size!r}"
            ) from exc

        if bpe_vocab_size < cls.BASE_VOCAB_SIZE:
            raise ValueError(
                f"BPE vocabulary size must be at least {cls.BASE_VOCAB_SIZE}, "
                f"got {bpe_vocab_size}."
            )

        tokenizer = cls(
            vocab_size=bpe_vocab_size,
            special_tokens=special_tokens,
        )

        raw_merges = (
            data.get("merges")
            or data.get("bpe_merges")
            or data.get("merge_rules")
            or []
        )

        if not isinstance(raw_merges, list):
            raise ValueError("Tokenizer merges must be a JSON list.")

        tokenizer.merges = []
        tokenizer.merge_ranks = {}
        tokenizer.bpe_ranks = tokenizer.merge_ranks
        tokenizer.vocab = {}
        tokenizer.inverse_vocab = {}

        for token_id in range(tokenizer.BASE_VOCAB_SIZE):
            token_bytes = bytes([token_id])
            tokenizer.vocab[token_id] = token_bytes
            tokenizer.inverse_vocab[token_bytes] = token_id

        for index, pair in enumerate(raw_merges):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Invalid merge #{index}: expected two token IDs.")

            left, right = int(pair[0]), int(pair[1])
            new_id = tokenizer.BASE_VOCAB_SIZE + index

            if new_id >= tokenizer.bpe_vocab_size:
                break
            if left not in tokenizer.vocab:
                raise ValueError(f"Invalid merge #{index}: left token {left} does not exist.")
            if right not in tokenizer.vocab:
                raise ValueError(f"Invalid merge #{index}: right token {right} does not exist.")

            merged = tokenizer.vocab[left] + tokenizer.vocab[right]
            tokenizer.vocab[new_id] = merged
            tokenizer.inverse_vocab[merged] = new_id
            tokenizer.merges.append((left, right))
            tokenizer.merge_ranks[(left, right)] = new_id

        tokenizer._refresh_special_ids()

        for name, token_id in tokenizer.special_tokens.items():
            if token_id < tokenizer.bpe_vocab_size:
                raise ValueError(
                    f"Special token {name!r} has ID {token_id}, overlapping "
                    f"the BPE vocabulary."
                )

        print(f"Loaded tokenizer: {path}")
        print(f"Tokenizer format: {tokenizer_format}")
        print(f"BPE vocabulary: {tokenizer.bpe_vocab_size}")
        print(f"Special tokens: {len(tokenizer.special_tokens)}")
        print(f"Total vocabulary: {tokenizer.vocab_size}")

        if tokenizer.vocab_size == EXPECTED_TOTAL_VOCAB_SIZE:
            print(f"V13 vocabulary check: PASS ({EXPECTED_TOTAL_VOCAB_SIZE} tokens)")
        else:
            print(
                f"WARNING: Expected {EXPECTED_TOTAL_VOCAB_SIZE} total tokens, "
                f"got {tokenizer.vocab_size}."
            )

        expected_ids = {
            "<|user|>": 4096,
            "<|assistant|>": 4097,
            "<|end|>": 4098,
        }

        if all(tokenizer.special_tokens.get(k) == v for k, v in expected_ids.items()):
            print("V13 special-token check: PASS")
        else:
            print("WARNING: Special-token IDs differ from the expected V13 layout.")

        return tokenizer

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def get_bpe_vocab_size(self) -> int:
        return self.bpe_vocab_size

    def token_to_id(self, token: str) -> int | None:
        return self.special_tokens.get(token)

    def id_to_token(self, token_id: int) -> str | bytes:
        token_id = int(token_id)
        special = self._special_by_id.get(token_id)
        if special is not None:
            return special

        value = self.vocab.get(token_id)
        if value is None:
            raise ValueError(f"Unknown token ID {token_id}.")
        return value

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            "BPETokenizer("
            f"bpe_vocab_size={self.bpe_vocab_size}, "
            f"vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, "
            f"special_tokens={len(self.special_tokens)})"
        )


def _self_test() -> None:
    print("=" * 70)
    print("ORANGEGLASSES TOKENIZER SELF-TEST")
    print("=" * 70)

    tokenizer = BPETokenizer(vocab_size=4096)

    assert tokenizer.bpe_vocab_size == 4096
    assert tokenizer.vocab_size == 4099
    assert tokenizer.user_token_id == 4096
    assert tokenizer.assistant_token_id == 4097
    assert tokenizer.end_token_id == 4098
    print("PASS: vocabulary and special-token IDs")

    text = (
        "<|user|>Hello! How are you?<|end|>"
        "<|assistant|>I'm doing great.<|end|>"
    )
    assert tokenizer.decode(tokenizer.encode(text)) == text
    print("PASS: special-token round trip")

    unicode_text = "Hello 世界! OrangeGlasses 🟧 é ñ ü"
    assert tokenizer.decode(tokenizer.encode(unicode_text)) == unicode_text
    print("PASS: UTF-8 round trip")

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
    print("PASS: empty input")

    tokenizer.merges = [(97, 98), (256, 256)]
    tokenizer.merge_ranks = {(97, 98): 256, (256, 256): 257}
    tokenizer.bpe_ranks = tokenizer.merge_ranks
    tokenizer._merge_lookup = tokenizer.merge_ranks

    sample = [97, 98, 97, 98]
    assert tokenizer._apply_merges(sample) == [257]
    assert tokenizer._apply_merges(sample) == tokenizer._apply_merges_reference(sample)
    print("PASS: BPE merge behavior")

    print()
    print("ALL TOKENIZER TESTS PASSED.")
    print("=" * 70)


if __name__ == "__main__":
    _self_test()
