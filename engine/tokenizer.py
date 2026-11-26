from safetensors.torch import load_file
import json
from pathlib import Path
import regex

class tokenizer:
    def __init__(self):
        self.path = "./model/Qwen2.5-0.5B-Instruct"
        self.tokenizer = json.loads(Path(f"{self.path}/tokenizer.json").read_text(encoding="utf-8"))
        self.vocab = self.tokenizer["model"]["vocab"]

        self.bpe_ranks = {}

        self.eos_token_id = "<|im_end|>"

        for rank, merge in enumerate(self.tokenizer["model"]["merges"]):
            if isinstance(merge, str):
                pair = tuple(merge.split(" ", 1))
            else:
                pair = tuple(merge)

            self.bpe_ranks[pair] = rank

        self.build_byte_encoder()

    def build_byte_encoder(self):
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )

        cs = bs[:]
        n = 0

        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1

        self.byte_encoder = {
            b: chr(c) for b, c in zip(bs, cs)
        }

    def bpe(self, symbols):
        word = list(symbols)
        while len(word) > 1:
            pairs = list(zip(word, word[1:]))

            best_pair = min(
                pairs,
                key=lambda pair: self.bpe_ranks.get(pair, float("inf"))
            )

            if best_pair not in self.bpe_ranks:
                break

            new_word = []
            i = 0

            while i < len(word):
                if (
                    i < len(word) - 1
                    and (word[i], word[i + 1]) == best_pair
                ):
                    new_word.append(word[i] + word[i + 1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1

            word = new_word

        return word

    def tokenize(self, sentence):
        pattern = self.tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        pieces = regex.findall(pattern, sentence)
        result = []

        for piece in pieces:
            symbols = "".join(
                self.byte_encoder[b]
                for b in piece.encode("utf-8")
            )

            tokens = self.bpe(symbols)
            ids = [self.vocab[token] for token in tokens]

            result.extend(ids)

        return result


    def decode(self, token_ids):
        reverse_vocab = {
            token_id: token
            for token, token_id in self.vocab.items()
        }

        special_tokens = {
            item["id"]: item["content"]
            for item in self.tokenizer["added_tokens"]
        }

        tokens = []

        for token_id in token_ids:
            if token_id in special_tokens:
                tokens.append(special_tokens[token_id])
            else:
                tokens.append(reverse_vocab[token_id])

        text = "".join(tokens)

        byte_decoder = {
            char: byte
            for byte, char in self.byte_encoder.items()
        }

        result = bytearray()

        for char in text:
            if char not in byte_decoder:
                continue
            result.append(byte_decoder[char])

        return result.decode("utf-8", errors="replace")
