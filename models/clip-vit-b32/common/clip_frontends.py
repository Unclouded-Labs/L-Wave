"""Raw ViT-B/32 image and text adapters for the published input contract."""

# @locus component: extraction.neural_decompilation

from functools import lru_cache
import gzip
import html
from itertools import islice

import ftfy
import numpy as np
from PIL import Image
import regex


IMAGE_SIZE = 224
CONTEXT = 77
MARKERS = ("<|startoftext|>", "<|endoftext|>")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]


def preprocess(image):
    """Resize and center-crop a PIL image, then return normalized CHW pixels."""
    if not isinstance(image, Image.Image):
        raise TypeError("expected a PIL image")
    width, height = image.size
    short, long = sorted((width, height))
    scaled_long = int(IMAGE_SIZE * long / short)
    target = (IMAGE_SIZE, scaled_long) if width <= height else (scaled_long, IMAGE_SIZE)
    if target != image.size:
        image = image.resize(target, resample=Image.Resampling.BICUBIC)
    left = round((target[0] - IMAGE_SIZE) / 2)
    top = round((target[1] - IMAGE_SIZE) / 2)
    box = (left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)
    pixels = np.ascontiguousarray(np.asarray(image.crop(box).convert("RGB")).transpose(2, 0, 1),
                                  dtype=np.float32)
    pixels /= np.float32(255)
    pixels -= MEAN
    pixels /= STD
    return pixels


class Tokenizer:
    """Apply the published CLIP byte vocabulary and ranked BPE merges."""

    def __init__(self, path):
        direct = [byte for start, end in ((33, 126), (161, 172), (174, 255))
                  for byte in range(start, end + 1)]
        escaped = sorted(set(range(256)).difference(direct))
        self.bytes = dict(zip(direct + escaped, map(chr, direct + list(range(256, 256 + len(escaped)))),
                              strict=True))
        with gzip.open(path, "rt", encoding="utf-8") as file:
            merges = [tuple(line.split()) for line in islice(file, 1, 48895)]
        singles = list(self.bytes.values())
        vocabulary = singles + [symbol + "</w>" for symbol in singles]
        vocabulary.extend("".join(pair) for pair in merges)
        vocabulary.extend(MARKERS)
        self.ids = {symbol: index for index, symbol in enumerate(vocabulary)}
        self.rank = {pair: index for index, pair in enumerate(merges)}
        self.pattern = regex.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            regex.IGNORECASE,
        )
        self.merge = lru_cache(maxsize=16384)(self._merge)

    def _merge(self, token):
        if token in MARKERS:
            return (token,)
        symbols = [*token[:-1], token[-1] + "</w>"]
        while len(symbols) > 1:
            adjacent = zip(symbols, symbols[1:])
            best = min((pair for pair in adjacent if pair in self.rank),
                       key=self.rank.__getitem__, default=None)
            if best is None:
                break
            merged = []
            index = 0
            while index < len(symbols):
                if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == best:
                    merged.append(symbols[index] + symbols[index + 1])
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            symbols = merged
        return symbols

    def tokenize(self, texts):
        """Encode one string or a batch, including CLIP's padding and overflow rule."""
        if isinstance(texts, str):
            texts = [texts]
        all_rows = np.zeros((len(texts), CONTEXT), dtype=np.int32)
        for index, text in enumerate(texts):
            cleaned = html.unescape(html.unescape(ftfy.fix_text(text))).strip()
            cleaned = regex.sub(r"\s+", " ", cleaned).strip().lower()
            ids = [self.ids[MARKERS[0]]]
            for word in self.pattern.findall(cleaned):
                expressed = "".join(self.bytes[byte] for byte in word.encode("utf-8"))
                ids.extend(self.ids[symbol] for symbol in self.merge(expressed))
            ids.append(self.ids[MARKERS[1]])
            if len(ids) > CONTEXT:
                raise RuntimeError(f"Input {text} is too long for context length {CONTEXT}")
            all_rows[index, :len(ids)] = ids
        return all_rows
