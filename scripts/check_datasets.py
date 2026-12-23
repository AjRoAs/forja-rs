"""Reference digests for crates/forja-data/examples/check_datasets.rs, from sources other than
the ones forja downloads: the Hugging Face publications of MNIST, CIFAR and AG News (read with
PyArrow and Pillow) and Python's `wave` on Speech Commands.

    V/bin/python scripts/check_datasets.py [--speech DIR]   # V has pyarrow, pillow

`--speech` is the unpacked speech_commands_v0.02 folder.
"""

import argparse
import csv
import hashlib
import io
import urllib.request
import wave
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

HUB = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}/{}/0000.parquet"


def table(name, config, split):
    with urllib.request.urlopen(HUB.format(name, config, split)) as r:
        return pq.read_table(io.BytesIO(r.read())).to_pylist()


def report(name, items):
    h, n = hashlib.sha256(), 0
    for item in items:
        h.update(item)
        n += 1
    print(name, n, h.hexdigest())


def pixels(cell):
    return Image.open(io.BytesIO(cell["bytes"]))


def planes(img):
    return b"".join(band.tobytes() for band in img.convert("RGB").split())


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--speech", type=Path)
    speech = args.parse_args().speech
    for split in ["train", "test"]:
        rows = table("ylecun/mnist", "mnist", split)
        report(f"mnist-{split}", (bytes([r["label"]]) + pixels(r["image"]).tobytes() for r in rows))
    for split in ["train", "test"]:
        rows = table("uoft-cs/cifar10", "plain_text", split)
        report(f"cifar10-{split}", (bytes([r["label"]]) + planes(pixels(r["img"])) for r in rows))
    for split in ["train", "test"]:
        rows = table("uoft-cs/cifar100", "cifar100", split)
        report(f"cifar100-{split}",
               (bytes([r["fine_label"], r["coarse_label"]]) + planes(pixels(r["img"])) for r in rows))
    # The Hub's AG News has title and text joined; compare it with the CSV's two columns.
    for split in ["train", "test"]:
        rows = table("fancyzhx/ag_news", "default", split)
        report(f"ag_news-{split}-joined", (f"{r['label']}\x1f{r['text']}\x1e".encode() for r in rows))
    if speech:
        words = ("yes no up down left right on off stop go zero one two three four five six seven eight nine "
                 "bed bird cat dog happy house marvin sheila tree wow backward forward follow learn visual").split()
        listed = {s: set((speech / f"{n}_list.txt").read_text().split()) for s, n in
                  [("validation", "validation"), ("test", "testing")]}
        files = sorted((f"{w}/{f.name}", i) for i, w in enumerate(words) for f in (speech / w).glob("*.wav"))
        for split in ["train", "test", "validation"]:
            def items():
                for key, label in files:
                    where = next((s for s in listed if key in listed[s]), "train")
                    if where == split:
                        with wave.open(str(speech / key)) as w:
                            yield bytes([label]) + w.readframes(w.getnframes())
            report(f"speech-{split}", items())


if __name__ == "__main__":
    main()
