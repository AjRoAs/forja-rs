"""Fixtures of crates/forja-data/tests/sources.rs, written by other libraries: Pillow (images),
Python's wave, sqlite3 and tarfile, msgpack and PyArrow.

    uv venv V && uv pip install --python V pillow pyarrow msgpack
    V/bin/python scripts/gen_data_fixtures.py
"""

import io
import json
import shutil
import sqlite3
import struct
import tarfile
import wave
from pathlib import Path

import msgpack
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "crates/forja-data/tests/data"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
expected = {}


def images():
    out = {}
    w, h = 5, 3
    for name, mode in [("cat/a.png", "RGB"), ("dog/b.bmp", "RGB"), ("dog/c.jpg", "RGB"),
                       ("dog/deeper/dog/d.png", "L"), ("cat/e.PNG", "RGBA"), ("cat/f.png", "I;16")]:
        path = OUT / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new(mode, (w, h))
        for y in range(h):
            for x in range(w):
                v = (x * 40 + y * 7 + len(name)) % 256
                img.putpixel((x, y), {"RGB": (v, 255 - v, x), "RGBA": (v, 1, 2, 250), "L": v, "I;16": v * 257}[mode])
        img.save(path, format={"png": "PNG", "bmp": "BMP", "jpg": "JPEG"}[name.rsplit(".")[-1].lower()])
        back = Image.open(path)
        data = list(back.getdata())
        flat = [c for p in data for c in (p if isinstance(p, tuple) else (p,))]
        out[name] = {"pixels": flat, "lossy": name.endswith("jpg")}
    (OUT / "images/cat/notes.txt").write_text("not an image")
    mask = Image.new("RGB", (w, h))
    for i in range(w * h):
        mask.putpixel((i % w, i // w), (i % 3, 9, 9))
    mask.save(OUT / "mask.png")
    out["mask"] = [i % 3 for i in range(w * h)]
    coco = {"images": [{"id": 7, "file_name": "a.png"}, {"id": 8, "file_name": "e.PNG"}],
            "annotations": [{"image_id": 7, "category_id": 3, "bbox": [1, 2, 3.5, 4]},
                            {"image_id": 7, "category_id": 1, "bbox": [0, 0, 1, 1]}],
            "categories": [{"id": 1, "name": "one"}, {"id": 3, "name": "three"}]}
    (OUT / "coco.json").write_text(json.dumps(coco))
    coco["images"][0]["file_name"] = "../dog/b.bmp"
    (OUT / "coco_escape.json").write_text(json.dumps(coco))
    expected["images"] = out


def audio():
    out = {}
    for name, width, channels, values in [
        ("yes/a.wav", 2, 1, [0, 1, -1, 32767, -32768, 1234]),
        ("yes/b.wav", 1, 2, [0, 64, -128, 127]),
        ("no/c.wav", 3, 1, [0, 1, -8388608, 8388607]),
    ]:
        path = OUT / "audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as f:
            f.setnchannels(channels)
            f.setsampwidth(width)
            f.setframerate(16000)
            # 8-bit WAV is unsigned.
            raw = b"".join(bytes([v + 128]) if width == 1 else v.to_bytes(width, "little", signed=True) for v in values)
            f.writeframes(raw)
        out[name] = {"samples": [v / (1 << (8 * width - 1)) for v in values], "channels": channels}
    expected["audio"] = out


def texts():
    text = "año 中文 déjà"
    encodings = {"utf8": text.encode(), "bom8": b"\xef\xbb\xbf" + text.encode(),
                 "bom16le": b"\xff\xfe" + text.encode("utf-16-le"), "bom16be": b"\xfe\xff" + text.encode("utf-16-be"),
                 "gb": text.encode("gb18030")}
    for name, raw in encodings.items():
        path = OUT / "text" / ("b" if name.startswith("bom") else "a") / f"{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    expected["text"] = text


def tables():
    rows = [{"name": "uno", "count": 1, "ratio": 0.5, "flag": True, "code": "007", "note": None},
            {"name": "dos, \"2\"", "count": -2, "ratio": 2.0, "flag": False, "code": "010", "note": "x"}]
    lines = ["name,count,ratio,flag,code,note", "uno,1,0.5,true,007,", '"dos, ""2""",-2,2,false,010,x']
    (OUT / "table.csv").write_text("\n".join(lines) + "\n")
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    expected["rows"] = rows

    db = sqlite3.connect(OUT / "python.db")
    db.execute("create table train (row_id integer primary key, name text, count integer, ratio real, "
               "flag boolean, data blob, note text)")
    db.execute("create table packed (row_id integer primary key autoincrement not null, item blob not null)")
    db.execute('create table "od""d name" (row_id integer primary key, name text)')
    db.execute('insert into "od""d name" values (1, \'quoted\')')
    for i, r in enumerate(rows, 1):
        db.execute("insert into train values (?,?,?,?,?,?,?)",
                   (i, r["name"], r["count"], r["ratio"], r["flag"], bytes([i, 0, 255]), r["note"]))
        # Burn's writer: the item as a MessagePack array of its fields.
        db.execute("insert into packed (item) values (?)",
                   (msgpack.packb([r["name"], r["count"], r["ratio"], r["flag"], bytes([i, 0, 255]), r["note"]]),))
    db.commit()
    db.close()

    image = pa.StructArray.from_arrays(
        [pa.array([b"\x01\x02", b"", None], pa.binary()), pa.array(["a", None, "c"])], ["bytes", "path"])
    table = pa.table({
        "label": pa.array([3, 1, 4], pa.int64()),
        "image": image,
        "score": pa.array([1.5, None, -2.0], pa.float32()),
        "ok": pa.array([True, False, True]),
        "tags": pa.array([["x", "y"], [], ["z"]]),
        "small": pa.array([200, 0, 7], pa.uint8()),
    })
    # Several row groups, and the codecs of Hub files and of pyarrow's default.
    pq.write_table(table.slice(0, 2), OUT / "a.parquet", compression="snappy", row_group_size=1)
    pq.write_table(table.slice(2), OUT / "b.parquet", compression="gzip")
    pq.write_table(table, OUT / "all.parquet", compression="brotli")
    pq.write_table(table, OUT / "lz4.parquet", compression="lz4")
    expected["parquet"] = [
        {"label": 3, "image_bytes": [1, 2], "image_path": "a", "score": 1.5, "ok": True, "tags": ["x", "y"], "small": 200},
        {"label": 1, "image_bytes": [], "image_path": None, "score": None, "ok": False, "tags": [], "small": 0},
        {"label": 4, "image_bytes": None, "image_path": "c", "score": -2.0, "ok": True, "tags": ["z"], "small": 7},
    ]


def add(tar, name, data=b"", kind=tarfile.REGTYPE, link=""):
    info = tarfile.TarInfo(name)
    info.size, info.type, info.linkname = len(data), kind, link
    tar.addfile(info, io.BytesIO(data))


def archives():
    long = "d/" + "n" * 150 + "/" + "f" * 120 + ".bin"
    files = {"d/a.txt": b"alpha", "d/b/empty": b"", "d/c.bin": bytes(range(256)) * 5, long: b"long name"}
    for name, fmt in [("gnu", tarfile.GNU_FORMAT), ("pax", tarfile.PAX_FORMAT), ("ustar", tarfile.USTAR_FORMAT)]:
        with tarfile.open(OUT / f"{name}.tar.gz", "w:gz", format=fmt) as tar:
            add(tar, "d", kind=tarfile.DIRTYPE)
            for path, data in files.items():
                # ustar holds at most 100 bytes after a slash.
                if fmt != tarfile.USTAR_FORMAT or path != long:
                    add(tar, path, data)
            if fmt == tarfile.USTAR_FORMAT:
                add(tar, "d/" + "p" * 90 + "/" + "q" * 90, b"prefixed")
    for name, entry, kind, link in [
        ("dotdot", "d/../../evil", tarfile.REGTYPE, ""),
        ("absolute", "/tmp/evil", tarfile.REGTYPE, ""),
        ("symlink", "d/link", tarfile.SYMTYPE, "/etc"),
        ("hardlink", "d/link", tarfile.LNKTYPE, "../x"),
        ("backslash", "d\\..\\..\\evil", tarfile.REGTYPE, ""),
        ("longdotdot", "../" + "e" * 200, tarfile.REGTYPE, ""),
    ]:
        with tarfile.open(OUT / f"bad_{name}.tar.gz", "w:gz", format=tarfile.GNU_FORMAT) as tar:
            add(tar, entry, b"x" if kind == tarfile.REGTYPE else b"", kind, link)


images()
audio()
texts()
tables()
archives()
(OUT / "expected.json").write_text(json.dumps(expected, ensure_ascii=False))
print(sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()), "bytes in", OUT)
