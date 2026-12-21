"""Compare archive sizes and wall times, verifying every decoded file."""

import argparse
import filecmp
import itertools
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
ATG = ROOT / "atg"
PROBE = ROOT / "probe"
DISTANCE = ROOT / "distance"
SPARSE = ROOT / "sparse"
SPARSE_RULES = ("full", "random", "top", "distance", "conditional")
CODECS = [
    ("orient", [ATG, "c", "--orient"], [ATG, "d"]),
    ("blend", [ATG, "c", "--blend"], [ATG, "d"]),
    ("weighted", [ATG, "c", "--weighted"], [ATG, "d"]),
    ("static", [ATG, "c", "--weighted-fixed"], [ATG, "d"]),
    ("ATG11", [ATG, "c", "--v11"], [ATG, "d"]),
    ("ATG10", [ATG, "c", "--v10"], [ATG, "d"]),
    ("single", [ATG, "c", "--single"], [ATG, "d"]),
    ("ATG9", [ATG, "c", "--v9"], [ATG, "d"]),
    ("ATG8", [ATG, "c", "--v8"], [ATG, "d"]),
    ("indep", [ATG, "c", "--independent"], [ATG, "d"]),
    ("calib", [ATG, "c", "--calibrate"], [ATG, "d"]),
    ("ATG7", [ATG, "c", "--v7"], [ATG, "d"]),
    ("fixed", [ATG, "c", "--fixed"], [ATG, "d"]),
    ("small", [ATG, "c", "--small"], [ATG, "d"]),
    ("mixer", [ATG, "c", "--small", "--fixed"], [ATG, "d"]),
    ("ATG6", [ATG, "c", "--v6"], [ATG, "d"]),
    ("frozen", [ATG, "c", "--no-merge"], [ATG, "d"]),
    ("stats", [ATG, "c", "--stats-only"], [ATG, "d"]),
    ("ATG5", [ATG, "c", "--v5"], [ATG, "d"]),
    ("votes", [ATG, "c", "--votes"], [ATG, "d"]),
    ("factor", [ATG, "c", "--factor"], [ATG, "d"]),
    ("ATG3", [ATG, "c", "--v3"], [ATG, "d"]),
    ("ATG2", [ATG, "c", "--v2"], [ATG, "d"]),
    ("ATG1", [ATG, "c", "--legacy"], [ATG, "d"]),
    ("plain", [ATG, "c", "--plain"], [ATG, "d"]),
    ("xz -6", ["xz", "-6", "-T1", "-c"], ["xz", "-dc"]),
]


def low_rank_grid(width, height, rank):
    """Sum random binary outer products independently on all eight planes."""
    rng = random.Random(425)
    rows = [rng.randbytes(height) for _ in range(rank)]
    cols = [rng.randbytes(width) for _ in range(rank)]
    data = bytearray(width * height)
    for row, col in zip(rows, cols):
        for i, a in enumerate(row):
            for j, b in enumerate(col):
                data[i * width + j] ^= a & b
    return data


def examples(folder):
    rng = random.Random(123)
    row = [rng.randrange(16) for _ in range(256)]
    grid = bytes((rng.randrange(16) << 4) | row[i % 256] for i in range(65536))
    high = bytes((x >> 4) | ((x & 15) << 4) for x in grid)
    repeated = rng.randbytes(1024) * 64
    noise = rng.randbytes(65536)
    rows, columns = rng.randbytes(251), rng.randbytes(256)
    records = b"".join(f"record {i} has value {rng.randrange(100)}\n".encode()
                       for i in range(3000))
    factors = low_rank_grid(257, 251, 6)
    noisy = factors.copy()
    rng = random.Random(515)
    for pos in rng.sample(range(len(noisy)), 1000):
        noisy[pos] ^= 1 << rng.randrange(8)
    yield ROOT / "atg.cpp"
    for name, data in [
        ("records", records),
        ("shared-low-bits", grid),
        ("shared-high-bits", high),
        ("xor-grid", bytes(a ^ b for a in rows for b in columns)),
        ("add-grid", bytes((a + b) & 255 for a in rows for b in columns)),
        ("rank-6", factors),
        ("rank-6-noisy", noisy),
        ("repeated", repeated),
        ("random", noise),
    ]:
        path = folder / name
        path.write_bytes(data)
        yield path


def recall_examples(folder):
    """Use 256 KiB blocks so each example exercises multiple blocks."""
    rng = random.Random(4807)
    source, gap = rng.randbytes(262144), rng.randbytes(262144)
    edited = bytearray(source)
    for i in range(110, len(edited), 157):
        edited[i] ^= 128
    for name, tail in [("exact", source), ("edited", b"prefix" + edited),
                       ("unrelated", rng.randbytes(len(source)))]:
        path = folder / name
        path.write_bytes(source + gap + tail)
        yield path

    # Mix recall with freshly generated records, so the phrase predictor
    # has work to do both before and after the patched copies.
    records = bytearray()
    while len(records) < 2 * len(source):
        status = rng.choice(("pending", "ok", "ok", "expired"))
        records.extend(f"request {rng.randrange(4000)} status={status} size={rng.randrange(8192)}\n".encode())
    path = folder / "mixed"
    path.write_bytes(source + records[:len(source)] + edited[:len(source)//2] + records[len(source):])
    yield path


def probe_examples(folder):
    """Local structure, plus a second tile hidden by cumulative addition."""
    rng = random.Random(101)
    tile = low_rank_grid(64, 64, 6)
    cumulative = bytes(x % 256 for x in itertools.accumulate(tile))
    for name, data in [
        ("rank-6", tile),
        ("hidden-rank-6", cumulative),
        ("mixed-rank", rng.randbytes(4096) + tile + cumulative + rng.randbytes(4096)),
        ("noise", rng.randbytes(4096)),
    ]:
        path = folder / name
        path.write_bytes(data)
        yield path


def probe_sizes(data):
    """Read the diagnostic's key/value rows, including its header."""
    rows = [line.split() for line in data.splitlines()]
    return {row[0]: dict(zip(row[::2], map(int, row[1::2]))) for row in rows}


def probe_files(files, tile_size):
    columns = ("ATG11", "direct", "errors", "delta", "planes", "combined", "bypass",
               "tiles", "used", "factored", "metadata")
    print(" ".join(f"{name:>9}" for name in columns), "file")
    totals = [0] * len(columns)
    for path in files:
        with path.open("rb") as stream:
            output = subprocess.check_output([PROBE, str(tile_size)], stdin=stream, text=True)
        rows = probe_sizes(output)
        header, best = rows["input"], rows["combined"]
        sizes = [header["ATG11"]] + [rows[name][name] for name in columns[1:7]]
        values = sizes + [header["tiles"], best["used"], best["factored"], best["metadata"]]
        print(" ".join(f"{n:9}" for n in values), path.name, flush=True)
        totals = [a + b for a, b in zip(totals, values)]
    print(" ".join(f"{n:9}" for n in totals), "total")


def distance_results(output):
    """Ideal bit costs and counts from the ATG11 decoder diagnostics."""
    rows = [line.split() for line in output.splitlines()]
    return {row[0]: dict(zip(row[::2], map(float, row[1::2]))) for row in rows}


def distance_files(files, window, folder):
    rules = ("top", "disagree", "distance", "tree", "joint")
    totals = {}
    better = dict.fromkeys(rules, 0)
    tested = 0
    packed, restored = folder / "archive", folder / "decoded"
    print("Ideal bits on future literal bits (lower is better)")
    print(f"{'scored':>10} {'ATG11':>12}", *(f"{rule:>12}" for rule in rules), "file")
    for source in files:
        timed([ATG, "c", "--v11"], source, packed)
        timed([ATG, "d"], packed, restored)
        filecmp.clear_cache()
        if not filecmp.cmp(source, restored, shallow=False):
            raise SystemExit(f"ATG11 failed to reproduce {source}")
        with packed.open("rb") as stream:
            output = subprocess.check_output([DISTANCE, str(window)], stdin=stream, text=True)
        rows = distance_results(output)
        header = rows["seen"]
        tested += header["scored"] > 0
        for name, row in rows.items():
            total = totals.setdefault(name, {})
            for key, value in row.items():
                total[key] = total.get(key, 0) + value
        for rule in rules:
            better[rule] += rows[rule][rule] < rows["top"]["top"]
        print(f"{header['scored']:10.0f} {header['mixer']:12.1f}",
              *(f"{rows[r][r]:12.1f}" for r in rules), source.name, flush=True)
    h = totals["seen"]
    print(f"{tested} files scored, {h['scored']:.0f} bits in {h['rounds']:.0f} bit-plane windows")
    print(f"ATG11 alone {h['mixer']:.1f} bits, ATG11 mixed with fair coin {h['coin']:.1f} bits")
    print("rule         pair bits   with ATG11    changed       wins     losses  files beating top")
    for rule in rules:
        r = totals[rule]
        print(f"{rule:9} {r[rule]:12.1f} {r['mixture']:12.1f} {r['changed']:10.0f}"
              f" {r['wins']:10.0f} {r['losses']:10.0f} {better[rule]:9}")


def sparse_files(files, folder, profile):
    """Replay once per file, optionally cross-check genuinely sparse runs."""
    packed, restored = folder / "archive", folder / "decoded"
    totals = {}
    elapsed = dict.fromkeys(SPARSE_RULES, 0.)
    enc_ms = dec_ms = 0.
    print("Ideal literal bits including exploration. Each bank is mixed with ATG11.")
    columns = ("ATG11", "coin", *SPARSE_RULES)
    print(*(f"{name:>12}" for name in columns), "file")
    for i, source in enumerate(files):
        enc_ms += timed([ATG, "c", "--v11"], source, packed)
        dec_ms += timed([ATG, "d"], packed, restored)
        filecmp.clear_cache()
        if not filecmp.cmp(source, restored, shallow=False):
            raise SystemExit(f"ATG11 failed to reproduce {source}")
        with packed.open("rb") as stream:
            rows = distance_results(subprocess.check_output([SPARSE], stdin=stream, text=True))
        header = rows["literals"]
        for name, row in rows.items():
            total = totals.setdefault(name, {})
            for key, value in row.items():
                total[key] = total.get(key, 0) + value
        print(*(f"{rows['ATG11'][c] if c in rows['ATG11'] else rows[c][c]:12.1f}"
                for c in columns), source.name, flush=True)
        if profile:
            start = i % len(SPARSE_RULES)
            for rule in SPARSE_RULES[start:] + SPARSE_RULES[:start]:
                with packed.open("rb") as stream:
                    t = time.perf_counter()
                    output = subprocess.check_output([SPARSE, rule], stdin=stream, text=True)
                    elapsed[rule] += time.perf_counter() - t
                single = distance_results(output)
                count = header["evaluations"] - (0 if rule == "full" else 248 * header["tested"])
                if (single[rule] != rows[rule] or single["ATG11"] != rows["ATG11"]
                        or single["literals"]["evaluations"] != count):
                    raise SystemExit(f"{source} {rule} disagrees with replay")
    h, ref = totals["literals"], totals["ATG11"]
    print(f"{h['literals']:.0f} literals, {h['tested']:.0f} after exploration, {h['rounds']:.0f} selections")
    print(f"ATG11 {ref['ATG11']:.1f} bits, with fair coin {ref['coin']:.1f} bits")
    gain = ref["ATG11"] - totals["full"]["full"]
    print("rule           bank bits    with ATG11    retained    evaluations" +
          ("   decode s" if profile else ""))
    for rule in SPARSE_RULES:
        r = totals[rule]
        retained = f"{(ref['ATG11'] - r[rule]) / gain:.2%}" if gain > 0 else "n/a"
        count = h["evaluations"] - (0 if rule == "full" else 248 * h["tested"])
        print(f"{rule:12} {r['alone']:12.1f} {r[rule]:13.1f} {retained:>11} {count:14.0f}" +
              (f" {elapsed[rule]:10.3f}" if profile else ""))
    if profile:
        print(f"Ordinary ATG11 encode {enc_ms / 1000:.3f} s, decode {dec_ms / 1000:.3f} s")


def factor_usage(path):
    """Count selected factor blocks after a successful round trip."""
    used = total = 0
    with path.open("rb") as stream:
        stream.seek(4)
        while int.from_bytes(stream.read(4), "little"):
            size, layout, _ = struct.unpack("<3I", stream.read(12))
            total += 1
            used += bool(layout & (1 << 30))
            stream.seek(size, 1)
    return f"{used}/{total}"


def timed(command, source, target):
    with source.open("rb") as src, target.open("wb") as dst:
        start = time.perf_counter()
        subprocess.run(command, stdin=src, stdout=dst, check=True)
        return 1000 * (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sparse", action="store_true",
                       help="replay eight-of-256 predictor selections on ATG11 literals")
    group.add_argument("--sparse-profile", action="store_true",
                       help="also time each rule separately and verify it matches replay")
    group.add_argument("--distance", type=int, choices=(256, 1024, 4096),
                       help="score predictor pairs on future windows of ATG11 literals")
    group.add_argument("--probe", type=int, choices=(1024, 4096, 16384),
                       help="price local factorization of ATG11 literals (build with make probe)")
    group.add_argument("--orientation", action="store_true",
                       help="compare ATG11 with learned placements, fixed weights and additive votes")
    group.add_argument("--phrases", action="store_true",
                       help="compare ATG11, ATG10, one level, ATG7 and xz")
    group.add_argument("--recall", action="store_true",
                       help="compare ATG11, ATG10, ATG9 and ATG7 with 256 KiB blocks against xz")
    group.add_argument("--ordinary", action="store_true",
                        help="compare ATG11 through ATG7, controls and xz on files (default: repo sources)")
    parser.add_argument("--manifest", type=Path, action="append",
                        help="read paths relative to each manifest, one per line (repeatable)")
    parser.add_argument("files", nargs="*", type=Path, help="defaults to a small built-in corpus")
    args = parser.parse_args()
    if args.manifest:
        for manifest in args.manifest:
            paths = manifest.read_text().splitlines()
            args.files.extend(manifest.parent / line for line in paths if line.strip())
        if not args.files:
            parser.error("empty input manifest")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        if args.sparse or args.sparse_profile:
            if not ATG.exists() or not SPARSE.exists():
                parser.error("build both tools with make atg sparse")
            return sparse_files(args.files or examples(folder), folder, args.sparse_profile)
        if args.distance:
            if not DISTANCE.exists() or not ATG.exists():
                parser.error("build both tools with make atg distance")
            return distance_files(args.files or examples(folder), args.distance, folder)
        if args.probe:
            if not PROBE.exists():
                parser.error("build the diagnostic with make probe")
            return probe_files(args.files or probe_examples(folder), args.probe)
        packed, restored = folder / "archive", folder / "decoded"
        codecs = CODECS
        files = args.files or examples(folder)
        if args.orientation:
            codecs = [c for c in CODECS if c[0] in ("orient", "blend", "weighted", "static", "ATG11")]
        elif args.phrases:
            codecs = [c for c in CODECS if c[0] in ("ATG11", "ATG10", "single", "ATG7", "xz -6")]
        elif args.recall:
            codecs = [(name, encoder + ["--small"], decoder)
                      for name, encoder, decoder in CODECS
                      if name in ("ATG11", "ATG10", "ATG9", "ATG7")]
            codecs.append(next(codec for codec in CODECS if codec[0] == "xz -6"))
            files = args.files or recall_examples(folder)
        elif args.ordinary:
            codecs = [c for c in CODECS if c[0] in ("ATG11", "ATG10", "ATG9", "ATG8", "indep", "calib", "ATG7", "xz -6")]
            files = args.files or [ROOT / p for p in ("atg.cpp", "README.md", "bench.py", "test.py")]
        brief = args.ordinary or args.recall or args.phrases or args.orientation
        totals = {name: 0 for name, _, _ in codecs}
        print(f"{'codec':7} {'input B':>11} {'output B':>11} {'out/in':>8} "
              f"{'enc ms':>9} {'dec ms':>9} " + ("" if brief else " factored  ") + "file")
        for source in files:
            n = source.stat().st_size
            for name, encoder, decoder in codecs:
                enc = timed(encoder, source, packed)
                dec = timed(decoder, packed, restored)
                filecmp.clear_cache()
                if not filecmp.cmp(source, restored, shallow=False):
                    raise SystemExit(f"{name} failed to reproduce {source}")
                size = packed.stat().st_size
                totals[name] += size
                ratio = f"{size / n:.2%}" if n else "n/a"
                usage = factor_usage(packed) if name == "factor" else "-"
                column = "" if brief else f"{usage:>9}  "
                print(f"{name:7} {n:11} {size:11} {ratio:>8} {enc:9.1f} {dec:9.1f} {column}"
                      f"{source if args.files else source.name}", flush=True)
        if brief:
            print("Total archive bytes  " + "  ".join(f"{k} {v:,}" for k, v in totals.items()))


if __name__ == "__main__":
    main()
