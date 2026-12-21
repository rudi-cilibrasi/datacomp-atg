"""End-to-end tests for the ATG stream versions."""

import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest
import zlib

import latent
from bench import (DISTANCE, PROBE, SPARSE, SPARSE_RULES, distance_results,
                   low_rank_grid, probe_examples, probe_sizes)

ATG = os.environ.get("ATG", str(Path(__file__).with_name("atg").resolve()))
BLOCK = 256 * 1024
LARGE = 4 * 1024 * 1024
GRID = 1 << 31
FACTOR = 1 << 30
VOTES = 1 << 29
RECALL = 1 << 28


def run(*args, data=b"", success=True):
    result = subprocess.run([ATG, *args], input=data, capture_output=True)
    if success:
        result.check_returncode()
    elif result.returncode != 1 or not result.stderr:
        raise AssertionError(f"expected clean failure, got {result.returncode}: {result.stderr!r}")
    return result.stdout


class LatentTests(unittest.TestCase):
    def test_blind_recovery_and_shuffled_control(self):
        data, truth, states = latent.planted()
        split = 12288
        models = latent.measure(data, split)
        winner = min(models.values(), key=lambda m: m["bytes"])
        self.assertEqual((winner["method"], winner["width"]), ("distance", 4))
        groups, correct = latent.recovery(winner, truth, states, data, split)
        self.assertEqual(groups, 4)
        self.assertGreater(correct, 4050)
        for name in ("observed", "adjacent", "contexts"):
            self.assertLess(winner["test"], models[name]["test"])
        null = latent.measure(latent.shuffled(data, split), split)
        self.assertEqual(min(null, key=lambda k: null[k]["bytes"]), "raw")

    def test_frozen_selection_and_partial_records(self):
        data, _, _ = latent.planted(rows=512)
        left = latent.measure(data + bytes(203), len(data), 4)
        right = latent.measure(data + b"\xff"*203, len(data), 4)
        self.assertEqual(left["raw"]["test"], 14+203)
        for name, m in left.items():
            self.assertEqual(m["groups"], right[name]["groups"])
            self.assertEqual(m["bytes"], right[name]["bytes"])
            if name != "raw":
                self.assertEqual(m["bytes"], 14+sum(g["bytes"] for g in m["groups"]))
                self.assertEqual(sorted(j for g in m["groups"] for j in g["cols"]),
                                 list(range(32)))

    def test_input_bounds(self):
        self.assertEqual(latent.measure(b"", 0)["raw"]["bytes"], 14)
        for width, split, data in [(3, 0, b""), (1, 2, b"x"), (1, 0, bytes(65537))]:
            p = subprocess.run([latent.LATENT, str(width), str(split)],
                               input=data, capture_output=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertTrue(p.stderr)

    def test_word_evaluation(self):
        data = (bytes(4) + b"\xff"*4)*512
        paths = [Path("a"), Path("b")]*512
        labels = [0, 1]*512
        split = 3072
        models = latent.measure(data, split, 4)
        # Use a known group to check state naming independently of model selection.
        group = dict(k=2, cols=[0, 1, 2], params=[127, 255, 255, 255, 127, 0, 0, 0])
        score = latent.score_source({"groups": [group]}, labels, data, split,
                                    list(range(32)), paths)
        self.assertEqual(score["correct"], 256)
        self.assertEqual(score["held_out_files"], [{"b": 128}, {"a": 128}])
        self.assertEqual(score["means"], 256)
        self.assertEqual(score["single"], 256)
        self.assertLess(models["observed"]["test"], models["independent"]["test"])

    def test_hidden_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Held-out words must stay out of the vocabulary.
            for i in range(8):
                terms = [b"word" + bytes([97+i, 97+j]) for j in range(16)]
                Path(tmp, f"{i//4}-{i}").write_bytes(b" ".join(terms*8))
            patterns = [str(Path(tmp, f"{i}-*")) for i in range(2)]
            Path(tmp, "0-link").symlink_to(Path(tmp, "0-0"))
            (data, split, vocab), labels, paths = latent.contrast(patterns, 51)
            cut = split//4
            self.assertEqual((cut, len(labels)-cut), (12, 4))
            self.assertTrue(set(paths[:cut]).isdisjoint(paths[cut:]))
            self.assertEqual(data[split:], bytes(16))
            self.assertEqual(len(vocab), 32)
            with self.assertRaises(ValueError):
                latent.contrast(patterns*2, 51)


class SparseTests(unittest.TestCase):
    def measure(self, archive, *options):
        command = [os.environ.get("SPARSE", SPARSE), *options]
        return distance_results(subprocess.check_output(command, input=archive).decode())

    def test_sparse_replay(self):
        rng = random.Random(51)
        archive = run("c", "--v11", data=bytes(rng.randrange(32) for _ in range(8501)))
        rows = self.measure(archive)
        h = rows["literals"]
        self.assertEqual(h["rounds"], 3)
        self.assertEqual(h["tested"], h["literals"] - 3 * 256)
        self.assertEqual(h["evaluations"], h["literals"] * 256)
        for name in SPARSE_RULES:
            single = self.measure(archive, name)
            self.assertEqual(single[name], rows[name])
            self.assertEqual(single["ATG11"], rows["ATG11"])
            expected = h["evaluations"] - (0 if name == "full" else 248 * h["tested"])
            self.assertEqual(single["literals"]["evaluations"], expected)
            self.assertLessEqual(rows[name][name], rows["ATG11"]["ATG11"] + 8*h["rounds"])

    def test_sparse_cost(self):
        # Independently replay the first random subset bit by bit. These
        # 319 literals contain no copies and end partway through a word.
        rng = random.Random(51)
        data = bytes(rng.randrange(32) for _ in range(319))
        rows = self.measure(run("c", "--v11", data=data), "random")
        self.assertEqual(rows["literals"]["tested"], 63)
        total = rows["ATG11"]["warmup"]
        for k in range(8):
            likelihoods = []
            for candidate in (70, 66, 155, 87, 95, 166, 10, 91):
                counts = [[.5, .5], [.5, .5]]
                likelihood = 1.
                for i, actual in enumerate(data):
                    def lag(d):
                        return data[i-d] if i >= d else 0
                    if candidate < 64:
                        forecast = lag(candidate+1)
                    elif candidate < 96:
                        width = 2 + 2*(candidate % 32)
                        forecast = lag(1) ^ lag(width) ^ lag(width+1)
                    else:
                        d = 1 + candidate % 32
                        forecast = 2*lag(d) - lag(2*d) if candidate < 160 else lag(d) ^ lag(2*d)
                    cell = counts[(forecast >> k) & 1]
                    y = (actual >> k) & 1
                    if i >= 256:
                        likelihood *= cell[y] / sum(cell)
                    cell[y] += 1
                likelihoods.append(likelihood)
            total -= math.log2(sum(likelihoods) / len(likelihoods))
        self.assertAlmostEqual(total, rows["random"]["alone"], places=5)

    def test_sparse_boundaries(self):
        rng = random.Random(51)
        data = bytes(rng.randrange(32) for _ in range(4097))
        for length, tested in ((0, 0), (256, 0), (257, 1), (4096, 3840), (4097, 3840)):
            rows = self.measure(run("c", "--v11", data=data[:length]))
            self.assertEqual(rows["literals"]["tested"], tested)
            if not tested:
                self.assertEqual(rows["ATG11"]["warmup"], rows["full"]["full"])
        archive = run("c", "--v11", data=data)
        for blob in (archive[:-1], run("c", data=data)):
            result = subprocess.run([os.environ.get("SPARSE", SPARSE)], input=blob, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)


class DistanceTests(unittest.TestCase):
    def measure(self, archive, *options):
        output = subprocess.check_output([os.environ.get("DISTANCE", DISTANCE), *options], input=archive)
        return distance_results(output.decode())

    def test_complementary_signals(self):
        # Independently score the second window one bit at a time. The
        # individual ranking picks two copies of A. The other rules pick A,B.
        rows = self.measure(b"", "256", "--demo")
        self.assertEqual(rows["seen"]["scored"], 2048)
        self.assertEqual(rows["seen"]["coin"], 2048)
        for rule in ("top", "disagree", "distance", "tree", "joint"):
            counts = {}
            bits = 0
            for i in range(512):
                a, b = i % 4 != 0, i // 4 % 8 == 0
                key = (a, a if rule == "top" else b)
                c = counts.setdefault(key, [0, 0])
                bit = a != b
                if i >= 256:
                    bits -= math.log2((c[bit] + .5) / (sum(c) + 1))
                c[bit] += 1
            self.assertAlmostEqual(rows[rule][rule], 8 * bits, places=5)
            mixed = -math.log2((2**-bits + 2**-256) / 2)
            self.assertAlmostEqual(rows[rule]["mixture"], 8 * mixed, places=5)
            self.assertEqual(rows[rule]["wins"], 0 if rule == "top" else 8)

    def test_windows(self):
        rng = random.Random(42)
        data = bytes(rng.randrange(16) for _ in range(2500))
        archive = run("c", "--v11", data=data)
        for size in (256, 1024, 4096):
            rows = self.measure(archive, str(size))
            h = rows["seen"]
            self.assertGreater(h["seen"], 8 * 1024)
            self.assertEqual(h["scored"], max(0, h["seen"] - 8 * size))
            self.assertEqual(h["rounds"], 8 * math.ceil(h["scored"] / (8 * size)))
            for name, row in rows.items():
                if name != "seen":
                    self.assertLessEqual(row["wins"] + row["losses"], row["changed"])
                    self.assertLessEqual(row["changed"], h["rounds"])
                    self.assertLessEqual(row["mixture"], h["mixer"] + h["rounds"] + 1e-5)
        raw = run("c", "--v11", data=rng.randbytes(1000))
        self.assertEqual(self.measure(raw, "256")["seen"]["seen"], 0)
        for blob in (archive[:-1], b"AT11\x01" + archive[5:], run("c", data=data)):
            result = subprocess.run([DISTANCE, "256"], input=blob, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)


class ProbeTests(unittest.TestCase):
    def measure(self, data, size=4096):
        output = subprocess.check_output([os.environ.get("PROBE", PROBE), str(size)], input=data)
        rows = probe_sizes(output.decode())
        normal = run("c", "--v11", data=data)
        self.assertEqual(rows["input"]["ATG11"], len(normal))
        self.assertEqual(rows["input"]["input"], len(data))
        for name, row in rows.items():
            if name == "input":
                continue
            self.assertLessEqual(row[name], len(normal))
            self.assertLessEqual(row["factored"], row["used"])
            self.assertEqual(row["used"], sum(row["from_" + s] for s in ("direct", "errors", "delta")))
        return rows

    def test_local_factors(self):
        with tempfile.TemporaryDirectory() as folder:
            results = {p.name: self.measure(p.read_bytes()) for p in probe_examples(Path(folder))}
        self.assertEqual(results["rank-6"]["direct"]["direct"], 817)
        hidden = results["hidden-rank-6"]
        self.assertLess(hidden["delta"]["delta"], hidden["direct"]["direct"])
        self.assertEqual(hidden["combined"]["from_delta"], 1)
        mixed = results["mixed-rank"]["combined"]
        self.assertEqual(mixed["factored"], 2)
        self.assertEqual(mixed["metadata"], 2 + 8 * mixed["used"])
        self.assertEqual(results["noise"]["combined"]["used"], 0)

    def test_prediction_errors(self):
        # Invert ATG11's bit guesses at layout width 4 using the bits of
        # low_rank_grid(16, 16, 3) as the desired mistakes, high bit first.
        data = bytes.fromhex(
            "40d130a180a061d8c901d0f051f838b0d032c92bc335c6c2d42829df2ad8"
            "313dbe8a989a7c1422c282c9d42e9a3dec2ac6ed06e14e12ba51c186330f"
            "f3d8a15d8663f0731e7d47c895d32edac0c2b64bc9c99f3d9a9abec2c226"
            "2ee1a1c6405b9a7f3398039ac1239400c22903ed729b9288d798484b23c2"
            "879328d2d0cec3298651f6ab89bfdf87d0a4c7d8ece4d5cfc1d0c6d88bc4"
            "899ac581d5cdc2c99e8adc0f000f9d107d51d343341b00c66659d32bf5fa"
            "3f14d9d135f72cccececd4d9896fc55b61853586436bc5d800ea12cfdcc8"
            "2e2825d2d929c427d12a28dc33d3ca0c57308a467228c71fc51650e17b41"
            "c6ec141e6eea5c9ad146d1ddd0c97c8e")
        result = self.measure(data, 1024)
        self.assertEqual(result["combined"]["from_errors"], 1)
        self.assertEqual(result["errors"]["errors"], 145)
        self.assertEqual(result["planes"]["planes"], 279)
        self.assertEqual(result["direct"]["direct"], 279)

    def test_probe_boundaries(self):
        for data in (b"", b"end", b"abcde", b"abc" * 500):
            self.measure(data)
        # A repeated block exercises memory recall and a partially filled tile.
        head = random.Random(17).randbytes(4096)
        self.measure(head + bytes(LARGE - len(head)) + head + b"end", 16384)


class CodecTests(unittest.TestCase):
    def round_trip(self, data, *options):
        packed = run("c", *options, data=data)
        self.assertEqual(run("d", data=packed), data)
        limit = LARGE if packed[:4] in (b"ATG7", b"ATG8", b"ATG9", b"AT10", b"AT11") and "--small" not in options else BLOCK
        blocks = (len(data) + limit - 1) // limit
        header = 9 if packed[:4] in (b"ATG6", b"ATG7", b"ATG8", b"ATG9", b"AT10", b"AT11") else 8
        self.assertLessEqual(len(packed), len(data) + header + 16 * blocks)
        return packed

    def test_streams(self):
        rng = random.Random(42)
        cases = [b"", b"\x00", b"\xff", bytes(range(256)), bytes(4096),
                 b"\x00\xff" * 9000, "Διαδρομή 🎵\n".encode() * 123,
                 rng.randbytes(513) * 111, bytes(rng.randrange(5) for _ in range(20000))]
        cases += [rng.randbytes(i) for i in range(2, 12)]
        for data in cases:
            for mode in [(), ("--orient",), ("--blend",), ("--weighted",), ("--weighted-fixed",), ("--v11",),
                         ("--v10",), ("--single",), ("--v9",), ("--v8",), ("--independent",), ("--calibrate",),
                         ("--fixed",), ("--v6",), ("--no-merge",), ("--stats-only",),
                         ("--v5",),
                         ("--votes",), ("--v3",), ("--plain",), ("--legacy",),
                         ("--v2",), ("--factor",)]:
                with self.subTest(n=len(data), mode=mode):
                    self.round_trip(data, *mode)

    def test_blocks(self):
        for n in (BLOCK - 1, BLOCK, BLOCK + 1):
            self.round_trip(b"A" * n, "--small")
        raw = random.Random(90).randbytes(BLOCK)
        packed = self.round_trip(raw + bytes(BLOCK) + b"end", "--small")
        self.assertEqual(struct.unpack_from("<4sB4I", packed),
                         (b"ATG7", 0, BLOCK, BLOCK, 0, zlib.crc32(raw)))
        self.assertEqual(packed[21:21 + BLOCK], raw)

    def test_large_blocks(self):
        data = b"a" * LARGE + b"last"
        packed = self.round_trip(data)
        n, size = struct.unpack_from("<II", packed, 5)
        self.assertEqual(n, LARGE)
        self.assertEqual(struct.unpack_from("<II", packed, 21 + size), (4, 4))
        run("d", data=b"ATG6" + packed[4:], success=False)

    def test_learned_square(self):
        # Two interleaved dependencies. The previous byte tells the
        # predictor which earlier location is relevant.
        rng = random.Random(847)
        data = bytearray(rng.randbytes(48000))
        for i in range(33, len(data), 3):
            data[i-1] &= 1
            data[i] = data[i - (16 if data[i-1] else 32)]
        learned = self.round_trip(data)
        fixed = self.round_trip(data, "--fixed")
        self.assertEqual(learned[:5], b"ATG7\x00")
        self.assertEqual(fixed[:5], b"ATG7\x01")
        self.assertLess(len(learned), len(fixed))
        self.assertEqual(learned, run("c", "--small", data=data))
        self.assertEqual(fixed, run("c", "--fixed", "--small", data=data))
        self.assertEqual(fixed, run("c", "--small", "--fixed", data=data))
        self.assertNotEqual(fixed[5:], self.round_trip(data, "--v6")[5:])

    def test_recall(self):
        rng = random.Random(4807)
        block = rng.randbytes(BLOCK)
        gap = rng.randbytes(BLOCK)
        # One change in the key for the next entry should not interrupt
        # a chain. Also exercise a rejection followed by a shifted copy.
        edited = bytearray(block)
        for i in range(135, BLOCK, 128):
            edited[i] ^= 17
        tail = block[:8] + bytes(128) + b"prefix" + edited[:BLOCK-142]
        data = block + gap + block + tail
        packed = self.round_trip(data, "--v9", "--small")
        self.assertEqual(packed[:5], b"ATG9\x00")
        self.assertEqual(packed, run("c", "--small", "--v9", data=data))
        pos = 5
        for limit in [None, None, 256, 8000]:
            n, size, layout = struct.unpack_from("<3I", packed, pos)
            self.assertEqual(n, BLOCK)
            if limit is None:
                self.assertEqual((size, layout), (BLOCK, 0))
            else:
                self.assertTrue(layout & RECALL)
                self.assertLess(size, limit)
            pos += 16 + size
        # The same input fits in one default block, so ATG9 uses ATG7's
        # normal payload with no extra decisions.
        self.assertEqual(run("c", "--v9", data=data)[4:], run("c", "--v7", data=data)[4:])

    def test_recall_common_keys(self):
        # Every sampled eight-byte suffix is identical. The surrounding
        # 24 bytes distinguish the continuations in the previous block.
        source = bytearray(random.Random(891).randbytes(BLOCK))
        for pos in range(0, BLOCK, 128):
            source[pos:pos+8] = b"record: "
        packed = self.round_trip(source * 2, "--v9", "--small")
        size = struct.unpack_from("<I", packed, 9)[0]
        _, repeated, layout = struct.unpack_from("<3I", packed, 21 + size)
        self.assertTrue(layout & RECALL)
        self.assertLess(repeated, 256)

    def test_recall_grid(self):
        rng = random.Random(75)
        row = rng.randbytes(256)
        grid = bytes((x & 240) | (row[i % 256] & 15)
                     for i, x in enumerate(rng.randbytes(BLOCK)))
        packed = self.round_trip(grid + grid, "--v9", "--small")
        _, size, layout = struct.unpack_from("<3I", packed, 5)
        self.assertTrue(layout & GRID)
        n, size, layout = struct.unpack_from("<3I", packed, 21 + size)
        self.assertTrue(layout & RECALL)
        self.assertFalse(layout & GRID)
        self.assertLess(size, n // 100)

    def test_recall_eviction(self):
        # The last five sampled keys map to one four-way set. The first
        # must be displaced. The last still predicts its own continuation.
        source = bytearray(random.Random(81).randbytes(BLOCK))
        keys = []
        for k in range(1, 300000):
            if (k * 0x9e3779b97f4a7c15 >> 49) & 32767 == 0:
                keys.append(k.to_bytes(8, "big"))
                if len(keys) == 5:
                    break
        self.assertEqual(len(keys), 5)
        for i, key in enumerate(keys):
            start = BLOCK - (5-i)*128
            source[start-24:start] = bytes(24)  # Keep the longer context contribution zero.
            source[start:start+8] = key
        for distance, retained in [(640, False), (128, True)]:
            pos = BLOCK - distance
            data = source + source[pos:pos+128]
            packed = self.round_trip(data, "--v9", "--small")
            size = struct.unpack_from("<I", packed, 9)[0]
            layout = struct.unpack_from("<I", packed, 29 + size)[0]
            self.assertEqual(bool(layout & RECALL), retained)

    def test_recall_reference_and_damage(self):
        # A short raw block and a four-patch copy. The decoder must
        # accept arbitrary legal block lengths, including short entries.
        source = random.Random(340).randbytes(136)
        tail = bytearray(source)
        for pos in (8, 9, 74, 135):
            tail[pos] ^= 1
        header = b"ATG9\x00" + struct.pack("<4I", 136, 136, 0, zlib.crc32(source))
        second = bytes.fromhex("88000000110000001400001038ace2dc0364c2d73ba219bb"
                               "fb684ee80e72a1825000000000")
        packed = header + source + second
        self.assertEqual(run("d", data=packed), source + tail)
        run("d", data=header[:5] + second, success=False)
        run("d", data=b"ATG7" + packed[4:], success=False)
        run("d", data=b"ATG9\x01" + packed[5:], success=False)
        for offset, flag in [(13, RECALL), (165, GRID | RECALL | 20), (165, 20)]:
            bad = bytearray(packed)
            struct.pack_into("<I", bad, offset, flag)
            run("d", data=bad, success=False)
        bad = bytearray(packed)
        bad[181] ^= 1
        run("d", data=bad, success=False)

    def test_predictor_overlap(self):
        # The same ATG7 predictors feed all three calibration variants.
        # Ignore the header when comparing their actual coded decisions.
        rng = random.Random(719)
        data = b"".join(f"record {i} size {rng.randrange(1500)} bytes\n".encode()
                        for i in range(3000))
        ordinary = self.round_trip(data, "--v7")
        self.assertEqual(ordinary, run("c", data=data))
        payloads = {ordinary[21:]}
        for i, option in enumerate(("--v8", "--independent", "--calibrate")):
            packed = self.round_trip(data, option)
            self.assertEqual(packed[:5], b"ATG8" + bytes([i]))
            self.assertEqual(packed, run("c", "--small", option, data=data))
            self.assertLess(len(packed), len(data))
            self.assertNotIn(packed[21:], payloads)
            payloads.add(packed[21:])

    def test_predictor_blocks(self):
        rng = random.Random(554)
        records = (b"row 0 start " + rng.randbytes(19)) * (BLOCK // 31 + 1)
        block = records[:BLOCK]
        row = rng.randbytes(256)
        grid = bytes((x & 240) | (row[i % 256] & 15)
                     for i, x in enumerate(rng.randbytes(BLOCK)))
        data = block * 2 + grid + block + rng.randbytes(BLOCK) + block[:2000]
        packed = self.round_trip(data, "--v8", "--small")
        pos = 5
        kinds = []
        while pos < len(packed) - 4:
            n, size, layout = struct.unpack_from("<3I", packed, pos)
            kinds.append("raw" if size == n else "grid" if layout & GRID else "coded")
            pos += 16 + size
        self.assertEqual(kinds, ["coded", "coded", "grid", "coded", "raw", "coded"])

    def test_phrase_levels(self):
        # Repeated byte sequences form tokens and recurring token groups.
        rng = random.Random(36)
        words = [rng.randbytes(rng.randrange(3, 10)) for _ in range(30)]
        phrases = [b"".join(rng.choices(words, k=5)) for _ in range(24)]
        records = [b"".join(rng.choices(phrases, k=4)) for _ in range(12)]
        data = b"".join(rng.choice(records) + bytes([i % 11]) for i in range(600))
        payloads = {self.round_trip(data, "--v7")[21:]}
        for model, option in enumerate(("--v10", "--single")):
            packed = self.round_trip(data, option)
            self.assertEqual(packed[:5], b"AT10" + bytes([model]))
            self.assertEqual(packed, run("c", "--small", option, data=data))
            self.assertNotIn(packed[21:], payloads)
            payloads.add(packed[21:])
            self.assertLess(len(packed), len(data))
            self.assertFalse(struct.unpack_from("<I", packed, 13)[0] & GRID)
            run("d", data=packed[:-6], success=False)
            run("d", data=packed[:4] + bytes([1-model]) + packed[5:], success=False)

    def test_phrase_blocks(self):
        # Exercise continuing dictionaries, then both fallback modes.
        rng = random.Random(404)
        unit = b"abcdeabcdfabcde" + rng.randbytes(60)
        repeated = (unit * (BLOCK // len(unit) + 1))[:BLOCK]
        row = rng.randbytes(256)
        grid = bytes((x & 240) | (row[i % 256] & 15)
                     for i, x in enumerate(rng.randbytes(BLOCK)))
        data = repeated * 2 + rng.randbytes(BLOCK) + repeated + grid + repeated[:7000]
        for option in ("--v10", "--single"):
            packed = self.round_trip(data, option, "--small")
            pos = 5
            kinds = []
            while pos < len(packed) - 4:
                n, size, layout = struct.unpack_from("<3I", packed, pos)
                kinds.append("raw" if size == n else "grid" if layout & GRID else "coded")
                pos += 16 + size
            self.assertEqual(kinds, ["coded", "coded", "raw", "coded", "grid", "coded"])

    def test_combined_blocks(self):
        # A raw source, a grid, a shifted and patched copy followed by
        # literals, and a final block that continues the phrase state.
        rng = random.Random(134)
        source = rng.randbytes(BLOCK)
        row = rng.randbytes(256)
        grid = bytes((x & 240) | (row[i % 256] & 15)
                     for i, x in enumerate(rng.randbytes(BLOCK)))
        edited = bytearray(source[:BLOCK//2])
        for i in range(135, len(edited), 128):
            edited[i] ^= 1
        records = b"".join(f"item {i} status {rng.randrange(7)}\n".encode()
                           for i in range(10000))
        data = source + grid + b"prefix" + edited + records
        packed = self.round_trip(data, "--v11", "--small")
        self.assertEqual(packed[:5], b"AT11\x00")
        self.assertEqual(packed, run("c", "--small", "--v11", data=data))
        pos = 5
        kinds = []
        while pos < len(packed) - 4:
            n, size, layout = struct.unpack_from("<3I", packed, pos)
            kinds.append("raw" if size == n else "grid" if layout & GRID else
                         "recall" if layout & RECALL else "coded")
            pos += 16 + size
        self.assertEqual(kinds, ["raw", "grid", "recall", "coded"])
        self.assertLess(len(packed), len(run("c", "--v10", "--small", data=data)))
        # With no completed block to recall, the payload is exactly ATG10.
        self.assertEqual(self.round_trip(records, "--v11")[4:],
                         run("c", "--v10", data=records)[4:])

    def test_combined_reference(self):
        # The phrase predictions following this four-patch copy depend
        # on feeding the recovered bytes through the parser.
        source = random.Random(340).randbytes(136)
        tail = bytearray(source)
        for pos in (8, 9, 74, 135):
            tail[pos] ^= 1
        tail.extend(tail[66:82] * 4 + tail[129:136] * 9)
        header = b"AT11\x00" + struct.pack("<4I", 136, 136, 0, zlib.crc32(source))
        second = bytes.fromhex("070100003000000010000010b398329b0364c2d73ba219bb"
                               "fb684ee80e72d3c67f0acb3330763d6571163edea2bf7a63"
                               "34645aca4163b18ae60a49a55656530000000000")
        packed = header + source + second
        self.assertEqual(run("d", data=packed), source + tail)
        for bad in (header[:5] + second, b"AT10" + packed[4:], b"AT11\x05" + packed[5:],
                    packed[:-6], b"AT11"):
            run("d", data=bad, success=False)
        for layout in (GRID | RECALL | 16, 16):
            bad = bytearray(packed)
            struct.pack_into("<I", bad, len(header) + len(source) + 8, layout)
            run("d", data=bad, success=False)

    def test_orientation(self):
        # The placement experiments share the ATG11 block format.
        data = bytes((i % 5 + (i // 7)**2 + i // 11) % 8 for i in range(65))
        payloads = set()
        options = ("--v11", "--orient", "--blend", "--weighted", "--weighted-fixed")
        for model, option in enumerate(options):
            packed = self.round_trip(data, option)
            self.assertEqual(packed[:5], b"AT11" + bytes([model]))
            self.assertEqual(packed, run("c", option, "--small", data=data))
            self.assertNotIn(packed[21:], payloads)
            payloads.add(packed[21:])
            run("d", data=packed[:4] + bytes([int(model == 0)]) + packed[5:], success=False)
        # Pin the adaptive probability updates independently of the encoder.
        reference = bytes.fromhex("4154313101410000001d0000000a000000617f1811004ffac1c4"
                                  "bddd33991ffdad17dc277828634c2a33b507e034bbe6dca000000000")
        self.assertEqual(run("d", data=reference), data)
        self.assertEqual(run("c", "--orient", data=data), reference)

    def test_orientation_blocks(self):
        rng = random.Random(135)
        records = bytes(rng.randrange(8) for _ in range(2 * BLOCK))
        raw = rng.randbytes(BLOCK)
        edited = bytearray(raw[:BLOCK // 2])
        edited[30] ^= 7
        data = records + raw + edited + records[:300]
        packed = self.round_trip(data, "--small", "--orient")
        pos = 5
        for kind in ("coded", "coded", "raw", "recall"):
            n, size, layout = struct.unpack_from("<3I", packed, pos)
            self.assertFalse(layout & GRID)
            self.assertEqual(n == size, kind == "raw")
            self.assertEqual(bool(layout & RECALL), kind == "recall")
            pos += 16 + size
        self.assertEqual(pos, len(packed) - 4)

    def test_model_options(self):
        for flags in [("--v11", "--v9"), ("--v11", "--single"),
                      ("--orient", "--v11"), ("--blend", "--weighted"),
                      ("--v10", "--single"), ("--v10", "--v9"),
                      ("--v8", "--independent"), ("--calibrate", "--v7"),
                      ("--v6", "--small"), ("--small", "--v2"), ("--fixed", "--v5"),
                      ("--small", "--small"), ("--fixed", "--fixed")]:
            result = subprocess.run([ATG, "c", *flags], input=b"", capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)

    def test_geometry(self):
        rng = random.Random(123)
        row = [rng.randrange(16) for _ in range(256)]
        grid = bytes((rng.randrange(16) << 4) | (row[i % 256]) for i in range(65536))
        high = bytes((x >> 4) | ((x & 15) << 4) for x in grid)
        for data in (grid, high):
            packed = self.round_trip(data)
            self.assertEqual(run("c", data=data), packed)
            self.assertEqual(struct.unpack_from("<I", packed, 13)[0], GRID | 256)
            self.assertEqual(packed[21:], self.round_trip(data, "--v2")[20:])
            self.assertLess(len(packed), len(self.round_trip(data, "--plain")))
            self.assertLess(len(packed), len(self.round_trip(data, "--legacy")))

    def test_square_relations(self):
        rng = random.Random(915)
        rows, cols = rng.randbytes(193), rng.randbytes(173)
        for data, kind in [(bytes(x ^ y for x in rows for y in cols), 1),
                           (bytes((x + y) & 255 for x in rows for y in cols), 2)]:
            packed = self.round_trip(data)
            self.assertLess(len(packed), len(data) // 10)
            factored = self.round_trip(data, "--factor")
            self.assertLess(len(factored), len(packed))
            self.assertEqual(struct.unpack_from("<I", factored, 12)[0], FACTOR | len(cols))
            self.assertEqual(factored[20] >> 6, 2 if kind == 1 else 1)

    def test_low_rank(self):
        for width, height, rank in [(32, 32, 1), (173, 193, 3), (256, 256, 8)]:
            data = low_rank_grid(width, height, rank)
            packed = self.round_trip(data, "--factor")
            self.assertEqual(packed, run("c", "--factor", data=data))
            self.assertEqual(struct.unpack_from("<4s", packed)[0], b"ATG4")
            self.assertEqual(struct.unpack_from("<I", packed, 12)[0], FACTOR | width)
            self.assertLessEqual(len(packed), rank * (width + height) + 40)
            self.assertLess(len(packed), len(run("c", data=data)))

    def test_factor_residual_and_fallback(self):
        rng = random.Random(301)
        noisy = low_rank_grid(257, 251, 6)[:-170]
        for i in rng.sample(range(len(noisy)), 500):
            noisy[i] ^= 1 << rng.randrange(8)
        raw = rng.randbytes(BLOCK)
        packed = self.round_trip(raw + noisy, "--factor")
        self.assertEqual(struct.unpack_from("<II", packed, 8), (BLOCK, 0))
        n, size, layout = struct.unpack_from("<3I", packed, 20 + BLOCK)
        self.assertEqual(n, len(noisy))
        self.assertEqual(layout, FACTOR | 257)
        self.assertLess(size, n // 2)
        prose = Path(__file__).read_bytes()
        self.assertEqual(self.round_trip(prose, "--factor")[4:], run("c", "--v3", data=prose)[4:])

    def test_damaged_factors(self):
        packed = run("c", "--factor", data=low_rank_grid(32, 32, 1))
        for layout in (FACTOR, GRID | FACTOR | 32, FACTOR | 1025):
            bad = bytearray(packed)
            struct.pack_into("<I", bad, 12, layout)
            run("d", data=bad, success=False)
        for value in (0xc0, 0x3e):  # Reserved transform, then rank 31.
            bad = bytearray(packed)
            bad[20] = value
            run("d", data=bad, success=False)
        run("d", data=b"ATG3" + packed[4:], success=False)
        run("d", data=packed[:-5], success=False)

    def test_model_switch(self):
        # Exercise a grid followed by variable-length records in one archive.
        rng = random.Random(75)
        records = b"".join(f"record {i} has value {rng.randrange(100)}\n".encode()
                           for i in range(3000))
        row = rng.randbytes(256)
        grid = bytes((x & 240) | (row[i % 256] & 15)
                     for i, x in enumerate(rng.randbytes(BLOCK)))
        packed = self.round_trip(grid + records, "--small")
        _, size, descriptor = struct.unpack_from("<3I", packed, 5)
        self.assertTrue(descriptor & GRID)
        n, size, descriptor = struct.unpack_from("<3I", packed, 21 + size)
        self.assertEqual(n, len(records))
        self.assertLess(size, n)
        self.assertFalse(descriptor & GRID)
        self.assertLess(size, len(run("c", "--v2", data=records)) - 24)

    def test_persistent_graph(self):
        # Enough transitions to fill the graph. Ignore the model byte
        # when checking that compaction actually affects predictions.
        rng = random.Random(319)
        block = bytes(rng.randrange(16) for _ in range(BLOCK))
        data = block * 2
        # ATG7's two mixing levels and learned distances must stay in
        # sync across multiple ordinary coded blocks.
        for options in [("--small",), ("--small", "--fixed")]:
            packed = self.round_trip(data, *options)
            self.assertEqual(packed, run("c", *options, data=data))
        merged = self.round_trip(data, "--v6")
        frozen = self.round_trip(data, "--no-merge")
        stats = self.round_trip(data, "--stats-only")
        self.assertEqual(merged, run("c", "--v6", data=data))
        self.assertEqual([p[:5] for p in (merged, frozen, stats)],
                         [b"ATG6" + bytes([i]) for i in range(3)])
        self.assertNotEqual(merged[5:], frozen[5:])
        self.assertNotEqual(frozen[5:], stats[5:])
        # Only the statistics-only control starts with exactly ATG5's
        # first block. Its second block must use the learned statistics.
        v5 = self.round_trip(data, "--v5")
        end = 16 + struct.unpack_from("<I", v5, 8)[0]
        self.assertEqual(stats[5:5+end], v5[4:4+end])
        self.assertNotEqual(stats[5+end:], v5[4+end:])

    def test_raw_between_coded_blocks(self):
        rng = random.Random(88)
        block = (b"short records containing repeated sequences\n" * 7000)[:BLOCK]
        data = block + rng.randbytes(BLOCK) + block[:32000]
        for mode in [("--small",), ("--fixed", "--small"), ("--v6",), ("--no-merge",), ("--stats-only",)]:
            packed = self.round_trip(data, *mode)
            size, layout = struct.unpack_from("<II", packed, 9)
            self.assertLess(size, BLOCK)
            self.assertFalse(layout & GRID)
            self.assertEqual(struct.unpack_from("<3I", packed, 21 + size), (BLOCK, BLOCK, 0))
            last = 37 + size + BLOCK
            n, size, layout = struct.unpack_from("<3I", packed, last)
            self.assertLess(size, n)
            self.assertFalse(layout & GRID)
            # Removing the first block can affect the final payload only
            # through the graph. Raw storage clears the literal tables.
            short = run("c", *mode, data=data[BLOCK:])
            self.assertEqual(packed[last:] == short[21 + BLOCK:], mode == ("--stats-only",))

    def test_aligned_history(self):
        # Variable distances, ambiguous continuations and overlapping copies.
        rng = random.Random(1234)
        records = b"".join(f"file {i} has size {rng.randrange(10000)} bytes\n".encode()
                           for i in range(4000))
        packed = self.round_trip(records, "--v5")
        control = self.round_trip(records, "--votes")
        self.assertLess(len(packed), len(self.round_trip(records, "--v3")))
        self.assertFalse(struct.unpack_from("<I", packed, 12)[0] & (VOTES | GRID))
        self.assertTrue(struct.unpack_from("<I", control, 12)[0] & VOTES)
        self.assertNotEqual(packed[20:], control[20:])
        self.assertEqual(packed, run("c", "--v5", data=records))
        self.round_trip((b"\0" * 33 + b"abcdabcdabcdeabcdabcda") * 5300)

    def test_reference_stream(self):
        packed = bytes.fromhex("415447317008000021000000e501000047f33c4186275e69"
                               "b646460c43c10dad5ddfd7651306215cd573eac7d1883e5e8d4400000000000000")
        self.assertEqual(run("d", data=packed), b"arithmetic tensor geometry\n" * 80)
        self.assertEqual(run("c", "--legacy", data=b"arithmetic tensor geometry\n" * 80), packed)

        packed = bytes.fromhex("415447328f000000240000000d000000d291e77db052feac"
                               "fe2d0fa7f9c49197c60f085e4d22e3d08e84ed38ada1e5bb1db970dafeff22d900000000")
        rows = [8, 15, 1, 83, 77, 38, 102, 3, 14, 8, 35]
        cols = [5, 1, 91, 75, 0, 12, 14, 2, 107, 32, 21, 4, 7]
        grid = bytes(x ^ y for x in rows for y in cols)
        self.assertEqual(run("d", data=packed), grid)
        self.assertEqual(run("c", "--v2", data=grid), packed)

        packed = bytes.fromhex("4154473355000000370000000b000000a59887a6549465bdf8379e35"
                               "545689df5ab4f886264caab8f02af27a2886215c85ab16f5e8ff3c50"
                               "d9a74dc6016b19a4329b43879efe773fe5433500000000")
        record = (b"The quick brown fox jumps over the lazy dog.\n"
                  b"The quick brown bear eats wild berries.\n")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--v3", data=record), packed)

        packed = bytes.fromhex("4154473555000000370000000b000000a59887a6549465bdf8379e35"
                               "545689df5ab4f360fdad9f81a6e512ee20f26ded0885bf7a5bc72ebd"
                               "feb767d05d88fd5baa096f6dd97bd351e8af6000000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--v5", data=record), packed)

        packed = bytes.fromhex("415447360055000000370000000b000000a59887a6549465bda713c4"
                               "1a5ab7256d637b2a6ef803a629ec5015b4cb8ee2b71f4077e59470c8"
                               "d30a484510655dd0adc2c6c80e46c70586e029e300000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--v6", data=record), packed)

        packed = bytes.fromhex("415447370055000000370000000b000000a59887a6549465bda713c4"
                               "1a5ab6839bcc19984b67bf6a31923518e6c9d1cc9ba6c925d6de5702"
                               "e0abb378022a7c45412426ea79530da2a31d949200000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", data=record), packed)

        packed = bytes.fromhex("415447370155000000370000000b000000a59887a6549465bda713c4"
                               "1a5ab6839bcc19984b67bf6a31923518e6c9d1cce5f46f18abcc443f"
                               "d561c8e4e4536348187a995a8f57ad4ac501f5fa00000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--fixed", data=record), packed)

        packed = bytes.fromhex("415447380055000000370000000b000000a59887a6549461007320ae"
                               "a46047a2aaa23ecefba177abfe6c72fdaf398035d66ce37b7fdfd693"
                               "27cf1873d8952c5bb447f2937094facfc8d3db1900000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--v8", data=record), packed)

        packed = bytes.fromhex("415447380155000000370000000b000000a59887a6549461007320ae"
                               "a46046fd458beea39d2ba86aa0f9b066ac014518d4c0ec33a6e301cb"
                               "9ffbfa9a3e5d26c2a746b96418cc14a4d6cc1f9300000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--independent", data=record), packed)

        packed = bytes.fromhex("415447380255000000370000000b000000a59887a6549461007320ae"
                               "a46047a2aaa23ecefba26c2cf07099542ca418722ad5783091dc8b9d"
                               "01574c0a4bdf5d27afb1243bdc7de869d32adc1400000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--calibrate", data=record), packed)

        packed = bytes.fromhex("415431300055000000370000000b000000a59887a6549465bda713c4"
                               "1a5ab6839bcc198f4c64e2e436d3a000729fd3fe1d93d4615a5684dc"
                               "c79aa7e9765c6e5cf1f653e2b339d2b45b4816bd00000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--v10", data=record), packed)

        packed = bytes.fromhex("415431300155000000370000000b000000a59887a6549465bda713c4"
                               "1a5ab6839bcc198f756e5df0ab93251cd91857afd8a0bf88de67d8b6"
                               "1a390a96842d4a4a24eec971b1c3ec93ed3ece0800000000")
        self.assertEqual(run("d", data=packed), record)
        self.assertEqual(run("c", "--single", data=record), packed)

    def test_damaged_streams(self):
        packed = run("c", data=b"some test data" * 100)
        run("d", data=b"ATGX" + packed[4:], success=False)
        run("d", data=b"AT10", success=False)
        for model in (2, 255):
            run("d", data=b"AT10" + bytes([model]) + packed[5:], success=False)
        run("d", data=b"ATG8", success=False)
        for model in (3, 255):
            run("d", data=b"ATG8" + bytes([model]) + packed[5:], success=False)
        for model in (2, 255):
            run("d", data=b"ATG7" + bytes([model]) + packed[5:], success=False)
        for model in (3, 255):
            run("d", data=b"ATG6" + bytes([model]) + packed[5:], success=False)
        for i in (0, 3, 4, 5, 9, 20, 21, len(packed) - 5, len(packed) - 1):
            run("d", data=packed[:i], success=False)
        for i in (0, 17, 21, len(packed) - 5):
            bad = bytearray(packed)
            bad[i] ^= 1
            run("d", data=bad, success=False)
        for offset, value in [(5, LARGE + 1), (9, 3), (9, 2000), (13, 1),
                              (13, BLOCK), (13, GRID), (13, GRID | 1025),
                              (13, VOTES | 2), (13, GRID | VOTES | 2), (13, FACTOR | 2)]:
            bad = bytearray(packed)
            struct.pack_into("<I", bad, offset, value)
            run("d", data=bad, success=False)
        run("d", data=packed + b"garbage", success=False)
        run("d", data=run("c", data=b"abc").replace(b"abc", b"bad"), success=False)

    def test_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            source, packed, decoded = [Path(temp) / f for f in ("my data", "a.atg", "out")]
            data = bytes(range(256)) * 100
            source.write_bytes(data)
            run("c", source, packed)
            run("c", source, source, success=False)
            run("d", packed, source, success=False)
            self.assertEqual(source.read_bytes(), data)
            run("d", source, decoded, success=False)
            self.assertFalse(decoded.exists())
            run("d", "-", decoded, data=packed.read_bytes())
            self.assertEqual(decoded.read_bytes(), data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
