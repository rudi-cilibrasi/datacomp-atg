"""Search for shared hidden variables by lossless description length."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from glob import glob
import json
import lzma
import os
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parent
LATENT = os.environ.get("LATENT", ROOT / "latent")
ATG = os.environ.get("ATG", ROOT / "atg")


def measure(data, split, width=0):
    output = subprocess.check_output([LATENT, str(width), str(split)], input=data)
    results = [json.loads(line) for line in output.splitlines()]
    return {r["method"]: r for r in results}


def planted(seed=51, rows=4096):
    rng = random.Random(seed)
    truth = list(range(4)) * 8
    rng.shuffle(truth)
    polarity = rng.getrandbits(32)
    states = []
    data = bytearray()
    for _ in range(rows):
        state = rng.getrandbits(4)
        states.append(state)
        row = polarity
        for j, z in enumerate(truth):
            row ^= (((state >> z) & 1) ^ (rng.random() < .08)) << j
        data.extend(row.to_bytes(4, "little"))
    return bytes(data), truth, states


def shuffled(data, split, seed=92):
    """Preserve each column's frequency within each part, break row associations."""
    rng = random.Random(seed)
    out = bytearray(len(data))
    for start, end in ((0, split), (split, len(data))):
        for j in range(32):
            positions = range(start + j // 8, end, 4)
            bits = [data[i] & (1 << (j % 8)) for i in positions]
            rng.shuffle(bits)
            for i, b in zip(positions, bits):
                out[i] |= b
    return bytes(out)


def assignments(group, data):
    """Maximum posterior states from the stored parameters of a four-byte model."""
    p = group["params"]
    cols = group["cols"]

    def likelihood(z):
        offset = z * (len(cols)+1)
        weight = p[offset] + 1
        for i, j in enumerate(cols):
            prob = 2*p[offset+i+1] + 1
            weight *= prob if (row >> j) & 1 else 512 - prob
        return weight

    for i in range(0, len(data), 4):
        row = int.from_bytes(data[i:i+4], "little")
        yield max(range(group["k"]), key=likelihood)


def recovery(model, truth, states, data, split):
    """Match factors by column sets, allowing a swap of the two state names."""
    if model["width"] != 4:
        return 0, 0
    matches = correct = 0
    for group in model["groups"]:
        cols = group["cols"]
        z = truth[cols[0]]
        if group["k"] != 2 or set(cols) != {j for j, t in enumerate(truth) if t == z}:
            continue
        matches += 1
        predicted = list(assignments(group, data))
        cut = split // 4
        agreement = [a == ((b >> z) & 1) for a, b in zip(predicted, states)]
        # Name the two states using the training rows alone.
        aligned = 2*sum(agreement[:cut]) >= cut
        correct += agreement[cut:].count(aligned)
    return matches, correct


def windows(paths):
    """Keep file identity outside each complete 64-token window for evaluation."""
    result = []
    for path, content in paths:
        tokens = re.findall(rb"[a-z]+", content.lower())
        for i in range(0, len(tokens)-63, 64):
            result.append((path, b" ".join(tokens[i:i+64])))
    return result


def contrast(patterns, seed):
    """Hold out entire files, then mix equal numbers of windows from each source."""
    rng = random.Random(seed)
    parts = []
    seen = set()
    for pattern in patterns:
        unique = {}
        for path in sorted(Path(p) for p in glob(pattern) if Path(p).is_file()):
            content = path.read_bytes()
            if content in seen:
                raise ValueError(f"same file contents in both collections: {path}")
            unique.setdefault(content, path)
        seen.update(unique)
        paths = [(path, content) for content, path in unique.items()]
        if len(paths) < 2:
            raise ValueError(f"need at least two distinct files matching {pattern}")
        rng.shuffle(paths)
        cut = 3*len(paths)//4
        parts.append([windows(paths[:cut]), windows(paths[cut:])])
    rows = []
    for side, limit in enumerate((6144, 2048)):
        n = min(limit, *(len(p[side]) for p in parts))
        if not n:
            raise ValueError("each split needs complete 64-token windows")
        sample = [(z, w) for z, p in enumerate(parts) for w in rng.sample(p[side], n)]
        rng.shuffle(sample)
        rows.extend(sample)
        if side == 0:
            cut = len(rows)
    terms = [{w for w in tokens.split() if len(w) >= 4} for _, (_, tokens) in rows]
    return word_matrix(terms, cut), [z for z, _ in rows], [path for _, (path, _) in rows]


def word_matrix(windows, cut):
    count = Counter(w for window in windows[:cut] for w in window)
    vocab = sorted(count, key=lambda w: (-count[w], w))[:32]
    if len(vocab) < 32:
        raise ValueError("need 32 distinct training words with at least four letters")
    data = bytearray()
    for window in windows:
        row = sum(1 << j for j, word in enumerate(vocab) if word in window)
        data.extend(row.to_bytes(4, "little"))
    return bytes(data), 4*cut, [w.decode() for w in vocab]


def ordinary(path):
    with path.open("rb") as source:
        data = source.read(16384)
    split = 3*len(data)//32*8 or len(data)
    return report(str(path), data, split)


def report(name, data, split, width=0):
    models = measure(data, split, width)
    best = min(models, key=lambda m: models[m]["bytes"])
    result = dict(name=name, train=split, test=len(data)-split, models=models, best=best)
    for key, part in (("train", data[:split]), ("test", data[split:])):
        if not part:
            continue
        packed = subprocess.check_output([ATG, "c", "--v11"], input=part)
        xz = lzma.compress(part, preset=6)
        if (subprocess.check_output([ATG, "d"], input=packed) != part or
                lzma.decompress(xz) != part):
            raise ValueError("reference round trip failed")
        result[key + "_reference"] = {"ATG11": len(packed), "xz": len(xz)}
    return result


def four_means(data, cut):
    """Unsupervised control on the same 32 columns and training subsample as EM."""
    rows = [[j for j in range(32) if data[i+j//8] & (1 << (j%8))]
            for i in range(0, len(data), 4)]
    n = min(cut, 2048)
    training = [rows[t*cut//n] for t in range(n)]
    rng = random.Random(51)
    centers = [[float(j in rng_row) for j in range(32)]
               for rng_row in rng.choices(training, k=4)]

    def nearest(row):
        # The omitted squared row norm is the same for all centers.
        costs = [norm - 2*sum(c[j] for j in row) for norm, c in zip(norms, centers)]
        return costs.index(min(costs))

    norms = [sum(x*x for x in c) for c in centers]
    for _ in range(12):
        counts = [0]*4
        sums = [[0]*32 for _ in centers]
        for row in training:
            k = nearest(row)
            counts[k] += 1
            for j in row:
                sums[k][j] += 1
        for k, count in enumerate(counts):
            if count:
                centers[k] = [x/count for x in sums[k]]
        norms = [sum(x*x for x in c) for c in centers]
    return [nearest(row) for row in rows]


def largest_group(model):
    return max((g for g in model["groups"] if g["k"] > 1),
               key=lambda g: len(g["cols"]), default=None)


def score_source(model, labels, data, split, vocab, paths):
    """Evaluate the largest latent group, using labels only after fitting."""
    cut = split // 4

    def classify(predicted, k):
        counts = [[0, 0] for _ in range(k)]
        for z, label in zip(predicted[:cut], labels[:cut]):
            counts[z][label] += 1
        mapping = [int(b > a) for a, b in counts]
        train = sum(max(pair) for pair in counts)
        test = sum(mapping[z] == y for z, y in zip(predicted[cut:], labels[cut:]))
        return train, test, counts

    # Strongest single indicator chosen by training accuracy.
    def single(j):
        return classify([(v >> (j%8)) & 1 for v in data[j//8::4]], 2)

    controls = [single(j) for j in range(32)]
    j = max(range(32), key=lambda j: controls[j][0])
    score = dict(word=vocab[j], single=controls[j][1], rows=len(labels)-cut)
    score["means"] = classify(four_means(data, cut), 4)[1]
    g = largest_group(model)
    if g:
        predicted = list(assignments(g, data))
        _, correct, counts = classify(predicted, g["k"])
        files = [Counter() for _ in counts]
        for z, path in zip(predicted[cut:], paths[cut:]):
            files[z][str(path)] += 1
        score.update(correct=correct, counts=counts, held_out_files=files)
    return score


def examples(args):
    if args.contrast:
        (data, split, vocab), labels, paths = contrast(args.contrast, args.seed)
        r = report("mixed words", data, split, 4)
        r.update(vocab=vocab, seed=args.seed)
        r["source"] = score_source(r["models"][r["best"]], labels, data, split, vocab, paths)
        shuffled_data = shuffled(data, split)
        null = report("shuffled words", shuffled_data, split, 4)
        null.update(vocab=vocab, seed=args.seed)
        null["source"] = score_source(null["models"][null["best"]], labels,
                                      shuffled_data, split, vocab, paths)
        return [r, null]
    paths = list(args.paths)
    for manifest in args.manifest:
        paths.extend(Path(s.strip()) for s in manifest.read_text().splitlines()
                     if s.strip() and not s.lstrip().startswith("#"))
    if args.manifest and not paths:
        raise ValueError("empty manifest")
    if paths:
        with ThreadPoolExecutor(args.jobs) as pool:
            return list(pool.map(ordinary, paths))
    data, truth, states = planted(args.seed)
    split = 3*len(data)//4
    r = report("planted", data, split)
    groups, correct = recovery(r["models"][r["best"]], truth, states, data, split)
    r["recovery"] = dict(groups=groups, correct=correct, total=4*(len(states)-split//4))
    return [r, report("shuffled bits", shuffled(data, split), split)]


def sizes(r, name):
    if name in ("ATG11", "xz"):
        return (r.get("train_reference", {}).get(name, 0),
                r.get("test_reference", {}).get(name, 0))
    key = r["best"] if name == "selected" else name
    model = r["models"].get(key, r["models"]["raw"])  # Empty input has only raw.
    return model["bytes"], model["test"]


def table(title, batch):
    print(f'\n{title}\n{"Method":<16}{"Training":>12}{"Held out":>12}')
    for name in ("raw", "independent", "observed", "adjacent", "distance",
                 "contexts", "selected", "ATG11", "xz"):
        train, test = zip(*(sizes(r, name) for r in batch))
        print(f'{name:<16}{sum(train):>12}{sum(test):>12}')


def show_words(r):
    s = r["source"]
    print("  Best single word '{word}' classified {single}/{rows} unseen windows".format(**s))
    print("  Four-means classified {means}/{rows} unseen windows".format(**s))
    if "correct" not in s:
        return
    print("  Largest latent group classified {correct}/{rows} unseen windows".format(**s))
    best = r["models"][r["best"]]
    g = largest_group(best)
    cols = g["cols"]
    for z, files in enumerate(s["held_out_files"]):
        i = z*(len(cols)+1)+1
        probs = zip(g["params"][i:i+len(cols)], cols)
        top = sorted(probs, reverse=True)[:6]
        print(f'  State {z}   ' + '   '.join(
            f'{r["vocab"][j]} {(2*q+1)/512:.0%}' for q, j in top))
        display = ", ".join(f"{Path(p).name} ({n})" for p, n in Counter(files).most_common(3))
        print(f"            {sum(files.values())} held out   {display}")


def show(results):
    for r in results:
        best = r["models"][r["best"]]
        print(f'{r["name"]}   {r["train"]} + {r["test"]} bytes   '
              f'{r["best"]}   width {best["width"]}')
        if "recovery" in r:
            print("  {groups}/4 exact groups, {correct}/{total} unseen state bits".format(
                **r["recovery"]))
        if "source" in r:
            show_words(r)
    if "recovery" in results[0] or "source" in results[0]:
        for r in results:
            table(r["name"], [r])
    else:
        table("All files", results)


def show_trials(results):
    for batch in (results[::2], results[1::2]):
        table(f'{batch[0]["name"]} across {len(batch)} splits', batch)
        scores = [r["source"] for r in batch]
        for key in ("single", "means", "correct"):
            covered = [s for s in scores if key in s]
            hits = sum(s[key] for s in covered)
            rows = sum(s["rows"] for s in covered)
            label = {"single": "Single word", "means": "Four-means", "correct": "Hidden state"}[key]
            if rows:
                print(f"{label:<16}{hits}/{rows} ({hits/rows:.1%}) in {len(covered)} splits")
            else:
                print(f"{label:<16}never selected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="ordinary files (first 16 KiB each)")
    parser.add_argument("--manifest", action="append", type=Path, default=[])
    parser.add_argument("--contrast", nargs=2, metavar=("GLOB_A", "GLOB_B"),
                        help="hide the source of word windows from two collections")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--trials", type=int, default=1,
                        help="repeat --contrast with consecutive seeds")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="include column lists and model parameters")
    args = parser.parse_args()
    if args.contrast and (args.paths or args.manifest):
        parser.error("use --contrast by itself")
    if args.trials < 1 or (args.trials != 1 and not args.contrast):
        parser.error("--trials requires --contrast and a positive count")
    try:
        results = []
        for _ in range(args.trials):
            results.extend(examples(args))
            args.seed += 1
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results))
    elif args.trials > 1:
        show_trials(results)
    else:
        show(results)


if __name__ == "__main__":
    main()
