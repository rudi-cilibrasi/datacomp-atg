# datacomp-atg

**Can the shape of a pattern help compress a file?** `atg` is a small,
experimental lossless compressor that uses geometry to predict bits. It works
on arbitrary binary files, learns as it reads, and fits in [one C++17 source file](atg.cpp).

## Try it

Build with Make and a C++17 compiler. The compressor has no external dependencies.

```sh
make
./atg c README.md demo.atg
./atg d demo.atg restored.md
cmp README.md restored.md
```

A silent `cmp` means the files match. Use fresh output paths each time.
The archive preserves file contents only. Keep your originals while the format is experimental.

**Start with the default (ATG7).** For logs, snapshots, or other files with
repeated sections, try `./atg c --v11 input.bin output.atg`. The decoder
recognizes all eleven formats automatically.

## Where geometry comes in

Suppose three earlier bytes have been useful predictors. Put them at three
corners of a square and look at the same bit in each byte. What belongs in
the fourth corner?

![Two earlier ones form a triangle with the unknown corner. The earlier zero forms a line with it.](docs/square.svg)

For each possible bit, stretch a rubber band around its supporters and the
unknown corner. The score is half the length of the band. The two ones form
a triangle. For the lone zero, the band runs down one side and back.
Move that zero to the diagonal and its score rises, even though it still
has just one vote.

The compressor learns how much to trust the difference between these scores
alongside clues from recent bytes and repeated strings. An
arithmetic coder uses those predictions to spend fewer bits on likely outcomes.
Even a wrong guess decodes exactly.

This scoring rule borrows an idea from
[Arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026).
We also tried [learning which predictor belongs on the diagonal](docs/experiments.md#learning-the-diagonal).
It helped a little on ordinary files, though simple weighted votes did just as well overall.

## What ATG11 adds

ATG11 learns short phrases and then sequences of those phrases. It also keeps
a dictionary across 4 MiB blocks. When a familiar prefix reappears, the
decoder can look up what followed it last time.

![The decoder uses the request prefix to copy id=42 status=200, then changes the last digit to produce id=42 status=204.](docs/recall.svg)

Here, the lookup key is `request` plus the space after it. The decoder copies
all 16 bytes of `id=42 status=200`, then changes the final `0` to `4`.
Both sides learn from the corrected text. The dictionary uses up to about
18 MiB of extra memory and can forget old entries.

## How small are the archives?

These are archive sizes in bytes from two local tests. Smaller is better.

| Input | Default | ATG11 | xz -6 |
| --- | ---: | ---: | ---: |
| [17 ordinary files](holdout.txt), compressed separately | 4,616,248 | **4,569,108** | 4,935,140 |
| Generated logs mixed with edited repeats | 448,628 | **317,821** | 337,740 |

On the ordinary files, ATG11 saved about **1%** over the default. Phrase
prediction accounted for that gain. Only one file crossed a block boundary.
The second test deliberately favors recall by using 256 KiB blocks and
repeating data across a gap. **xz was much faster** on both tests.

## Run your own comparison

Tests need Python 3.9 or newer. Benchmarks also need `xz` on your path.

```sh
make test
python3 bench.py --ordinary                  # repository files
python3 bench.py --ordinary path/to/file     # your own data
python3 bench.py --recall                    # repeats, edits, and unrelated data
```

The benchmark reports size and elapsed time, then checks every decoded file
byte for byte. The [17-file manifest](holdout.txt) lists local system paths.
Use `--ordinary --manifest holdout.txt` if those files are installed.

[Explore the experiments](docs/experiments.md) · [Discovering hidden structure](docs/latent.md) · [Factoring prediction errors](docs/experiments.md#factoring-prediction-errors) · [Stream format](docs/experiments.md#stream-format)
