# Can a compressor discover a document type?

A lossless model saw 32 word-presence bits per window. It had no file names,
source labels or word spellings. In one run it found a state where `patch`,
`problem` and `solution` were almost certain to appear together.

**All 1,104 held-out windows assigned to that state came from Vim version
histories.** The model had never seen those three files.

```mermaid
flowchart LR
    A["32 word-presence bits"] --> B{"Most likely state"}
    B --> C["0 · self, return, none"]
    B --> D["1 · problem, patch, when"]
    B --> E["2 · this, when, with"]
    B --> F["3 · patch, problem, solution, files, test"]
    F --> G["version8.txt · 792"]
    F --> H["version7.txt · 268"]
    F --> I["version5.txt · 44"]
```

The diagram shows a post-hoc inspection of seed 51. The words summarize
each state's probabilities. States 1 and 3 both favor patch notes. State 3
puts much more weight on `files` (92% versus 51%). Other states also contain
version-history windows. This is evidence for a recurring writing template.
The words alone give no reason to infer a deeper semantic category.

## Try it

```sh
make atg latent
python3 latent.py
python3 latent.py --contrast '/usr/lib/python3.12/*.py' '/usr/share/vim/vim91/doc/*.txt'
python3 latent.py --contrast '/usr/lib/python3.12/*.py' '/usr/share/vim/vim91/doc/*.txt' --trials 10
python3 latent.py --manifest holdout.txt --manifest orientation.txt --jobs 4
```

The first example generates its own data. The others use local system
files. Substitute two quoted glob patterns to try other collections.
Add `--json` for the groups, quantized parameters and held-out file counts.
The [driver](../latent.py) uses only the Python standard library.

## What repeated

Each split reserves about a quarter of the files in each collection after
deduplicating by content. Each file supplies nonoverlapping windows of 64
ASCII alphabetic tokens. We randomly mix equal numbers of windows per source,
up to 6,144 each for training and 2,048 each for testing. The 32 most common
words of four or more letters by training window count define the columns.
The lossless input here is **the binary matrix**. The vocabulary is external
and the original text cannot be recovered from the matrix.

After compression selects a model, we take its largest hidden group and
assign each window to its most likely state. For scoring, each state gets
the majority source of its training windows. We do the same for k-means
with four centers and one fixed initialization, and choose the strongest
single word by training accuracy.

| Source prediction on unseen files | Correct windows across seeds 51–60 |
| --- | ---: |
| Best single word | 28,134 / 40,534 (69.4%) |
| k-means | 32,660 / 40,534 (80.6%) |
| Hidden state | 35,133 / 40,534 (86.7%) |

The same files can recur across splits. These are pooled counts from two
local collections. Independently shuffling each column within each split
kept the word frequencies intact. **No shuffled run selected a hidden
state.** The two controls scored 50.1% and 50.0%.

## What the bytes say

Here are sums of complete held-out descriptions, including the model in
each one. ATG11 runs separately as a sequential baseline. The ordinary-file
run used up to the first 16 KiB of each of 29 files, training on roughly
three quarters, aligned to eight bytes.

| Input | Independent bits | Observed parents | Training winner | ATG11 |
| --- | ---: | ---: | ---: | ---: |
| Hidden bits, seed 51 | 4,131 | 2,779 | **2,305** | 3,131 |
| Word matrices, ten splits | 89,879 | **81,448** | 81,834 | 90,670 |
| Ordinary files | 82,253 | 75,805 | 76,374 | **45,409** |

On the word matrices, the search saved 5,748 training bytes over observed
parents, then spent 386 more bytes on unseen windows. Nine splits chose one
group spanning all 32 columns, so the different ways of grouping columns
usually tied. **The word experiment supports hidden-state discovery. It
provides little evidence for a particular distance rule.**

The generated example isolates the grouping question. Each of four random
bits drives eight scattered indicators, with fixed random inversions and
8% independent noise. Without knowing the record width or grouping, the
conditional coding distance recovered all four groups. After aligning state
names on training rows, it recovered 4,090 of 4,096 unseen hidden bits.
Both the adjacency and co-occurrence searches used 2,779 bytes. Inversions
make joint presence unreliable even when two columns predict each other.
After shuffling the columns independently, raw storage won.

## How the search works

[The experiment](../latent.cpp) reuses ATG's arithmetic coder. It explores
a restricted tensor network consisting of separate groups of binary columns.
Each hidden group is a mixture of products with two or four states.

```text
P(group) = sum over z of P(z) × product over fields i of P(bit i | z)
```

The decoder starts each row with the stored prior, predicts a bit by
averaging over states and updates the weights after decoding the bit.
There is no stream of state labels. The arithmetic coder preserves every
bit, including outcomes the model considered unlikely.

1. Try records of 1, 2, 4 and 8 bytes, or fix the width at four for words.
   Bit zero is the low bit of the first byte.
2. Propose groups by balanced splits of adjacent columns and by average
   linkage on two distances. The [conditional coding distance](experiments.md#information-distance-between-predictors)
   uses binary half-count estimates. The NWD-inspired alternative uses
   local context counts. With column frequencies a and b, joint count c
   and N rows, its score is `log(max(a,b)/c) / log(N/min(a,b))`. Undefined
   pairs get a fallback score of 2. These are proxies inspired by NCD and NWD.
3. At each node, serialize independent columns, a greedy forest of observed
   parents, and eligible hidden models. Fit hidden parameters by up to 12 EM
   iterations on up to 2,048 training rows. Each prior weight and conditional
   probability takes one byte. Compare the cheapest group with the
   total cost of its two child partitions and keep the cheaper description.
   Compare the resulting descriptions with raw storage.
4. Choose on training bytes alone. Charge the 14-byte header, column lists,
   parameters, payload lengths and actual arithmetic streams. For held-out
   data, reuse the structure and hidden parameters and start adaptive counts
   afresh. Decode each reported model from its serialized bytes and compare
   the output with the input.

For a custom binary sample, run `./latent 0 12288 < sample.bin` with
12,288 to 65,536 input bytes. The first argument selects automatic width
or a fixed byte width. The second gives the training prefix length, with
zero using the entire input. The tool emits JSON lines. This is an
in-memory diagnostic and leaves ATG archive formats unchanged.

The search can miss relationships invisible in pairs and cannot share a
column across hidden groups. It uses a small probabilistic factorization.
The experiment does not establish a benefit from the geometric scoring rule
in the main compressor.

[More experiments](experiments.md) · [Quick start](../README.md)
