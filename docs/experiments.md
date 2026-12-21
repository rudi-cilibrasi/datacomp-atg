# ATG experiments and stream format

[Back to the quick start](../README.md)

Run the examples from the repository root. The version numbers identify
experiments you can still reproduce with the same executable.

| Topic | Sections |
| --- | --- |
| Running comparisons | [Commands](#using-atg) · [Benchmarks](#comparing-compressors) |
| Geometry | [First two models](#geometry-and-the-first-two-models) · [Selection](#atg3-model-selection) · [Factorization](#atg4-whole-block-experiment) · [Alignment](#atg5-alignment-of-recurring-byte-sequences) |
| Prediction | [Graph](#atg6-prediction-across-blocks) · [Mixer](#atg7-hierarchical-mixing-and-learned-geometry) · [Overlap](#atg8-experiment-with-predictor-overlap) |
| Long-range patterns | [Recall](#atg9-long-range-associative-memory) · [Phrases](#atg10-hierarchical-phrase-prediction) · [Combined model](#atg11-phrases-and-long-range-recall) |
| Learning geometry | [Diagonal placement](#learning-the-diagonal) · [Information distance](#information-distance-between-predictors) · [Eight of 256](#selecting-eight-of-256-predictors) |
| Local structure | [Factoring prediction errors](#factoring-prediction-errors) · [Discovering hidden groups](latent.md) |
| Compatibility | [Stream format](#stream-format) |

## Using atg

Build with make and a C++17 compiler. The codec has no external dependencies.

    make
    ./atg c input.bin input.atg
    ./atg d input.atg restored.bin
    cmp input.bin restored.bin

Omit a path or use - for standard input or output. Named output files must
be new. Only the file contents are preserved. Check the exit status when
streaming because earlier blocks may have been written before a later error.

    ./atg c < input.bin | ./atg d | cmp - input.bin
    ./atg c --plain input.bin plain.atg
    ./atg c --legacy input.bin original.atg
    ./atg c --v2 input.bin version2.atg
    ./atg c --v3 input.bin version3.atg
    ./atg c --factor input.bin experiment.atg
    ./atg c --votes input.bin control.atg
    ./atg c --v5 input.bin version5.atg
    ./atg c --stats-only input.bin statistics.atg
    ./atg c --no-merge input.bin frozen.atg
    ./atg c --v6 input.bin version6.atg
    ./atg c --fixed input.bin fixed.atg
    ./atg c --small input.bin small.atg
    ./atg c --small --fixed input.bin mixer.atg
    ./atg c --v8 input.bin overlap.atg
    ./atg c --independent input.bin independent.atg
    ./atg c --calibrate input.bin calibrated.atg
    ./atg c --v9 input.bin recall.atg
    ./atg c --v9 --small input.bin recall-small.atg
    ./atg c --v10 input.bin phrases.atg
    ./atg c --single input.bin one-level.atg
    ./atg c --v11 input.bin combined.atg

## Comparing compressors

Tests use Python 3.9 or newer. Benchmarks also require xz on PATH.

    make test
    make bench
    python3 bench.py input.bin another-file
    python3 bench.py --ordinary
    python3 bench.py --ordinary input.bin another-file
    python3 bench.py --ordinary --manifest holdout.txt
    python3 bench.py --recall
    python3 bench.py --recall input.bin another-file
    python3 bench.py --phrases
    python3 bench.py --phrases input.bin another-file
    python3 bench.py --phrases --manifest holdout.txt

For ordinary files, `--ordinary` compares these models and single-threaded
xz -6. With no files it uses the main README and the repository's C++ and
Python sources. It sums separate archives, including their headers.

~~~text
  Label   Encoder option    Prediction
  ATG11   --v11             ATG10 with cross-block associative memory
  ATG10   --v10             ATG7 with three levels of learned phrases
  ATG9    --v9              ATG7 with cross-block associative memory
  ATG8    --v8              Calibration using observed predictor overlap
  indep   --independent     Calibration assuming independent successes
  calib   --calibrate       Calibration without predictor groups
  ATG7    --v7 (default)    Original hierarchical mixer
~~~

Compare ATG8 with indep to test whether observing overlap helps. Compare
both with calib to see how much the grouping adds to plain calibration.
All seven models use the same 4 MiB block limit and build on ATG7.
For single-block inputs ATG9 and ATG7 produce identical payloads,
as do ATG11 and ATG10.

Use `--recall` to compare ATG11, ATG10, ATG9 and ATG7 at 256 KiB per
block with xz -6.
Without file arguments the benchmark generates two independent random
blocks, then appends an exact repeat of the first, a shifted and edited
repeat, or unrelated random data. The edited case inserts a six-byte
prefix and flips a bit every 157 bytes. A fourth case, mixed, places
request logs between a random block and a partial edited repeat, then
continues with fresh log records. The dictionary starts empty for
each file.

Use `--phrases` to compare ATG11, ATG10, its single-level control, ATG7 and
single-threaded xz -6. Without file arguments it uses the built-in
examples. The optional `--manifest` argument reads one path per line.
Relative paths start at the manifest's directory. The supplied
[holdout.txt](../holdout.txt) lists the exact local paths used in the ATG10 experiment.
The files depend on the installed packages and are not bundled.
On other systems, supply your own manifest or individual files.

The full benchmark includes earlier models and their controls. To study
ATG7, compare ATG6 with mixer (--small `--fixed`) to measure hierarchical
mixing, then with small (--small) to add the learned square. Compare
small with ATG7 to measure larger blocks. Files up to 256 KiB have the
same block boundaries under both limits.

It checks every decoded file byte for byte. Wall times include
process startup and file I/O and are single runs. Allow temporary disk
space for one archive and one restored file at a time.

The factored column gives the number of ATG4 blocks that used the new
representation divided by the total number of blocks. For example, 0/3
means ATG3 or raw storage won on all three blocks.

The built-in corpus includes the source code, variable-length text records,
repeated and random data, and six synthetic grids.

~~~text
  shared-low-bits   Each column has a fixed low nibble and random high bits.
  shared-high-bits  The nibbles of the first grid are swapped.
  xor-grid          Cell (i,j) is row[i] XOR column[j].
  add-grid          Cell (i,j) is (row[i] + column[j]) modulo 256.
  rank-6            Six random outer products per bit plane, combined by XOR.
  rank-6-noisy      The same grid with one bit flipped in each of 1,000 bytes.
~~~

Compare on your own files before drawing conclusions about compression
in general. Each version changes several predictions together. The gap
between versions measures their combined effect. ATG3 through ATG11 can try
multiple models on structured blocks, so check both size and time.

## Geometry and the first two models

The starting point is the shared-index cost in OpenAI's preprint
[Arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026)
(December 11, 2026).

For a shared index with d possible values at planar sites S, the cost is

    H(S) * log2(d), where H(S) = perimeter(convex hull(S)) / 2.

The paper studies a lower bound on tensor approximation. Using this cost
to choose compression models is a heuristic. The cost has no guaranteed
relationship to the length of the resulting archive.

ATG1 and ATG2 code literal bytes low bit first. The baseline estimates bit
probabilities from the current prefix and up to two preceding bytes. A
separate match predictor can copy the continuation of a repeated four-byte
string. A binary arithmetic coder records copy decisions and literal bits.

The geometry models arrange a block in rows. X is the current byte and
the other three sites have already been decoded.

    NW   N
     W   X

ATG1 groups neighbors with X while their low bits agree. For each next
bit it estimates the cost difference between the two possible extensions
of the group, using H for a binary index. It learns a correction to the
baseline probability from that difference. Once a neighbor disagrees on
one bit, the group loses its evidence for the rest of that byte.

ATG2 also looks for relations on each bit plane independently. For example,
an XOR grid satisfies X XOR W XOR N XOR NW = 0 even when all four bytes
differ. The constraint on a set of bits S can be written as a sum of two
products with a shared binary index t.

    indicator(even parity) = (1/2) sum over t=0,1 of product over i in S
                             of (-1)^(t * bit[i])

This gives a concrete set of sites and a cost H(S) for each parity rule.
ATG2 tests every subset of W, N and NW as an XOR prediction for X. It
also tests (W + N - NW) modulo 256 to capture additive grids with carries.
The additive predictor uses the same four-site cost per bit as a heuristic.

1. Choose a width. Sample up to 255 complete squares at each width. For
   each bit and rule, measure (fraction correct - fraction wrong)^2. This
   also detects consistently inverted bits. Subtract the better score of
   the constant and west-only predictors and divide by H. Sum the best
   positive gain on each plane and discount the unpredicted first row.

2. Learn while coding. Each bit plane tracks the error rate for each rule
   and mixes its predictions with the baseline and ATG1 probabilities.
   After a bit, multiply each weight by the probability it assigned to
   that outcome and normalize. Restore a small weight to every predictor,
   favoring smaller hulls, so a rule can recover when the data changes.
   At row and column boundaries, use the ATG1 prediction.

3. Reconstruct. Both sides update the same integer counts and weights
   from bits already coded. The stream carries the width, without any
   trained tables. Each possible bit has a nonempty arithmetic interval,
   so even an incorrect prediction decodes exactly.

## ATG3 model selection

ATG3 uses ATG2's width search. It always tries the context model below.
When the sampled layout score is at least 0.75 (750 in the integer code),
it also tries ATG2 on the same block and keeps the smaller payload. The
threshold is a heuristic to limit work. Regular text records can score
highly while still compressing better with the context model. The decoder
only runs the selected model.

The context model makes three changes.

1. When a four-byte sequence recurs, examine up to four previous positions
   in its hash bucket. Prefer the longest matching history, up to 16 bytes.
   Learn the chance that the next byte matches using the history length
   or current copy length, the distance and whether the byte repeats.

2. Code literals high bit first. If a copy failed, its high bits can still
   be useful until the first disagreement. Use the hull cost difference
   for neighbors sharing the high bits so far. Also test each neighbor
   directly and the four-corner XOR and modular predictions.

3. Combine these signals with bit counts for histories of zero through
   three bytes, bytes two through four positions back and the north byte.
   An online logistic model adjusts their weights after each bit. Separate
   weights are kept for each bit position and for different amounts of
   history evidence. The calculations use fixed-point integers throughout.

## ATG4 whole-block experiment

Use `--factor` to try storing the structure of a block explicitly. It
compares the complete candidate payloads with the ATG3 winner for each
block. All headers have the same size, so the result cannot be larger
than ATG3. Searching takes extra encoding time even if every block falls
back to ATG3. This experiment still uses ATG3 as its baseline.

Arrange the bytes in rows and split them into eight binary matrices.
Represent each matrix M using shared row patterns V, selectors U and
an exact residual E. All operations here are over the two-element field.

    M[i,j] = E[i,j] XOR (XOR over t of U[i,t] AND V[t,j])

For example, six patterns on a 251 by 257 plane need 6 * (251 + 257)
bits for the selectors and patterns. If E is zero on every plane, the
eight planes together need 3,048 bytes for factors plus format overhead.

The connection to ATG is the index t shared between row and column
factors. Place them one unit apart. An exact rank-r decomposition on
this cut has shared-index cost log2(r). For widths from 32 to 1,024 with
at least 32 complete rows, estimate the ranks on a sampled 32 by 32
submatrix. Minimize the product of the eight ranks (count zero as one),
equivalent to minimizing the sum of their logarithms. This is a search
heuristic. Rank on the sample can underestimate rank on the whole plane,
and a low score need not give the shortest file.

The encoder tries this width and the ATG3 width. At the latter, a layout
score of at least 0.75 also triggers two trials that store the first row
and first column once. Interior entries are expressed as differences from
their row and column anchors using XOR or arithmetic modulo 256. For the
additive version the encoder stores X[i,j] - X[i,0] - X[0,j] + X[0,0].

For each plane, take a nonzero row as a pattern and use its first set
bit's column as the selector. XOR the pattern into the selected rows and
repeat up to 16 times. Choose the stopping point by the size of the factors
plus a binary entropy estimate for the remainder. Store every remaining
bit with an adaptive binary coder unless the remainder is all zero.
Only the encoder uses the entropy estimate. Decoding is integer-only.

The rank-6 examples deliberately favor this representation. On the built-in
clean example, the sampled rank search found the width of 257 and produced
3,082 bytes including headers. With the ATG3 width alone, the experiment
fell back to 64,531 bytes. Using the sum of sampled ranks instead of their
product gave the same size on both rank-6 examples. These tests show the
value of finding a low-rank layout. They do not establish an advantage
for the specific ATG cost function.

## ATG5 alignment of recurring byte sequences

Ordinary files often repeat phrases or records at irregular distances.
ATG5 keeps ATG3's grid and builds additional squares from earlier bytes
that might predict the next byte. Both sides find the same positions
from the decoded history, so no offsets are stored in the archive.

For each square, the current byte occupies one corner. The first reference
gets the diagonal corner because it has the greatest two-site cost. The
other references occupy the two adjacent corners. The cost for a group
of references always includes the current corner.

* Track the three most recently successful copy distances, newest first.
  A distance keeps pointing into the earlier passage as the current
  position advances. It can remain useful after a copy has failed.
* Also find earlier occurrences of the last three, two and one bytes.
  Use the byte that followed each occurrence. The three-byte lookup
  verifies the bytes after hashing and can miss a displaced entry.

For a literal bit, group the references by their proposed bit. The
difference between the two half-perimeters is an input to the ATG3
mixer. Compute this with several minimum lengths of matching history,
both with and without requiring the high bits of the current byte to
agree. The mixer learns how much weight each signal deserves.

For a copy decision, first estimate the chance of a miss using the
agreement of the recent copy distances with the proposed byte. Then
check up to three other occurrences of the same four-byte sequence,
newest first. Learn a correction from the costs of the agreeing and
disagreeing groups, the initial probability and whether a copy is in
progress. For example, when the same text has ended in several different
digits, the model can learn to spend fewer bits on a failed copy.

Use `--votes` to isolate the new geometric weighting. It uses the same
references and learning rules, replacing H for the new squares with
2/3 times the number of supporting references. The maximum score remains
2. Both variants retain the earlier ATG3 geometry and ATG2 fallback.
Compare ATG5 with `--v3` to measure the whole change and with `--votes` to
measure the extra effect of the half-perimeter. The new lookups and
larger mixer cost processing time, and sizes can increase on some files.

## ATG6 prediction across blocks

ATG6 keeps ATG5's geometry and learns from earlier blocks in two ways.
First, consecutive blocks using the ordinary model share their literal
counts and mixer weights. Second, a graph learns from every byte in the
file. A pattern can influence a prediction arbitrarily far downstream.
The graph has finite capacity and can forget patterns. Exact copies
still refer only to bytes in the current 256 KiB block.

Each state predicts one bit and has a successor for each possible bit.
The initial 255 states represent all partial prefixes of one byte.
For each literal bit, the mixer gets one extra input, the current state's
log odds. Both sides then follow the actual bit, most significant first.
They follow the same transitions for copied bytes. The arithmetic coder
still transmits the information needed to correct every prediction.

A state with several incoming paths may mix different patterns. Once one
edge has at least four observations and its destination has at least four
more than that, split off a clone for that edge. The clone inherits both
successors and a proportional share of the counts. This lets the same
byte prefix lead to different predictions depending on earlier bytes.

The graph holds at most 524,288 states. When full, it looks for states
whose two labelled successors match exactly and whose smoothed next-bit
probabilities fall in the same one of 16 bins. This is a local heuristic
inspired by bisimulation. It gives no guarantee that the states will
behave identically after future learning. A hash collision can hide a
candidate, but both edges and the bin must match before pooling counts.
The codec redirects all edges and the current state to the surviving
representatives. It waits at least 2,097,152 bits between scans. With
32-bit indices the graph takes up to 6 MiB plus 6 MiB during a scan.

The encoder trains the graph during its ordinary coding trial. If a raw
or ATG2 grid block wins, the decoder feeds its restored bytes to the
graph. Both sides discard the ordinary literal statistics at that point.
Copy positions, grid neighbors and the four-byte context start fresh in
every block. ATG6 blocks must be decoded in order.

Use `--v5` for independent blocks. Compare it with `--stats-only` to measure
sharing literal statistics, then with `--no-merge` to measure adding the
graph. At capacity `--no-merge` keeps learning counts on a fixed graph.
Compare it with `--v6` to isolate the effect of merging and reusing
states. Smaller files may never fill the graph.

## ATG7 hierarchical mixing and learned geometry

ATG7 keeps the predictive graph and adds a second level to the mixer.
The shared weights still depend on the bit position and the available
context evidence. A second set of weights specializes the same inputs
for each preceding byte and bit position. Both levels start each bit
with the same input vector. The coder adds their scores before converting
the result to a probability. Both levels learn from the resulting error,
with the specialized weights taking half the step of the shared ones.

For example, a record might copy a field 16 bytes back after one marker
and 32 bytes back after another. The new square learns which distances
to use for each possible preceding byte. It looks at 24 distances from
2 to 256 bytes. After coding a literal, it credits every available
distance whose earlier byte matched exactly. It halves that context's
scores every 128 literals to adapt to changes in the file.

Before coding the next literal, take the three highest scoring available
distances for its context, breaking ties in favor of shorter distances.
Ignore zero scores. Put the strongest reference on the diagonal and the
others at the adjacent corners. For each bit, the mixer gets three inputs
from this square.

* The difference between the half-perimeters supporting zero and one.
* The same difference using only references that match the bit prefix.
* The learned log odds given the preceding byte, the diagonal byte and
  the bit prefix. A bounded hash table holds these counts.

The encoder and decoder select the same sites from earlier bytes.
ATG7 sends no positions. `--fixed` omits all three new inputs and retains
the earlier geometry. The learned scores, counts and mixer weights carry
across consecutive ordinary blocks. Raw and ATG2 blocks clear these
statistics, while the graph continues to learn from all bytes.

The 48,000-byte example in test_learned_square uses the two markers
described above. ATG7 used 20,060 bytes and `--fixed` used 27,076 bytes.
That example deliberately favors the learned square. The effect on
ordinary files is smaller and can go either way. On a local sample of
JSON, XML, a TrueType font, Bash and Git it saved 17,777 bytes in total.
On a second sample of a C header, HTML, PDF and plain and gzipped release
notes it cost 1,593 bytes. These comparisons measure the whole square,
including the learned counts. They do not isolate the hull formula.

The default block limit is 4 MiB. This extends the range of exact copies
and reduces how often block-local tables start over. It also increases
buffering and can delay output on a pipe. `--small` restores the 256 KiB
limit. Even with larger blocks, exact copies stay within a single block.
ATG7 requires sequential decoding, just like ATG6.

## ATG8 experiment with predictor overlap

Use `--v8` to learn which predictors succeed together. The experiment
keeps ATG7's mixer and learns a separate correction to its probability
for each literal bit. The mixer continues training on its original
prediction. Copies and grid blocks use the existing coding rules.

For each combination of preceding byte and bit position, keep 32 recent
outcomes for each of eight predictors. These are the global count, the
one-, two- and three-byte contexts, the byte two positions back, the
north neighbor, the graph and the learned square's diagonal context.
Positive evidence votes for zero, negative for one. A correct vote sets
a hit. A wrong vote, an abstention or an unused history slot has no hit.

Use the Hamming distance between hit masks as the distance between two
predictors. The origin is an empty hit mask. For predictors A and B,
the half-perimeter of the triangle with the origin is

    (hits(A) + hits(B) + distance(A, B)) / 2 = hits(A OR B).

Two voters with 16 hits each therefore score 16 if they were correct
on exactly the same bits, or 32 if their successes were disjoint.
`--independent` estimates 24 in both cases. It estimates the second
voter's additional hits by multiplying its hit rate by the number of
misses of the first voter, rounding to the nearest integer.

For each proposed bit value, anchor the triangle at the voter with the
most hits, breaking ties in predictor order. Choose the second voter
that adds the most coverage. A lone voter contributes its hit count.
An empty group contributes zero. These triangles are evaluated separately
and require no global planar embedding of the eight predictors.

Subtract the one score from the zero score. The difference selects
one of 17 groups. `--calibrate` always uses the middle group. Within
each group, separate counts track the actual bits by bit position and
65 ranges on the mixer's log-odds scale. Interpolate these counts with
the original probability at a prior weight of 32. Update the counts and
hit masks only after coding the bit. The decoder can then repeat each
decision exactly. Raw and ATG2 blocks reset calibration along with the
other literal statistics.

Across the two five-file samples described above, ATG7 produced
4,293,231 bytes. Calibration alone used 4,282,399 bytes. Measured
overlap used 4,280,489 bytes and the independence estimate used
4,280,024. Most of the gain came from calibration. Measuring overlap
cost 465 bytes relative to assuming independence, so ATG8 remains
an opt-in experiment. Test on your own inputs with bench.py `--ordinary`.

## ATG9 long-range associative memory

Use `--v9` to let ATG7 copy from earlier blocks. The predictive graph
continues to learn from every byte. A separate dictionary stores actual
byte sequences. An entry can survive an arbitrarily long gap if other
data leaves its slot alone. Eviction limits what can be recovered.

After each completed block, including raw and grid blocks, sample
continuations at offsets 8, 136, 264 and so on. Store the next 128 bytes,
or the remaining bytes if fewer are available. Skip tails shorter than
16 bytes. Use a 64-bit fingerprint of the preceding 32 bytes as a key.
The first entry has just eight bytes of history, so it uses those bytes
directly. The longer context helps distinguish repeated record headers.

Each key selects one of 32,768 sets, each with four slots. Refresh an
existing key or replace the least recently inserted key in a full set.
A collision can lose an opportunity. The encoder checks every proposed
copy against the actual input before using it. The dictionary holds at
most 16 MiB of continuations and uses about 2 MiB for the index with
32-bit unsigned integers.

The encoder looks for these keys at every eligible position in the new
block. It accepts a continuation when at most four bytes differ, stopping
at the block boundary. Common keys can generate many unsuccessful copy
predictions. The encoder enables recall only when matches cover at least
eight bytes per successful key lookup on average, including lookups
whose continuations differ too much. This heuristic can miss some
opportunities or increase the size of a block.

When recall is enabled, both sides compute keys from decoded bytes.
Try the long key when available, falling back to the eight-byte key on
a miss. Immediately after a copy, use only the key from the original
stored suffix. This lets edits in the last 32 bytes preserve the chain.
A key hit triggers a coded copy decision. A rejection continues with
ordinary ATG7 coding. An accepted copy needs no offset or length. The
decoder obtains both from the dictionary and the block boundary.

A second decision distinguishes exact and patched copies. A patch list
starts with a two-bit count minus one. Each entry carries a seven-bit
position followed by a nonzero XOR difference. Positions strictly increase.
The count and positions use low bit first with equal probabilities. The
differences use high bit first with learned prefix counts. Both sides
update the graph with the restored bytes and cancel any
local copy in progress. The dictionary stays unchanged within the block.

On the built-in `--recall` benchmark, ATG9 used 524,359 bytes for the
exact repeat and 526,447 for the edited repeat. ATG7 used 785,737 and
785,861 respectively. Both used 786,489 for the unrelated input.
ATG9 remains opt-in because it requires extra memory and an encoder
scan, and many files have little repetition across block boundaries.
In a separate test, a 256 KiB random sequence survived a 20 MiB gap of
zeros. The zeros used very few keys. A gap with many distinct keys can
evict earlier entries much sooner.

## ATG10 hierarchical phrase prediction

Use `--v10` to learn recurring sequences online. ATG10 adds three phrase
levels to ATG7. `--single` uses only the first level. Both keep ATG7's
geometry, local copies and predictive graph. Neither uses ATG8 calibration
or the ATG9 dictionary.

The first level consumes bytes. At each level the parser looks up the
current phrase extended by the new symbol. If the extension is known,
the phrase grows. Otherwise the parser registers the extension, sends
the completed phrase to the next level as a symbol, and starts a new
phrase with the incoming symbol. At eight symbols the phrase is full.
The next symbol starts a new phrase. A phrase can therefore represent
up to 8, 64 or 512 original bytes at successive levels.

For example, after seeing A followed by B, the first level can recognize
AB as one phrase on a later pass. A higher level can then learn sequences
such as AB followed by CD. Boundaries depend on previous observations.
Both sides see the same byte stream, including bytes from local copies.
No dictionary, phrase boundaries or phrase IDs go into the archive.

The phrases affect two decisions.

* For each literal bit, each level adds a log-odds input to the mixer.
  Counts depend on the current phrase, the bit prefix and the lengths of
  open phrases at lower levels. This distinguishes positions inside a
  higher-level pattern without requiring all the inner symbols to match.
* For a proposed copy, each level refines ATG7's probability of success.
  It uses the current phrase, the previous byte, whether a copy is in
  progress and one of eight ranges of the original probability. Counts
  at each level interpolate with the preceding estimate at weight eight.

The parser advances after decoding each byte. Consecutive ordinary
blocks share phrase state. Raw and grid blocks clear it with the other
literal statistics. Each level has 65,536 dictionary entries and bounded
tables for bit and copy counts, about 1.75 MiB total per level. A
32-bit fingerprint identifies a phrase. Collisions can affect prediction
quality. All actual copy bytes still come from ATG7's verified history.

The model was selected on the earlier five-file development sample and
then tested on 17 different files totaling 14,847,945 bytes. Each file
was compressed separately and decoded byte for byte. The local paths
are in [holdout.txt](../holdout.txt).

    Model            Total archive bytes
    ATG10                      4,569,108
    single                     4,589,851
    ATG7                       4,616,248
    xz -6                      4,935,140

ATG10 saved 1.02% over ATG7 and 0.45% over single. It beat ATG7 on
14 files, tied on one and increased the PDF and JPEG sizes. The Python
executable contributed 34,703 of the 47,140 bytes saved over ATG7.
Excluding it, ATG10 saved 0.47% over ATG7. The additional tables and
processing cost make ATG10 an opt-in experiment.

## ATG11 phrases and long-range recall

Use `--v11` to combine ATG10's three phrase levels with ATG9's dictionary.
When a dictionary copy succeeds, both sides apply any patches first.
Each restored byte then advances the phrase parser, predictive graph
and rolling history once. This lets the phrase model use the edited
sequence when predicting the bytes that follow. If a copy fails, coding
continues with ATG10's local copies and literals.

Phrase state carries across ordinary coded blocks, including those with
recall enabled. Raw and grid blocks clear the phrase and literal statistics.
The graph and long-range dictionary still learn from those blocks.

The built-in `--recall` benchmark gave these archive sizes in bytes.

    Input          ATG11       ATG10        ATG9        ATG7       xz -6
    exact        524,359     786,024     524,359     785,737     525,040
    edited       526,447     786,152     526,447     785,861     526,624
    unrelated    786,489     786,489     786,489     786,489     786,528
    mixed        317,821     448,085     318,541     448,628     337,740

ATG11 tied ATG9 on the exact, edited and unrelated cases. On mixed,
recall saved 130,264 bytes over ATG10 and phrase prediction saved 720
bytes over ATG9. On the same 17 ordinary files used to evaluate ATG10,
ATG11 and ATG10 both used 4,569,108 bytes. Only one file exceeded the
4 MiB block limit. ATG11 remains opt-in because the dictionary adds up
to about 18 MiB and an extra scan for matches across blocks.

## Learning the diagonal

Which earlier byte should sit diagonally across from the byte being coded?
ATG11 normally puts the highest-ranked reference there. Use `--orient` to
try three placements and learn how much to trust each one.

    ./atg c --orient input.bin oriented.atg
    ./atg d oriented.atg restored.bin
    python3 bench.py --orientation --manifest holdout.txt
    python3 bench.py --orientation --manifest orientation.txt

Each placement gives the diagonal to a different rank in three groups
at once. These groups use recent copy distances, matching suffixes and
the learned byte distances from ATG7. The other two corners are symmetric.
The alternative placements can read the learned square's diagonal counts
without updating them. If a candidate is missing, its corner is empty and
the original count prediction stays in use.

For each literal bit, the mixer estimates the probability under all three
placements. The arithmetic coder uses their weighted average. Once the bit
is known, each weight is multiplied by the probability its placement gave
the observed bit, then the weights are normalized. This rewards lower
ideal coding cost, measured as minus the base-two logarithm of the
probability. Both sides do this online with integers. The archive stores
no placement choices.

Weights start at 1/2, 1/4 and 1/4. After each update, 1/256 of the mixture
returns to those starting weights so it can recover after a change in the
data. Each preceding byte and bit position gets its own weights, about
24 KiB total. They reset with the literal statistics. The underlying mixer
still trains on the original placement. Copy decisions, the row layout
and the other predictors keep their existing rules.

### Results and controls

The first column of sizes repeats the [17-file sample](../holdout.txt).
The second uses [12 additional files](../orientation.txt) set aside before
trying the models. Values are total archive bytes for separate files.

| Scoring rule | Placement | Encoder | 17 files | 12 files |
| --- | --- | --- | ---: | ---: |
| Half-perimeter | Original | `--v11` | 4,569,108 | 2,796,328 |
| Half-perimeter | Fixed mixture | `--blend` | 4,570,546 | 2,796,491 |
| Half-perimeter | Learned mixture | `--orient` | 4,566,971 | 2,795,383 |
| Additive votes | Original | `--weighted-fixed` | 4,567,687 | 2,794,047 |
| Additive votes | Learned mixture | `--weighted` | 4,566,722 | 2,793,622 |

The additive controls give the diagonal 828 points and each side 586.
This keeps approximately the same diagonal-to-side ratio and the same
maximum score of 2,000. Only the three groups of literal predictions
change. Geometry is still used elsewhere in the compressor.

Learning beat the fixed mixture on 26 files and tied on three. Compared
with ordinary ATG11 it saved 3,082 bytes (0.042%) overall, with 22 wins,
four losses and three ties. Learning also saved 1,390 bytes under additive
scoring. The learned additive model beat the learned geometric model by
2,010 bytes overall. Two PDFs accounted for a 3,135-byte advantage that
outweighed a 1,125-byte loss across the other 27 files.

The results support adapting the placement on this sample. They give
little reason to prefer the half-perimeter formula. On `/usr/bin/make`,
median encoding time across six local runs rose from 279 ms with `--v11`
to 378 ms with `--orient`. Decoding rose from 281 ms to 397 ms. These
models remain opt-in.

## Information distance between predictors

If two predictors say nearly the same thing, should we keep the weaker
one or replace it with a more independent signal? The [distance
diagnostic](../distance.cpp) tests that decision on future bits while
decoding ordinary ATG11 archives. It leaves the compressor unchanged.

    make atg distance
    ./distance 1024 --demo
    ./atg c --v11 input.bin | ./distance 1024
    python3 bench.py --distance 1024 --manifest holdout.txt --manifest orientation.txt

The demo supplies a strong signal twice and a weaker independent signal.
The target is the XOR of the two distinct signals. The individual ranking
picks the duplicate. The distance rule recovers the complementary pair.

### How the test works

The diagnostic observes ATG8's eight count-based predictions and the
three phrase predictions before each literal bit updates their counts.
It groups their log odds into five symbols, from strongly favoring one
through neutral to strongly favoring zero. The boundaries for strong
evidence are ±1 bit of log odds.

Each bit position has its own sequence of windows. After 256, 1,024 or
4,096 literals, freeze the choice of two signals for the next window.
Repeat using only the most recent complete window for selection. The
first window trains the rules. The final partial window is scored if
there was a complete training window. Copies, raw blocks and grid blocks
do not supply observations.

For a sequence of symbols X, C(X) is its ideal sequential coding cost
with an initial half count per symbol (the Krichevsky–Trofimov estimator).
C(X given Y) uses a separate count table for each symbol of Y. The
dissimilarity is inspired by normalized compression distance.

    d(X,Y) = min(1, max(C(X given Y), C(Y given X)) / max(C(X), C(Y)))

The calculation measures redundancy in these quantized signals. It uses
conditional counts directly and makes no metric guarantee. The tree
joins the nearest clusters using average pairwise distance and records
the height where each pair of signals first shares a cluster.

All rules start with the signal that best compressed the target bits
in the training window. A signal's gain is the number of bits it saved
over unconditional coding. The rules differ in how they choose a partner.

| Rule | Partner selection |
| --- | --- |
| top | Highest remaining individual gain |
| disagree | Discount positive gain by multiplying it by the fraction of unequal symbols |
| distance | Multiply positive gain by information distance from the first signal |
| tree | Multiply positive gain by the pair's merge height |
| joint | Lowest training cost for the target conditioned on the pair |

Each pair predicts the target with a binary half-count model for each
combination of symbols. It starts with the training counts and updates
after every observed test bit. The report counts changed choices, wins
and losses against `top` per bit position and window.

### What the distances predicted

The table gives **ideal cost in bits** for the next windows on the same
29 files. Two files used raw storage throughout, leaving 27 scored files.
Window sizes have different warm-up lengths, so compare within each row.

| Literals | Top | Disagree | Distance | Tree | Joint |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 61,193,669 | 61,333,403 | 61,117,206 | **61,115,046** | 61,662,428 |
| 1,024 | 60,007,379 | 60,069,506 | **59,833,679** | 59,851,162 | 59,990,650 |
| 4,096 | 59,714,980 | 59,696,088 | 59,486,570 | 59,509,059 | **59,464,747** |

At 1,024 literals, distance beat individual ranking on 24 of 27 files
and saved 0.29% across the pair models. Python and Perl executables
contributed about 72% of that gain. The hierarchy had no consistent
advantage over direct distances.

### Does it help the full mixer?

The diagnostic also tests a Bayesian mixture of each pair with the live
ATG11 probability. Both start with equal weight in each bit position and
window. After each bit, weights follow the likelihood of the observations
so far. A control replaces the pair with a fair coin that always predicts
both bits with probability 1/2.

| Literals | ATG11 alone | With top pair | With distance pair | With fair coin |
| ---: | ---: | ---: | ---: | ---: |
| 256 | **50,835,205** | 51,002,528 | 51,002,118 | 50,946,404 |
| 1,024 | 50,742,516 | 50,693,297 | 50,693,384 | **50,668,606** |
| 4,096 | 50,422,799 | 50,316,421 | 50,316,563 | **50,313,816** |

Only two PDFs and a gzip file improved with the fair coin at 1,024
literals. This agrees with the [verbatim bypass experiment](#factoring-prediction-errors).
Distance helped pick a pair in isolation. The results give little reason
to add that pair to ATG11. These estimates omit other coding decisions,
headers and arithmetic rounding, so they cannot be read as archive sizes.

## Selecting eight of 256 predictors

Can we skip most of the forecasts in a large model while keeping its
predictive value? The [sparse diagnostic](../sparse.cpp) records one
window at a time in memory. Replay uses the same forecasts for every
selection rule. Profiling also runs each rule separately, skips inactive
forecasts and checks that the scores reproduce the replay.

    make atg sparse
    python3 bench.py --sparse
    python3 bench.py --sparse-profile --manifest holdout.txt --manifest orientation.txt
    ./atg c --v11 input.bin | ./sparse distance

The diagnostic observes literals during ATG11 decoding. Both modes still
run the existing decoder and check its block checksums. The Python driver
also verifies a separate byte-for-byte round trip.

### The candidate bank

The history below counts literal bytes. Skipped copies still influence
the underlying ATG11 graph and phrase signals.

| Candidates | Forecast |
| ---: | --- |
| 64 | Literal at each lag from 1 through 64 |
| 64 | XOR and modular predictions from three corners at 32 even widths from 2 to 64 |
| 64 | Linear extrapolation and XOR of two earlier values at lags d and 2d for d from 1 to 32 |
| 32 | Eight most recent continuations for each suffix length from 1 through 4, using bounded hash tables |
| 32 | Graph or one of three phrase predictions, backing off at weak bits to one of eight power-of-two lags |

Missing history starts at zero. A weak bit has less than one bit of
absolute log odds. Each binary forecast gets a separate half-count model
for the actual bit given its forecast, at each of the eight bit positions.

### Selection and replay

Each window starts with 256 exploration literals coded at the ATG11
cost. All candidates run during exploration. The sparse rules choose
eight using only those observations and keep them for the next 3,840
literals or until the file ends. Selection pools the eight bit positions
to measure gains in half-count coding cost over unconditional prediction.

* `random` samples without replacement from a fixed seed.
* `top` picks the largest individual gains.
* `distance` discounts each positive gain by multiplying it by the
  smallest information distance to a selected forecast. It uses the
  binary version of the conditional code distance above. Incremental
  updates require 1,764 comparisons per selection instead of all 32,640.
* `conditional` greedily picks the candidate that minimizes the cost
  of the target given the joint binary forecasts of the growing set.

For scoring, each expert keeps its exploration counts and updates them
on subsequent bits. Within each bit position, experts start the test
portion with equal weight. The diagnostic computes the ideal cost of
their Bayesian mixture from their sequence likelihoods. The `bank bits`
column includes exploration and that mixture. The `with ATG11` column
adds a second Bayesian mixture, giving the bank and ATG11 equal prior
weight. The coin control uses a 50/50 predictor in place of the bank.
Each new window resets these counts and weights. The literal history
and ATG11 state continue normally.

### Results on ordinary files

The [17-file](../holdout.txt) and [12-file](../orientation.txt) samples
contained 10,648,767 observed literals. Of these, 9,980,153 fell after
exploration. Ordinary ATG11 cost 50,869,007 ideal literal bits. The table
excludes copy decisions, headers and arithmetic rounding. The diagnostic
does not write a new archive.

| Rule | Bank bits | With ATG11 | Candidate evaluations |
| --- | ---: | ---: | ---: |
| All 256 | 66,735,617 | 50,771,350 | 2,726,084,352 |
| Random eight | 73,261,595 | 50,775,790 | 251,006,408 |
| Top eight | 66,939,733 | 50,770,297 | 251,006,408 |
| Information distance | 66,966,097 | 50,770,267 | 251,006,408 |
| Conditional gain | 67,130,356 | 50,769,958 | 251,006,408 |
| Fair coin | — | **50,768,174** | 0 |

The sparse schedules cut candidate evaluations by a factor of 10.86.
Counts exclude the shared decoder, history maintenance and selection
work. The benchmark reports the fraction of the full bank's improvement
over ATG11 retained by each mixture, or `n/a` if the full bank lost.
Even random selection retained 95.45% on this sample.

Distance saved only 29 ideal bits over individual ranking with ATG11.
The standalone bank cost 26,364 more bits with distance than with
individual ranking. Removing the two PDFs erased every mixture's gain
over ATG11. The evidence favors simple ranking if a small bank is
needed and gives little reason to add this bank to the compressor.

### Measured cost of skipping forecasts

Each standalone rule reproduced the replay scores on all 29 files.
Times below sum one local wall-clock run per file, with the order of
the rules rotated across files. Peak resident memory is the largest
per-process value reported by GNU time. Treat small differences as noise.

| Decoder run | Seconds | Peak MiB |
| --- | ---: | ---: |
| Ordinary ATG11 | 22.09 | 43.2 |
| All 256 | 38.26 | 44.8 |
| Random eight | 25.99 | 44.6 |
| Top eight | 27.35 | 44.6 |
| Information distance | 27.09 | 44.6 |
| Conditional gain | 35.41 | 44.8 |

Distance ran 1.41 times as fast as the full bank, below the 3× target.
The shared decoder accounts for much of the time. All standalone rules
reserve the same 1 MiB forecast buffer. These are decoder-side diagnostic
times. Encoding still uses ordinary ATG11.

## Factoring prediction errors

Can a good predictor expose simple algebraic structure in its mistakes?
The [probe](../probe.cpp) prices this idea without adding an archive
format. It reports estimated archive sizes and never writes an archive.

    make probe
    python3 bench.py --probe 4096
    python3 bench.py --probe 4096 path/to/file
    python3 bench.py --probe 4096 --manifest holdout.txt --manifest orientation.txt

The first benchmark uses synthetic controls. Choose 1024, 4096 or 16384
literal bytes per tile. The full search can take several minutes.

### What the probe measures

Start from ordinary ATG11. Leave local copies, cross-block recall and
patches in place. Gather the remaining literal bytes in order within
each block. A tile can span gaps where ATG11 copied data. Try ATG4's
binary matrix factorization on three versions of the same tile.

| Column | Input to the factorizer |
| --- | --- |
| `direct` | Literal bytes as they appear in the input |
| `errors` | One bit per prediction, 1 when the mixer's more likely bit was wrong, 0 otherwise. Ties predict zero. |
| `delta` | Difference from the previous literal modulo 256, starting each tile at zero |

Each trial tests widths 16, 32, 64, 128 and 256 with at least eight rows,
plus a width chosen by ATG4's sampled rank search when available.
The factorizer can also use zero terms and simply code the bit planes.

* `planes` allows all three inputs but forces zero factor terms.
* `combined` chooses among all three inputs and allows factorization.
* `bypass` separately tries storing selected literals verbatim.

The last four columns count the tiles considered, tiles selected by
`combined`, selected tiles using at least one factor term, and directory
bytes for that plan. Run `./probe 4096 < input.bin` to see counts for
each plan.

The probe shortlists a tile when its encoded payload plus an eight-byte
directory entry beats the bytes emitted while coding its literal bits.
Each entry budgets two bytes each for tile index, literal count, source
and width together, and payload length. A modified block also pays two
bytes for the entry count and tile size. This estimate assumes spare
layout bits can flag a directory and a reset of the literal statistics.

Arithmetic coding can move byte boundaries. The probe therefore re-encodes
the remaining stream for each shortlisted plan, including all copy flags
and patches. It keeps a plan only if the complete block beats ATG11,
including its raw and grid alternatives. It decodes the chosen payloads
and checks the reconstructed block byte for byte. Later blocks start in
the same state as ATG11. The search is greedy and can miss combinations.

### Positive controls

The 4 KiB example hides a rank-six grid by taking cumulative sums modulo
256. The archive estimate fell from 4,121 bytes with ATG11 to 3,750
with direct factorization and 817 with differences. In a separate
[test fixture](../test.py), a 256-byte input was constructed to make
the mixer's mistakes form a rank-three grid. Factoring those mistakes
reduced 279 bytes to 145. Neither direct factorization nor plain bit
planes improved that fixture. Both examples deliberately plant structure.

### Ordinary files

Across the same [17](../holdout.txt) and [12](../orientation.txt) files,
ATG11 used 7,365,436 bytes for 22,183,141 input bytes. The table gives
estimated archive bytes including headers and directory costs. Each row
uses one tile size throughout. The three searches revisit the same files.

| Tile size | Tiles tested | Planes only | Factors allowed | Verbatim bypass |
| ---: | ---: | ---: | ---: | ---: |
| 1 KiB | 10,713 | 7,365,309 | 7,365,309 | 7,360,677 |
| 4 KiB | 2,688 | 7,358,318 | 7,358,318 | 7,352,954 |
| 16 KiB | 687 | 7,354,640 | 7,354,640 | 7,353,502 |

No winning tile used a factor term. The best estimate came from storing
391 tiles of literals verbatim at 4 KiB, saving 12,482 bytes (0.17%).
Two PDFs contributed 12,091 of those bytes. This suggests a small benefit
from bypassing the mixer on hard regions of otherwise compressible files.
The search found no benefit from local factorization on this sample.

## Stream format

The default encoder writes ATG7. Use `--v11` for phrases with recall,
`--v10` for phrase prediction alone,
`--v9` for long-range recall, `--v8` for the overlap experiment,
`--v6` for ATG6, `--v5` or `--votes` for ATG5, `--factor` for ATG4, `--v3` for
ATG3, `--v2` for ATG2 or `--legacy` or `--plain` for ATG1. The decoder reads
all eleven versions. Older decoders need a version they support.

ATG6 through ATG11 follow the four-byte magic with a model byte.
AT10 and AT11 avoid ambiguity with ATG1 and its first block length.
The columns below give the encoder option for each byte value.

~~~text
  Magic    0         1                2              3             4
  ATG6     --v6      --no-merge       --stats-only   reserved      reserved
  ATG7     --v7      --fixed          reserved       reserved      reserved
  ATG8     --v8      --independent    --calibrate    reserved      reserved
  ATG9     --v9      reserved         reserved       reserved      reserved
  AT10     --v10     --single         reserved       reserved      reserved
  AT11     --v11     --orient         --blend        --weighted    --weighted-fixed
~~~

Older ATG11 decoders accept only model byte 0. Use `--v11` for those readers.

For ATG7 through ATG11, `--small` changes only where the encoder ends blocks,
so it needs no flag.

Each block has four little-endian uint32 fields followed by the payload.

    original length | payload length | layout | CRC-32 of original bytes

ATG7 through ATG11 allow up to 4 MiB per block. Earlier versions allow 256 KiB.
A zero original length ends the stream with no further fields. Equal
lengths indicate a verbatim block with layout 0.
A shorter payload is arithmetic coded. The layout stores the row width.
In ATG3 through ATG11, bit 31 marks an ATG2 payload. In ATG4, bit 30 marks
a factored payload. In ATG5, bit 29 marks a `--votes` payload. In ATG9
and ATG11, bit 28 enables recall from earlier blocks for this coded block.
These flags are mutually exclusive. Clear them to read
the width. Width 0 disables the grid. Positive widths range from 2 through
min(1024, original length / 4).

Factored payloads start with a two-bit transform (0 direct, 1 XOR, 2
modular), followed by any anchor bytes in input order. Planes run from
low to high with a zero-padded final row. Each carries a five-bit term
count, then the pattern and selector bits for each term, a residual
presence bit and the optional residual in row order. Fixed-width fields
are coded low bit first with equal probabilities. The checksum covers
the original unpadded block.

Memory use is bounded independently of file length. The encoder stores a
block verbatim if coding doesn't shrink it, so the maximum overhead is
9 bytes per file for ATG6 through ATG11 (8 for earlier versions) plus
16 bytes per block.
The decoder checks block lengths, the arithmetic endpoint, checksums
and the end marker. The format is experimental. Keep your originals.
