// Experimental lossless byte compressor. See docs/experiments.md for the model and format.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

using Byte = uint8_t;
using Bytes = std::vector<Byte>;
using Error = std::runtime_error;
constexpr unsigned block_size = 256 * 1024;
constexpr unsigned large_block = 4 * 1024 * 1024;
constexpr unsigned scale = 65536;
enum class Mode { plain, legacy, adaptive, context, aligned, votes };
constexpr uint32_t votes_flag = 1u << 29;
constexpr uint32_t recall_flag = 1u << 28;
constexpr uint32_t grid_flag = 1u << 31;

// A mask selects west (1), north (2), and northwest (4) in the unit
// square. Include the current site in every hull. Half-perimeters x 1000.
constexpr int hull[] = {0, 1000, 1000, 1707, 1414, 1707, 1707, 2000};

// Seven nonempty subsets of the preceding corners, the empty subset
// (bit frequency), and an additive relation on the full square.
using Predictions = std::array<unsigned, 9>;

Predictions predict(unsigned west, unsigned north, unsigned nw) {
    return {0, west, north, west ^ north, nw, west ^ nw, north ^ nw,
            west ^ north ^ nw, (west + north - nw) & 255};
}

// Map each bit to its own byte so one addition counts all eight planes.
constexpr auto spread = [] {
    std::array<uint64_t, 256> table{};
    for (unsigned x = 0; x < 256; ++x)
        for (int k = 0; k < 8; ++k)
            table[x] |= uint64_t((x >> k) & 1) << (8 * k);
    return table;
}();

// Score excess squared correlation per unit of shared-index cost.
// The empty and west-only masks provide a width-independent baseline.
int layout_score(const std::array<uint64_t, 9> &errors, int samples) {
    int score = 0;
    for (int k = 0; k < 8; ++k) {
        int gain = 0, base = 0;
        for (int m = 0; m < 9; ++m) {
            int bias = 2 * int((errors[m] >> (8 * k)) & 255) - samples;
            int power = bias * bias;
            if (m < 2) base = std::max(base, power);
            else gain = std::max(gain, (power - base) * 1000 / hull[std::min(m, 7)]);
        }
        score += gain;
    }
    return score * 1000 / (samples * samples);
}

struct Layout {
    unsigned width;
    int score;
};

Layout layout(const Bytes &data, Mode mode) {
    unsigned best = 2;
    int best_score = -1;
    const unsigned n = data.size();
    for (unsigned w = 2; w <= std::min(1024u, n / 4); ++w) {
        unsigned squares = (n / w - 1) * (w - 1);
        // Cap at 255 to prevent carries between packed counters.
        unsigned samples = std::min(squares, mode == Mode::legacy ? 256u : 255u);
        std::array<uint64_t, 9> errors{};
        int score = 0;
        for (unsigned j = 0; j < samples; ++j) {
            // Spread samples across rows without locking onto a fixed period.
            unsigned s = samples == squares ? j : (uint64_t(j * 2654435761u) * squares >> 32);
            unsigned i = (s / (w - 1) + 1) * w + 1 + s % (w - 1);
            if (mode != Mode::legacy) {
                auto guesses = predict(data[i-1], data[i-w], data[i-w-1]);
                for (unsigned m = 0; m < guesses.size(); ++m)
                    errors[m] += spread[guesses[m] ^ data[i]];
                continue;
            }
            // ATG1 scores the hull of each group of equal low bits.
            unsigned a = data[i] ^ data[i-1], b = data[i] ^ data[i-w];
            unsigned c = data[i] ^ data[i-w-1];
            for (unsigned mask = 1; mask < 256; mask = 2 * mask + 1) {
                unsigned group = !(a & mask) + 2 * !(b & mask) + 4 * !(c & mask);
                if (!group) break;
                score += hull[group];
            }
        }
        if (mode != Mode::legacy) {
            // The first row has no north neighbor.
            score = uint64_t(layout_score(errors, samples)) * (n - w) / n;
        } else {
            score /= samples;
        }
        if (score > best_score) {
            best = w;
            best_score = score;
        }
    }
    return {best, best_score};
}

// Binary counts, interpolated with a less specific prediction.
struct Counts {
    uint16_t zero = 0, one = 0;

    unsigned predict(unsigned prior, unsigned weight) const {
        return (zero * scale + weight * prior) / (zero + one + weight);
    }
    void learn(bool bit) {
        ++(bit ? one : zero);
        rescale();
    }
    void rescale() {
        if (zero + one >= 16384) {
            zero /= 2;
            one /= 2;
        }
    }
};

struct Slot {
    uint32_t key = 0;
    Counts counts;

    Counts &lookup(uint32_t id) {
        if (key != id) *this = {id, {}};
        return counts;
    }
};

struct Model {
    std::array<Counts, 256> global{};
    std::vector<Counts> previous = std::vector<Counts>(65536);
    std::vector<Slot> longer = std::vector<Slot>(1 << 19);
    Counts geometry[8][17][32]{}; // bit position, cost difference, prior bucket

    Counts &context(uint32_t history, unsigned prefix) {
        uint32_t key = history * 257 + prefix;
        return longer[(key * 2654435761u) >> 13].lookup(key);
    }
};

// Inclusive binary arithmetic interval. Emit common leading bytes and
// finish with the four bytes of the lower endpoint.
struct Coder {
    Bytes &packed;
    bool decoding;
    size_t pos = 0;
    uint32_t lo = 0, hi = UINT32_MAX, value = 0;

    Coder(Bytes &stream, bool decode) : packed(stream), decoding(decode) {
        if (decoding) {
            for (int j = 0; j < 4; ++j) transfer();
        }
    }
    void finish() {
        if (decoding) {
            if (pos != packed.size() || value != lo) throw Error("invalid arithmetic stream");
        } else {
            for (int j = 0; j < 4; ++j) transfer();
        }
    }
    void transfer() {
        if (decoding) {
            if (pos == packed.size()) throw Error("short arithmetic stream");
            value = (value << 8) | packed[pos++];
        } else {
            packed.push_back(lo >> 24);
        }
        lo <<= 8;
        hi = (hi << 8) | 255;
    }
    bool code(bool bit, unsigned p_zero) {
        p_zero = std::clamp(p_zero, 1u, scale - 1);
        uint32_t mid = lo + (uint64_t(hi - lo) * p_zero >> 16);
        if (decoding) bit = value > mid;
        if (bit) lo = mid + 1;
        else hi = mid;
        while ((lo ^ hi) < (1u << 24)) transfer();
        return bit;
    }
    unsigned literal(unsigned value, unsigned bits) {
        unsigned out = 0;
        for (unsigned j = 0; j < bits; ++j)
            out |= unsigned(code((value >> j) & 1, scale / 2)) << j;
        return out;
    }
};

// One mixture per bit plane. Each relation learns how often its predicted
// bit needs flipping. The last two experts are plain and ATG1 probabilities.
struct Plane {
    Counts errors[9]{};
    uint32_t weight[11]{};

    // Prefer short wires when the evidence is weak. Keep a small share
    // for every predictor so it can recover after a change in the data.
    static unsigned share(int m) {
        if (m >= 9) return 128;
        if (m == 0) return 16;
        return 16000 / hull[std::min(m, 7)];
    }
    Plane() {
        for (int m = 0; m < 11; ++m) weight[m] = share(m);
    }

    bool code(Coder &coder, bool bit, unsigned k, const Predictions &guesses,
              unsigned plain, unsigned spatial) {
        unsigned prob[11];
        for (int m = 0; m < 9; ++m) {
            unsigned p = errors[m].predict(scale / 2, 1);
            prob[m] = ((guesses[m] >> k) & 1) ? scale - p : p;
        }
        prob[9] = std::clamp(plain, 1u, scale - 1);
        prob[10] = std::clamp(spatial, 1u, scale - 1);
        uint64_t sum = 0;
        unsigned total = 0;
        for (int m = 0; m < 11; ++m) {
            sum += uint64_t(weight[m]) * prob[m];
            total += weight[m];
        }
        bit = coder.code(bit, sum / total);

        // Bayesian update. Normalize the observed likelihoods to 2^20
        // using a shared reciprocal with 24 fractional bits.
        uint64_t likelihood = bit ? uint64_t(total) * scale - sum : sum;
        uint64_t norm = (1ull << 44) / likelihood;
        for (int m = 0; m < 11; ++m) {
            unsigned q = bit ? scale - prob[m] : prob[m];
            weight[m] = (uint64_t(weight[m]) * q * norm >> 24) + share(m);
            if (m < 9) errors[m].learn(bit ^ ((guesses[m] >> k) & 1));
        }
        return bit;
    }
};

// ATG5 places three earlier continuations at corners of a unit square.
// The first (most recent or longest) gets the diagonal, the largest
// two-site cost. The control gives each vote equal weight on the same scale.
constexpr int votes[] = {0, 667, 667, 1333, 667, 1333, 1333, 2000};
using Positions = std::array<unsigned, 3>;

// For each group, score all its sites and then just the ones still
// matching the literal prefix. The diagonal has mask bit 4.
void square_features(int *x, const Positions &bytes, const unsigned *masks,
                     unsigned groups, unsigned shift, unsigned prefix, const int *cost) {
    unsigned ones = 0, agree = 0;
    for (unsigned j = 0; j < 3; ++j) {
        unsigned site = 4u >> j;
        if ((bytes[j] >> shift) & 1) ones |= site;
        if (((256 + bytes[j]) >> (shift + 1)) == prefix) agree |= site;
    }
    for (unsigned j = 0; j < groups; ++j) {
        unsigned m = masks[j];
        x[j] = (cost[m & ~ones] - cost[m & ones]) / 64;
        m &= agree; // Only sites still sharing the current bit prefix.
        x[j+groups] = (cost[m & ~ones] - cost[m & ones]) / 48;
    }
}

struct Witnesses {
    Positions gaps{}, bytes{};
    unsigned masks[4]{};

    // Maintain distinct successful copy distances, newest first.
    void remember(unsigned gap) {
        if (gaps[0] == gap) return;
        if (gaps[1] != gap) gaps[2] = gaps[1];
        gaps[1] = gaps[0];
        gaps[0] = gap;
    }

    // Retain different sets of sites depending on how many bytes of
    // immediately preceding history must agree with the current position.
    void prepare(const Bytes &data, unsigned i, bool suffixes) {
        std::fill_n(masks, 4, 0);
        for (unsigned j = 0; j < 3; ++j) {
            if (!gaps[j]) continue;
            unsigned p = i - gaps[j], n = 0, site = 4u >> j;
            bytes[j] = data[p];
            while (n < 4 && p > n && data[p-n-1] == data[i-n-1]) ++n;
            if (!suffixes || n >= 3) masks[0] |= site;
            if (n >= 1) masks[1] |= site;
            if (n >= 2) masks[2] |= site;
            if (n >= 4) masks[3] |= site;
        }
    }

    void features(int *x, unsigned shift, unsigned prefix, const int *cost) const {
        square_features(x, bytes, masks, 4, shift, prefix, cost);
    }
};

// ATG10 builds phrases online. Each level takes symbols from below,
// extends a known phrase or learns a new extension and emits the old
// phrase. Fingerprints are predictive contexts, never copy sources.
struct PhraseLevel {
    std::vector<uint32_t> dictionary = std::vector<uint32_t>(1 << 16);
    std::vector<Slot> bits = std::vector<Slot>(1 << 17);
    std::vector<Slot> flags = std::vector<Slot>(1 << 16);
    uint32_t current = 0, context = 0;
    unsigned length = 0;

    // Unsigned wraparound is intentional. Zero marks an empty entry.
    static uint32_t join(uint32_t a, uint32_t b) {
        uint32_t h = a * 2654435761u + b;
        h = (h ^ (h >> 16)) * 2246822519u;
        return h ? h : 1;
    }

    // Zero means the phrase is still growing.
    uint32_t push(uint32_t symbol) {
        if (length && length < 8) {
            uint32_t pair = join(current, symbol);
            auto &entry = dictionary[pair >> 16];
            if (entry == pair) {
                current = pair;
                ++length;
                return 0;
            }
            entry = pair;
        }
        uint32_t previous = current;
        current = symbol;
        length = 1;
        return previous;
    }

    Counts &prediction(unsigned prefix) {
        uint32_t key = context * 257 + prefix;
        return bits[(key * 2654435761u) >> 15].lookup(key);
    }
};

struct Phrases {
    static constexpr int max_levels = 3;
    std::vector<PhraseLevel> levels;

    void observe(Byte byte) {
        uint32_t symbol = unsigned(byte) + 1;
        for (auto &level : levels) {
            symbol = level.push(symbol);
            if (!symbol) break;
        }
    }

    // A higher phrase can span several lower-level symbols. Encode the
    // lengths of the open phrases below it as base-nine digits (0..8).
    void prepare() {
        unsigned position = 0;
        for (auto &level : levels) {
            level.context = PhraseLevel::join(level.current, position);
            position = position * 9 + level.length;
        }
    }

    // Refine ATG7's estimate from short to long contexts. All levels
    // select their cells using the original probability, before coding.
    bool copy_miss(Coder &coder, bool miss, unsigned p, Byte prev, bool continuing) {
        unsigned group = (p >> 13) + 8 * continuing;
        Counts *cells[max_levels];
        for (unsigned j = 0; j < levels.size(); ++j) {
            auto &level = levels[j];
            uint32_t key = (level.current * 257 + prev) * 17 + group;
            cells[j] = &level.flags[(key * 2654435761u) >> 16].lookup(key);
            p = cells[j]->predict(p, 8);
        }
        miss = coder.code(miss, p);
        for (unsigned j = 0; j < levels.size(); ++j) cells[j]->learn(miss);
        return miss;
    }
};

struct Alignment {
    Phrases *phrases = nullptr;
    const int *cost;
    Witnesses copies, suffixes;
    std::vector<Positions> last;
    Counts flags[6][128]{}, refined[2][6][6][16]{};

    explicit Alignment(Mode mode) : cost(mode == Mode::aligned ? hull :
                                          mode == Mode::votes ? votes : nullptr) {
        if (cost) last.resize(65536);
    }

    // The other square uses the last occurrences of the three-, two-
    // and one-byte suffixes. Check the three-byte hash for collisions.
    void locate(const Bytes &data, unsigned i, uint32_t history) {
        for (unsigned n = 1; n <= 3 && n <= i; ++n) {
            unsigned key = history & ((1u << (8 * n)) - 1);
            if (n == 3) key = (key * 2654435761u) >> 16;
            unsigned &pos = last[key][n-1];
            bool valid = pos && (n < 3 || !memcmp(&data[i-n], &data[pos-n], n));
            suffixes.gaps[3-n] = valid ? i - pos : 0;
            pos = i;
        }
    }

    bool miss(Coder &coder, const Bytes &data, unsigned i, unsigned source, unsigned index,
              bool continuing, const std::array<unsigned, 4> &positions) {
        unsigned support = 0;
        for (unsigned j = 0; j < 3; ++j) {
            unsigned gap = copies.gaps[j];
            if (gap && data[i-gap] == data[source]) support |= 4u >> j;
        }
        Counts &flag = flags[cost[support] / 400][index];
        unsigned prior = flag.predict(scale / 2, 1);

        // Calibrate the copy probability using other occurrences of the
        // same four bytes. Exclude the source so it cannot vote for itself.
        unsigned same = 0, different = 0, site = 4;
        for (unsigned pos : positions) {
            if (!pos || pos == source || memcmp(&data[pos-4], &data[i-4], 4)) continue;
            if (data[pos] == data[source]) same |= site;
            else different |= site;
            if (!(site >>= 1)) break;
        }
        Counts &adjust = refined[continuing][cost[same] / 400][cost[different] / 400][prior >> 12];
        unsigned p = adjust.predict(prior, 6);
        bool miss = data[i] != data[source];
        bool missed = phrases ? phrases->copy_miss(coder, miss, p, data[i-1], continuing)
                              : coder.code(miss, p);
        adjust.learn(missed);
        flag.learn(missed);
        if (!missed) copies.remember(i - source);
        return missed;
    }
};

// ATG3 tries up to four previous continuations. Rank them by the length of
// their common history, using only bytes the decoder already has.
struct Matcher {
    std::vector<std::array<unsigned, 4>> recent{size_t(1 << 16)};
    Counts flags[128]{};
    unsigned run = 0, source = 0;
    int hint = -1;

    bool copy(Coder &coder, Bytes &data, unsigned i, uint32_t history, bool context, Alignment &links) {
        hint = -1;
        if (i < 4) return false;
        auto &positions = recent[(history * 2654435761u) >> 16];
        unsigned best = 0;
        if (!run) {
            for (int j = 0; j < (context ? 4 : 1); ++j) {
                unsigned pos = positions[j];
                if (!pos || memcmp(&data[pos-4], &data[i-4], 4)) continue;
                unsigned len = 4;
                while (context && len < 16 && pos > len && data[pos-len-1] == data[i-len-1])
                    ++len;
                if (len > best) {
                    source = pos;
                    best = len;
                }
            }
        }
        auto earlier = positions;
        positions = {i, positions[0], positions[1], positions[2]};
        if (!best && !run) return false;

        unsigned index = std::min(run, 15u);
        if (context) {
            index = run ? 12 + index : best - 4;
            if (i - source < 256) index += 32;
            if (data[source] == data[i-1]) index += 64;
        }
        bool miss;
        if (links.cost) {
            miss = links.miss(coder, data, i, source, index, run != 0, earlier);
        } else {
            Counts &flag = flags[index];
            miss = coder.code(data[i] != data[source], flag.predict(scale / 2, 1));
            flag.learn(miss);
        }
        if (miss) {
            hint = data[source];
            run = 0;
            return false;
        }
        data[i] = data[source++];
        ++run;
        return true;
    }
};

// Integer approximations to log2(2*count+1) in sixteenths and the inverse
// log-odds function in 1/64 steps. Both sides build identical tables.
struct Tables {
    Byte log_count[16384]{};
    uint16_t probability[2049]{};

    Tables() {
        for (int i = 1; i < 16384; ++i) {
            int x = 2 * i + 1, n = 0;
            while ((2 << n) <= x) ++n;
            log_count[i] = 16 * (n - 1) + ((16 * x) >> n);
        }
        uint64_t odds = 1 << 20;
        for (int i = 0; i <= 1024; ++i) {
            probability[1024-i] = std::max<uint64_t>(1, (1ull << 36) / ((1 << 20) + odds));
            probability[1024+i] = scale - probability[1024-i];
            odds = (odds * 66250 + 32768) >> 16; // Multiply by about 2^(1/64).
        }
    }
};

const Tables tables;

int evidence(Counts c) {
    return std::clamp(tables.log_count[c.zero] - tables.log_count[c.one], -128, 128);
}

// ATG6 learns a finite-state source one bit at a time. Each state has
// two labelled edges and counts for the next bit. The initial graph is
// the binary prefix tree of a byte with all leaves returning to its root.
enum class History : Byte { merged, frozen, stats, reset };

struct Graph {
    struct Node {
        unsigned next[2]{};
        Counts counts;
        unsigned bucket() const { return counts.predict(scale / 2, 1) >> 12; }
    };
    static constexpr unsigned limit = 1 << 19;
    std::vector<Node> nodes;
    unsigned current = 0, cooldown = 0;
    bool merging;

    explicit Graph(bool merge) : merging(merge) {
        nodes.reserve(limit);
        nodes.resize(255);
        for (unsigned i = 0; i < 127; ++i)
            for (unsigned b = 0; b < 2; ++b) nodes[i].next[b] = 2*i + 1 + b;
    }

    // A conservative local approximation to probabilistic bisimulation.
    // Only pool states with identical labelled successors and similar
    // predictions. Compare against the snapshot, never the pooled counts.
    void compact() {
        std::vector<unsigned> index(2 * limit, limit), remap(limit);
        for (unsigned i = 0; i < nodes.size(); ++i) {
            const Node &n = nodes[i];
            unsigned bin = n.bucket();
            unsigned hash = n.next[0] * 2654435761u + n.next[1] * 2246822519u + bin;
            unsigned &rep = index[hash % index.size()];
            if (rep != limit && nodes[rep].next[0] == n.next[0] &&
                nodes[rep].next[1] == n.next[1] && nodes[rep].bucket() == bin) {
                remap[i] = rep;
            } else {
                rep = remap[i] = i;
            }
        }

        // Representatives precede their duplicates, so we can pack the
        // graph in place while converting old IDs to new IDs.
        unsigned kept = 0;
        for (unsigned i = 0; i < nodes.size(); ++i) {
            if (remap[i] == i) {
                remap[i] = kept;
                nodes[kept++] = nodes[i];
            } else {
                remap[i] = remap[remap[i]];
                Counts &c = nodes[remap[i]].counts;
                c.zero += nodes[i].counts.zero;
                c.one += nodes[i].counts.one;
                c.rescale();
            }
        }
        nodes.resize(kept);
        for (auto &n : nodes)
            for (auto &edge : n.next) edge = remap[edge];
        current = remap[current];
        cooldown = 4 * limit; // Bound work even if few states matched.
    }

    int prediction() const { return evidence(nodes[current].counts); }

    void observe(bool bit) {
        if (cooldown) --cooldown;
        else if (merging && nodes.size() == limit) compact();
        Node &from = nodes[current];
        unsigned &edge = from.next[bit];
        // Split a shared successor once this path and the other paths
        // both have support. Transfer a proportional share of its counts.
        unsigned hits = bit ? from.counts.one : from.counts.zero;
        if (hits >= 4 && nodes.size() < limit) {
            Node &to = nodes[edge];
            unsigned total = to.counts.zero + to.counts.one;
            if (total >= hits + 4) {
                Node clone = to;
                clone.counts.zero = (hits * to.counts.zero + total / 2) / total;
                clone.counts.one = hits - clone.counts.zero;
                to.counts.zero -= clone.counts.zero;
                to.counts.one -= clone.counts.one;
                edge = nodes.size();
                nodes.push_back(clone);
            }
        }
        // A snapshot used by the probe may have lost the constructor's
        // spare capacity. Reacquire the node after a possible reallocation.
        nodes[current].counts.learn(bit);
        current = nodes[current].next[bit];
    }

    void observe_byte(Byte byte) {
        for (int shift = 7; shift >= 0; --shift) observe((byte >> shift) & 1);
    }
};

// Learn a square from byte distances. Compare only earlier literals
// following the same byte. The most reliable site gets the diagonal.
struct LearnedSquare {
    static constexpr unsigned distances[] = {
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 28, 32, 48, 64, 96, 128, 256
    };
    std::vector<Slot> pairs = std::vector<Slot>(1 << 18);
    uint16_t score[256][std::size(distances)]{};
    unsigned ages[256]{};
    Positions sites{};
    unsigned mask = 0;

    void select(const Bytes &data, unsigned i, Byte prev) {
        int best[3]{};
        mask = 0;
        for (unsigned k = 0; k < std::size(distances) && distances[k] <= i; ++k) {
            int s = score[prev][k];
            if (s <= best[2]) continue;
            int j = 2;
            while (j && s > best[j-1]) {
                best[j] = best[j-1];
                sites[j] = sites[j-1];
                --j;
            }
            best[j] = s;
            sites[j] = data[i - distances[k]];
        }
        for (unsigned j = 0; j < 3; ++j)
            if (best[j]) mask |= 4u >> j;
    }

    void learn(const Bytes &data, unsigned i, Byte prev) {
        if (++ages[prev] % 128 == 0)
            for (auto &s : score[prev]) s /= 2;
        for (unsigned k = 0; k < std::size(distances) && distances[k] <= i; ++k)
            if (data[i] == data[i - distances[k]]) ++score[prev][k];
    }

    static unsigned pair_key(Byte prev, unsigned site, unsigned prefix) {
        return (unsigned(prev) << 16) | (site << 8) | prefix;
    }

    // Alternate placements may consult the diagonal table but must not
    // evict the primary placement's counts on a hash collision.
    int alternate(unsigned j, Byte prev, unsigned prefix) const {
        unsigned key = pair_key(prev, sites[j], prefix);
        const Slot &slot = pairs[(key * 2654435761u) >> 14];
        return slot.key == key ? evidence(slot.counts) : 0;
    }

    Counts *features(int *x, unsigned shift, unsigned prefix, Byte prev, const int *cost) {
        if (!mask) return nullptr;
        square_features(x, sites, &mask, 1, shift, prefix, cost);
        // Learn the next bit given the previous byte, the byte at the
        // chosen diagonal and the prefix decoded so far.
        unsigned key = pair_key(prev, sites[0], prefix);
        Counts &pair = pairs[(key * 2654435761u) >> 14].lookup(key);
        x[2] = evidence(pair);
        return &pair;
    }
};

enum class Mixing {
    legacy, fixed, learned, geometry, independent, calibrated, recall, phrases, single, combined,
    orient, blend, weighted, weighted_fixed
};

constexpr Mixing models8[] = {Mixing::geometry, Mixing::independent, Mixing::calibrated};
constexpr Mixing models11[] = {
    Mixing::combined, Mixing::orient, Mixing::blend, Mixing::weighted, Mixing::weighted_fixed
};

bool is_atg11(Mixing mixing) {
    return std::find(std::begin(models11), std::end(models11), mixing) != std::end(models11);
}

bool is_atg8(Mixing mixing) {
    return mixing == Mixing::geometry || mixing == Mixing::independent || mixing == Mixing::calibrated;
}

// ATG8 compares predictors by *which* recent bits they got right. The
// distance between two sites is the Hamming distance of their hit masks.
// Together with the all-zero origin they form a triangle. Its half-
// perimeter is (|a| + |b| + |a XOR b|)/2, exactly |a OR b|.
struct PredictorGeometry {
    // Global and 1/2/3-byte contexts, second byte, north, graph, diagonal.
    static constexpr unsigned inputs[] = {0, 1, 2, 3, 4, 7, 32, 35};
    static constexpr unsigned count = std::size(inputs);
    uint32_t hits[count]{};

    // Count bits in parallel in 2-bit fields, then nibbles, then bytes.
    static unsigned population(uint32_t x) {
        x -= (x >> 1) & 0x55555555u;
        x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
        return (((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24;
    }

    // For each side anchor the triangle at its strongest voter and
    // choose the second voter giving the largest additional coverage.
    int support(const int *x, bool independent) const {
        unsigned best[2]{}, anchor[2]{count, count}, extra[2]{};
        for (unsigned i = 0; i < count; ++i) {
            int vote = x[inputs[i]];
            if (!vote) continue;
            unsigned side = vote < 0;
            unsigned n = population(hits[i]);
            if (n > best[side]) {
                best[side] = n;
                anchor[side] = i;
            }
        }
        for (unsigned i = 0; i < count; ++i) {
            int vote = x[inputs[i]];
            unsigned side = vote < 0;
            if (!vote || !best[side] || i == anchor[side]) continue;
            // The statistical control estimates the extra hits from
            // marginal success rates, assuming independent outcomes.
            unsigned gain = independent ? (population(hits[i]) * (32 - best[side]) + 16) / 32
                                        : population(hits[i] & ~hits[anchor[side]]);
            extra[side] = std::max(extra[side], gain);
        }
        return int(best[0] + extra[0]) - int(best[1] + extra[1]);
    }

    void learn(const int *x, bool bit) {
        for (unsigned i = 0; i < count; ++i) {
            int vote = x[inputs[i]];
            hits[i] = (hits[i] << 1) | (vote && (vote < 0) == bit);
        }
    }
};

// Use the support difference to calibrate the ATG7 probability. The
// mixer still trains against its own unadjusted prediction.
struct Calibration {
    std::vector<PredictorGeometry> relations;
    std::vector<Counts> cells;
    bool independent;

    explicit Calibration(Mixing mixing) : independent(mixing == Mixing::independent) {
        if (mixing != Mixing::calibrated) relations.resize(256 * 8);
        cells.resize(8 * 17 * 65);
    }

    bool code(Coder &coder, bool bit, unsigned context, const int *x, unsigned index) {
        auto *geometry = relations.empty() ? nullptr : &relations[context];
        int margin = geometry ? geometry->support(x, independent) : 0;
        // Round [-32,32] into 17 groups. The 65 probability groups
        // are uniformly spaced on the mixer's log-odds scale.
        unsigned group = (margin + 34) / 4;
        unsigned shift = context % 8;
        Counts &cell = cells[(shift * 17 + group) * 65 + index / 32];
        bit = coder.code(bit, cell.predict(tables.probability[index], 32));
        cell.learn(bit);
        if (geometry) geometry->learn(x, bit);
        return bit;
    }
};

// The three placements put the first, second or third reference on the
// diagonal (mask bits 4, 2 and 1). A square's only asymmetric case is a
// single supporting reference. The linear control adds individual votes
// with the same diagonal/side ratio and the same maximum score.
constexpr int rotations[][8] = {
    {0, 1000, 1414, 1707, 1000, 1707, 1707, 2000},
    {0, 1414, 1000, 1707, 1000, 1707, 1707, 2000}
};
constexpr int weighted_votes[][8] = {
    {0, 586, 586, 1172, 828, 1414, 1414, 2000},
    {0, 586, 828, 1414, 586, 1172, 1414, 2000},
    {0, 828, 586, 1414, 586, 1414, 1172, 2000}
};

struct Orientation {
    unsigned weight[3] = {scale / 2, scale / 4, scale / 4};

    bool code(Coder &coder, bool bit, const unsigned p[3], bool adapt) {
        uint64_t total = 0;
        for (unsigned j = 0; j < 3; ++j) total += uint64_t(weight[j]) * p[j];
        bit = coder.code(bit, (total + scale / 2) / scale);
        if (!adapt) return bit;

        // Multiplying by the observed likelihood is equivalent to paying
        // -log2(likelihood) bits. Share 1/256 back to the prior so a
        // placement can recover when the file changes.
        if (bit) total = uint64_t(scale) * scale - total;
        for (unsigned j = 1; j < 3; ++j) {
            unsigned likelihood = bit ? scale - p[j] : p[j];
            unsigned post = (uint64_t(weight[j]) * likelihood * scale + total / 2) / total;
            weight[j] = (255 * post + scale / 4 + 128) / 256;
        }
        weight[0] = scale - weight[1] - weight[2];
        return bit;
    }
};

#ifdef ATG_PROBE
// Only the diagnostic build intercepts ATG11 literal bits. Copy flags,
// patch lists and the ATG4 payloads always use the ordinary coder.
bool probe_literal(Coder &coder, bool bit, unsigned p);
#endif
#ifdef ATG_OBSERVE
void observe_prediction(unsigned shift, const int *x, unsigned p, bool bit);
#endif

// ATG3 combines local bit relations with statistics from past byte contexts.
// A positive input favors zero. Weights adapt separately for each bit and
// for how much evidence the longer contexts have accumulated.
struct Mixer {
    static constexpr int features = 36 + Phrases::max_levels;
    Phrases phrases;
    std::optional<Calibration> calibration;
    using Weights = std::array<int, features>;
    Weights weights[8][16]{};
    std::vector<Weights> local;
    std::vector<Orientation> orientations;
    Mixing mixing;
    std::optional<LearnedSquare> square;
    std::vector<Counts> spaced;
    std::vector<Slot> triples;

    Mixer(bool enabled, Mixing mixing) : mixing(mixing) {
        if (!enabled) return;
        if (mixing != Mixing::legacy) local.resize(256 * 8);
        if (is_atg8(mixing)) calibration.emplace(mixing);
        if (mixing == Mixing::orient || mixing == Mixing::blend || mixing == Mixing::weighted)
            orientations.resize(256 * 8);
        if (mixing == Mixing::phrases || is_atg11(mixing))
            phrases.levels.resize(Phrases::max_levels);
        if (mixing == Mixing::single) phrases.levels.resize(1);
        if (mixing != Mixing::legacy && mixing != Mixing::fixed) square.emplace();
        spaced.resize(4 * 65536);
        triples.resize(1 << 17);
        for (auto &plane : weights)
            for (auto &w : plane) {
                w[0] = 50000;
                w[1] = 20000;
                w[2] = 22000;
                w[3] = 24000;
            }
    }

    bool code(Coder &coder, bool bit, unsigned shift, uint32_t history, unsigned prefix,
              Counts base, Counts prev, Counts pair, const Predictions &g, bool full,
              int delta, int &hint, const Alignment &links, Graph *graph) {
        uint32_t key = (history << 8) | prefix;
        Counts &triple = triples[(key * 2654435761u) >> 15].lookup(key);
        unsigned bytes[] = {(history >> 8) & 255, (history >> 16) & 255, history >> 24, g[2]};
        Counts *offset[4];
        int x[features] = {evidence(base), evidence(prev), evidence(pair), evidence(triple)};
        for (int j = 0; j < 4; ++j) {
            offset[j] = &spaced[(256 * j + bytes[j]) * 256 + prefix];
            x[4+j] = evidence(*offset[j]);
        }
        x[8] = delta / 64;
        if (full) {
            // Constant, three wires, four-site XOR and modular addition.
            constexpr int masks[] = {0, 1, 2, 4, 7, 8};
            for (int j = 0; j < 6; ++j)
                x[9+j] = (g[masks[j]] >> shift) & 1 ? -12 : 12;
        }
        // A rejected copy can still have the right high bits.
        if (hint >= 0) x[15] = (hint >> shift) & 1 ? -32 : 32;

        bool additive = mixing == Mixing::weighted || mixing == Mixing::weighted_fixed;
        const int *cost = additive ? weighted_votes[0] : links.cost;
        if (cost) {
            links.copies.features(x + 16, shift, prefix, cost);
            links.suffixes.features(x + 24, shift, prefix, cost);
        }
        unsigned state = (prev.zero + prev.one != 0) + 2 * (pair.zero + pair.one != 0)
                       + 4 * (triple.zero + triple.one != 0) + 8 * (pair.zero && pair.one);
        auto &w = weights[shift][state];
        if (graph) x[32] = graph->prediction();
        Counts *diagonal = square ? square->features(x + 33, shift, prefix, history & 255, cost) : nullptr;
        unsigned context = (history & 255) * 8 + shift;
        auto &levels = phrases.levels;
        Counts *phrase[Phrases::max_levels];
        for (unsigned j = 0; j < levels.size(); ++j) {
            phrase[j] = &levels[j].prediction(prefix);
            x[36+j] = evidence(*phrase[j]);
        }
        int inputs = square ? 36 + levels.size() : graph ? 33 : links.cost ? 32 : 16;

        // ATG7 adds a correction specific to the preceding byte. Both
        // levels learn from the same prediction error at different rates.
        Weights *v = local.empty() ? nullptr : &local[context];
        int64_t dot = 0;
        for (int j = 0; j < inputs; ++j) dot += w[j] * x[j];
        if (v)
            for (int j = 0; j < inputs; ++j) dot += (*v)[j] * x[j];
        auto index_of = [](int64_t score) {
            return 1024 + std::clamp<int64_t>(score / 16384, -1024, 1024);
        };
        unsigned index = index_of(dot);
        int p = tables.probability[index];
        if (!orientations.empty()) {
            unsigned prob[3] = {unsigned(p)};
            for (unsigned j = 1; j < 3; ++j) {
                const int *alt = additive ? weighted_votes[j] : rotations[j-1];
                int y[features];
                links.copies.features(y + 16, shift, prefix, alt);
                links.suffixes.features(y + 24, shift, prefix, alt);
                y[32] = x[32]; // Graph prediction is unchanged.
                square_features(y + 33, square->sites, &square->mask, 1, shift, prefix, alt);
                y[35] = square->mask & (4u >> j) ? square->alternate(j, history & 255, prefix) : x[35];
                int64_t score = dot;
                for (int h = 16; h < 36; ++h)
                    score += (w[h] + (*v)[h]) * (y[h] - x[h]);
                prob[j] = tables.probability[index_of(score)];
            }
            bit = orientations[context].code(coder, bit, prob, mixing != Mixing::blend);
        } else {
#ifdef ATG_PROBE
            bit = probe_literal(coder, bit, p);
#else
            bit = calibration ? calibration->code(coder, bit, context, x, index) : coder.code(bit, p);
#endif
        }

#ifdef ATG_OBSERVE
        observe_prediction(shift, x, p, bit);
#endif
        // Train the shared mixer on its original placement in every trial.
        int error = (bit ? 0 : 65536) - p;
        auto update = [&](Weights &row, int rate) {
            for (int j = 0; j < inputs; ++j)
                row[j] = std::clamp(row[j] + x[j] * error / rate, -1048576, 1048576);
        };
        update(w, 2048);
        if (v) update(*v, 4096);
        if (hint >= 0 && bit != ((hint >> shift) & 1)) hint = -1;
        for (unsigned j = 0; j < levels.size(); ++j) phrase[j]->learn(bit);
        if (diagonal) diagonal->learn(bit);
        triple.learn(bit);
        for (auto *counts : offset) counts->learn(bit);
        return bit;
    }
};

struct Statistics {
    Model model;
    Mixer mixer;
    Statistics(bool context, Mixing mixing) : mixer(context, mixing) {}
};

// ATG9 stores continuations from completed blocks. A set keeps four
// different keys, most recently inserted first. A matching fingerprint
// only proposes a copy. The encoder always compares the actual bytes.
struct Memory {
    static constexpr unsigned length = 128, minimum = 16, max_changes = 4;
    static constexpr unsigned set_bits = 15, sets = 1 << set_bits;
    struct Entry {
        uint64_t key = 0;
        unsigned slot = 0;
        unsigned size = 0;
    };
    using Set = std::array<Entry, 4>;
    std::vector<Set> index;
    std::vector<std::array<Byte, length>> saved;

    static uint64_t key(const Byte *data, unsigned i) {
        uint64_t k = 0;
        for (unsigned j = i-8; j < i; ++j) k = (k << 8) | data[j];
        // Repeated markup often shares the same last eight bytes.
        // Fold in up to three more words when the history permits.
        if (i >= 32) {
            uint64_t older = 0;
            for (unsigned j = i-32; j < i-8; ++j) older = older * 257 + data[j];
            k ^= older * 0x9e3779b97f4a7c15ULL;
        }
        return k;
    }
    static unsigned bucket(uint64_t k) {
        return (k * 0x9e3779b97f4a7c15ULL) >> (64 - set_bits);
    }

    const Entry *find(uint64_t k) const {
        const auto &set = index[bucket(k)];
        for (const auto &e : set) {
            if (!e.size) break;
            if (e.key == k) return &e;
        }
        return nullptr;
    }

    const Entry *candidate(const Bytes &data, unsigned i, unsigned end, uint64_t next_key) const {
        if (i == end) return find(next_key);
        const Entry *entry = find(key(data.data(), i));
        if (entry || i < 32) return entry;
        // The first entry of each block has only eight bytes of context.
        // It can recur at any offset after an insertion.
        return find(key(data.data() + i - 8, 8));
    }

    // Commit only after choosing the block representation. Both sides
    // insert identical bytes, even if raw storage or the grid model won.
    void remember(const Bytes &data) {
        if (data.size() < 8 + minimum) return;
        if (index.empty()) {
            index.resize(sets);
            saved.reserve(sets * Set{}.size());
        }
        for (unsigned i = 8; i + minimum <= data.size(); i += length) {
            uint64_t k = key(data.data(), i);
            Set &set = index[bucket(k)];
            unsigned j = 0;
            while (j + 1 < set.size() && set[j].size && set[j].key != k) ++j;
            unsigned slot = set[j].slot;
            if (!set[j].size) {
                slot = saved.size();
                saved.emplace_back();
            }
            for (; j; --j) set[j] = set[j-1];
            unsigned size = std::min(length, unsigned(data.size()) - i);
            set[0] = {k, slot, size};
            std::copy_n(data.begin() + i, size, saved[slot].begin());
        }
    }

    // Accept sparse substitutions as well as exact repeats. Both ends
    // know how many bytes are available from the entry and in the block.
    static unsigned differences(const Bytes &data, unsigned i, const Byte *bytes, unsigned n) {
        unsigned changes = 0;
        for (unsigned j = 0; j < n; ++j)
            if (data[i+j] != bytes[j] && ++changes > max_changes) break;
        return changes;
    }

    // Encoder only. A common prefix (e.g. markup) can cause thousands
    // of probes with little reuse. Only enable the extra coding decisions
    // when the matches recover at least eight bytes per probe on average.
    bool useful(const Bytes &data) const {
        if (index.empty()) return false;
        unsigned covered = 0, probes = 0, end = 0;
        uint64_t next_key = 0;
        for (unsigned i = 8; i + minimum <= data.size(); ++i) {
            const Entry *entry = candidate(data, i, end, next_key);
            if (!entry) continue;
            ++probes;
            unsigned n = std::min(entry->size, unsigned(data.size()) - i);
            if (differences(data, i, saved[entry->slot].data(), n) > max_changes) continue;
            next_key = key(saved[entry->slot].data(), n);
            end = i + n;
            covered += n;
            i += n - 1;
        }
        return covered && covered >= probes * 8;
    }
};

struct Recall {
    Counts flags[2]{}, patched{}, deltas[256]{};
    unsigned end = 0;
    uint64_t next_key = 0;

    unsigned copy(Coder &coder, Bytes &data, unsigned i, const Memory &memory) {
        if (i < 8 || i + Memory::minimum > data.size()) return 0;
        // A patch within the key should not break the chain.
        // For adjacent copies, look up the original, unpatched suffix.
        const auto *entry = memory.candidate(data, i, end, next_key);
        if (!entry) return 0;
        const Byte *bytes = memory.saved[entry->slot].data();
        unsigned n = std::min(entry->size, unsigned(data.size()) - i);
        unsigned changes = coder.decoding ? 0 : Memory::differences(data, i, bytes, n);
        Counts &flag = flags[i == end];
        bool match = coder.code(changes <= Memory::max_changes, flag.predict(scale / 2, 1));
        flag.learn(match);
        if (!match) return 0;
        if (coder.decoding) std::copy_n(bytes, n, data.begin() + i);
        bool changed = coder.code(changes != 0, patched.predict(scale / 2, 1));
        patched.learn(changed);
        if (changed) {
            changes = 1 + coder.literal(coder.decoding ? 0 : changes - 1, 2);
            unsigned next = 0;
            for (unsigned j = 0; j < changes; ++j) {
                unsigned pos = next;
                if (!coder.decoding)
                    while (pos < n && data[i+pos] == bytes[pos]) ++pos;
                pos = coder.literal(pos, 7);
                if (pos < next || pos >= n) throw Error("invalid patch position");
                unsigned delta = data[i+pos] ^ bytes[pos];
                unsigned prefix = 1;
                for (int shift = 7; shift >= 0; --shift) {
                    Counts &c = deltas[prefix];
                    bool bit = coder.code((delta >> shift) & 1, c.predict(scale / 2, 1));
                    c.learn(bit);
                    prefix = prefix * 2 + bit;
                }
                if (prefix == 256) throw Error("empty patch");
                data[i+pos] = bytes[pos] ^ (prefix & 255);
                next = pos + 1;
            }
        }
        next_key = Memory::key(bytes, n);
        end = i + n;
        return n;
    }
};

struct Stream {
    std::optional<Statistics> stats;
    std::optional<Graph> graph;
    std::optional<Memory> memory;
    Mixing mixing;
    Stream(History history, Mixing mixing) : mixing(mixing) {
        if (history == History::merged || history == History::frozen)
            graph.emplace(history == History::merged);
        if (mixing == Mixing::recall || is_atg11(mixing)) memory.emplace();
    }
};

void transform(Bytes &data, Bytes &packed, unsigned w, Mode mode, bool decoding,
               Stream *stream = nullptr, bool use_memory = false) {
    Alignment links(mode);
    const bool context = mode == Mode::context || links.cost;
    std::optional<Statistics> local;
    auto &stats = stream ? stream->stats : local;
    if (!stats) stats.emplace(context, stream ? stream->mixing : Mixing::legacy);
    Model &model = stats->model;
    Mixer &mixer = stats->mixer;
    Graph *graph = stream && stream->graph ? &*stream->graph : nullptr;
    const Memory *memory = use_memory ? &*stream->memory : nullptr;
    Recall recall;
    if (!mixer.phrases.levels.empty()) links.phrases = &mixer.phrases;
    Matcher matcher;
    Plane planes[8];
    Coder coder{packed, decoding};
    uint32_t history = 0;
    // Both local and long-range copies bypass literal coding. ATG11
    // feeds the restored bytes, including patches, to every phrase level.
    auto observe_copy = [&](Byte byte) {
        if (graph) graph->observe_byte(byte);
        mixer.phrases.observe(byte);
        history = (history << 8) | byte;
    };
    for (unsigned i = 0; i < data.size(); ++i) {
        if (memory) {
            unsigned n = recall.copy(coder, data, i, *memory);
            if (n) {
                // A local copy cannot resume across an unrelated source.
                matcher.run = 0;
                for (unsigned j = 0; j < n; ++j) observe_copy(data[i+j]);
                i += n - 1;
                continue;
            }
        }
        if (links.cost) links.locate(data, i, history);
        if (matcher.copy(coder, data, i, history, context, links)) {
            observe_copy(data[i]);
            continue;
        }
        if (links.cost) {
            links.copies.prepare(data, i, false);
            links.suffixes.prepare(data, i, true);
        }
        mixer.phrases.prepare();
        if (mixer.square) mixer.square->select(data, i, history & 255);
        bool west = w && i % w, north = w && i >= w;
        unsigned group = west + 2 * north + 4 * (west && north);
        unsigned a = west ? data[i-1] : 0, b = north ? data[i-w] : 0;
        unsigned c = west && north ? data[i-w-1] : 0;
        const auto guesses = predict(a, b, c);
        unsigned prefix = 1; // Leading sentinel distinguishes prefix lengths.
        unsigned byte = 0;
        for (unsigned k = 0; k < 8; ++k) {
            Counts &base = model.global[prefix];
            Counts &prev = model.previous[(history & 255) * 256 + prefix];
            Counts &longer = model.context(history & 65535, prefix);
            unsigned shift = context ? 7 - k : k;
            unsigned ones = group & (((a >> shift) & 1) | (((b >> shift) & 1) << 1)
                                                  | (((c >> shift) & 1) << 2));
            unsigned zeros = group ^ ones;
            int delta = hull[zeros] - hull[ones];
            bool bit = (data[i] >> shift) & 1;
            if (context) {
                bit = mixer.code(coder, bit, shift, history, prefix, base, prev, longer,
                                 guesses, west && north, delta, matcher.hint, links, graph);
                if (graph) graph->observe(bit);
            } else {
                unsigned p = prev.predict(base.predict(scale / 2, 1), 2);
                unsigned plain = longer.predict(p, 2);
                int bin = 8 + (delta + (delta < 0 ? -125 : 125)) / 250;
                Counts &spatial = model.geometry[k][bin][plain >> 11];
                p = group ? spatial.predict(plain, 16) : plain;
                if (mode == Mode::adaptive && west && north)
                    bit = planes[k].code(coder, bit, k, guesses, plain, p);
                else
                    bit = coder.code(bit, p);
                if (group) spatial.learn(bit);
            }
            base.learn(bit);
            prev.learn(bit);
            longer.learn(bit);
            group = bit ? ones : zeros;
            byte |= unsigned(bit) << shift;
            prefix = prefix * 2 + bit;
        }
        data[i] = byte;
        mixer.phrases.observe(data[i]);
        if (mixer.square) mixer.square->learn(data, i, history & 255);
        history = (history << 8) | byte;
    }
    coder.finish();
}

// Experimental whole-block representation. Each bit plane is a binary
// matrix. The factors of a rank-r matrix share an index with r values.
namespace factor {
constexpr uint32_t flag = 1u << 30;
constexpr unsigned max_rank = 16;

// The rank of a 32 by 32 submatrix bounds the full plane's rank from below.
// Multiplying the eight ranks orders widths by the sum of log2(rank)
// across unit-length row/column cuts. Constant zero planes cost nothing.
unsigned rank_width(const Bytes &data) {
    unsigned best = 0;
    uint64_t lowest = UINT64_MAX;
    for (unsigned w = 32; w <= std::min(1024u, unsigned(data.size() / 32)); ++w) {
        uint32_t basis[8][32]{};
        unsigned ranks[8]{};
        // Jitter one index per stratum. Uniform spacing can make a width
        // that divides the true period look just as low-rank as the period.
        unsigned columns[32], rows[32];
        uint32_t seed = w;
        auto sample = [&](unsigned i, unsigned count) {
            seed = seed * 1664525u + 1013904223u;
            unsigned begin = i * count / 32, end = (i + 1) * count / 32;
            return begin + (((seed >> 16) * (end - begin)) >> 16);
        };
        for (unsigned i = 0; i < 32; ++i) {
            rows[i] = sample(i, data.size() / w);
            columns[i] = sample(i, w);
        }
        for (unsigned row : rows) {
            uint32_t bits[8]{};
            for (unsigned col : columns) {
                Byte x = data[row * w + col];
                for (int k = 0; k < 8; ++k)
                    bits[k] = (bits[k] << 1) | ((x >> k) & 1);
            }
            for (int k = 0; k < 8; ++k) {
                uint32_t x = bits[k];
                for (unsigned p = 0; x; ++p) {
                    if (!(x & (1u << p))) continue;
                    if (!basis[k][p]) {
                        basis[k][p] = x;
                        ++ranks[k];
                        break;
                    }
                    x ^= basis[k][p];
                }
            }
        }
        uint64_t cost = 1;
        for (unsigned r : ranks) cost *= std::max(1u, r);
        if (cost < lowest) {
            best = w;
            lowest = cost;
        }
    }
    return best;
}

// A term contains a width-bit pattern followed by a selector per row.
// XOR is its own inverse, so extraction and reconstruction use the same step.
void apply(Bytes &plane, unsigned w, const Bytes &term) {
    for (unsigned i = 0; i < plane.size(); i += w) {
        if (term[w + i / w])
            for (unsigned j = 0; j < w; ++j) plane[i+j] ^= term[j];
    }
}

double residual_bits(const Bytes &plane) {
    double n = plane.size(), ones = std::count(plane.begin(), plane.end(), 1);
    if (!ones || ones == n) return 0;
    return ones * std::log2(n / ones) + (n - ones) * std::log2(n / (n - ones));
}

// Eliminate a pivot row and column at each step. Intermediate residuals
// may look random even when the final matrix has very low rank.
std::vector<Bytes> split(Bytes &plane, unsigned w) {
    std::vector<Bytes> terms;
    unsigned best = 0, rows = plane.size() / w;
    double cost = residual_bits(plane);
    auto pivot = plane.begin();
    while (terms.size() < max_rank && (terms.size() + 1) * (w + rows) < cost) {
        pivot = std::find(pivot, plane.end(), 1);
        if (pivot == plane.end()) break;
        unsigned col = (pivot - plane.begin()) % w;
        Bytes term(pivot - col, pivot - col + w);
        for (unsigned i = col; i < plane.size(); i += w) term.push_back(plane[i]);
        apply(plane, w, term);
        terms.push_back(std::move(term));
        double next = terms.size() * (w + rows) + residual_bits(plane);
        if (next < cost) {
            cost = next;
            best = terms.size();
        }
    }
    while (terms.size() > best) {
        apply(plane, w, terms.back());
        terms.pop_back();
    }
    return terms;
}

// Optional centering over XOR or addition modulo 256. The first row
// and first column are sent once. Edges in the residual are zero.
Byte center(Byte value, Byte row, Byte col, Byte origin, int kind, bool decoding) {
    if (kind == 1) return value ^ row ^ col ^ origin;
    int offset = row + col - origin;
    return Byte(decoding ? value + offset : value - offset);
}

// Return the number of terms so the probe can distinguish actual
// factorization from plain arithmetic coding of the bit planes.
unsigned code(Bytes &data, Bytes &packed, unsigned w, bool decoding, unsigned kind = 0) {
    Coder coder{packed, decoding};
    kind = coder.literal(kind, 2);
    if (kind > 2) throw Error("invalid factor transform");
    unsigned n = data.size(), rows = (n + w - 1) / w;
    Bytes body(w * rows);
    for (unsigned i = 0; i < n; ++i) {
        if (kind && (i < w || i % w == 0)) {
            data[i] = coder.literal(data[i], 8);
        } else if (!decoding) {
            body[i] = kind ? center(data[i], data[i-i%w], data[i%w], data[0], kind, false) : data[i];
        }
    }
    unsigned term_count = 0;
    for (unsigned k = 0; k < 8; ++k) {
        Bytes plane(body.size());
        std::vector<Bytes> terms;
        if (!decoding) {
            for (unsigned i = 0; i < n; ++i) plane[i] = (body[i] >> k) & 1;
            terms = split(plane, w);
        }
        unsigned rank = coder.literal(terms.size(), 5);
        if (rank > std::min({max_rank, rows, w})) throw Error("invalid factor rank");
        term_count += rank;
        if (decoding) terms.resize(rank, Bytes(w + rows));
        for (auto &term : terms)
            for (Byte &x : term) x = coder.literal(x, 1);

        // Skip exact zero residuals. Otherwise code the remaining bits
        // with a fresh binary model, including any exceptions to the fit.
        bool present = !decoding && std::find(plane.begin(), plane.end(), 1) != plane.end();
        if (coder.literal(present, 1)) {
            Counts counts;
            for (Byte &x : plane) {
                x = coder.code(x, counts.predict(scale / 2, 1));
                counts.learn(x);
            }
        }
        if (decoding) {
            for (auto &term : terms) apply(plane, w, term);
            for (unsigned i = 0; i < body.size(); ++i) body[i] |= plane[i] << k;
        }
    }
    coder.finish();
    if (!decoding) return term_count;
    for (unsigned i = 0; i < body.size(); ++i) {
        if (i >= n || (kind && (i < w || i % w == 0))) {
            if (body[i]) throw Error("invalid factor padding");
        } else {
            data[i] = kind ? center(body[i], data[i-i%w], data[i%w], data[0], kind, true) : body[i];
        }
    }
    return term_count;
}

void try_block(Bytes &data, Layout grid, Bytes &packed, uint32_t &descriptor) {
    auto attempt = [&](unsigned w, unsigned kind) {
        Bytes candidate;
        code(data, candidate, w, false, kind);
        if (candidate.size() < packed.size()) {
            packed.swap(candidate);
            descriptor = flag | w;
        }
    };
    if (data.size() < 128) return;
    unsigned w = rank_width(data);
    if (w) attempt(w, 0);
    if (grid.width != w) attempt(grid.width, 0);
    if (grid.score >= 750) {
        attempt(grid.width, 1);
        attempt(grid.width, 2);
    }
}
} // namespace factor

uint32_t crc32(const Bytes &data) {
    uint32_t crc = UINT32_MAX;
    for (Byte b : data) {
        crc ^= b;
        for (int j = 0; j < 8; ++j)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    return ~crc;
}

void write_bytes(FILE *out, const void *data, size_t n) {
    if (fwrite(data, 1, n, out) != n) throw Error("write failed");
}

void read_bytes(FILE *in, void *data, size_t n) {
    if (fread(data, 1, n, in) != n)
        throw Error(ferror(in) ? "read failed" : "truncated input");
}

void put32(FILE *out, uint32_t word) {
    Byte buf[4];
    for (int i = 0; i < 4; ++i) buf[i] = word >> (8 * i);
    write_bytes(out, buf, 4);
}

uint32_t get32(FILE *in) {
    Byte buf[4];
    read_bytes(in, buf, 4);
    uint32_t word = 0;
    for (int i = 3; i >= 0; --i) word = (word << 8) | buf[i];
    return word;
}

void compress(FILE *in, FILE *out, Mode mode, bool factors, History history,
              Mixing mixing, bool small) {
    bool v8 = is_atg8(mixing);
    bool modern = mixing != Mixing::legacy;
    unsigned capacity = modern && !small ? large_block : block_size;
    bool persistent = history != History::reset;
    Stream stream(history, mixing);
    bool aligned = mode == Mode::aligned || mode == Mode::votes;
    const char *magic = "ATG1";
    if (mode == Mode::adaptive) magic = "ATG2";
    if (mode == Mode::context) magic = factors ? "ATG4" : "ATG3";
    if (aligned) magic = persistent ? "ATG6" : "ATG5";
    if (modern) magic = v8 ? "ATG8" : "ATG7";
    if (mixing == Mixing::recall) magic = "ATG9";
    if (mixing == Mixing::phrases || mixing == Mixing::single) magic = "AT10";
    if (is_atg11(mixing)) magic = "AT11";
    write_bytes(out, magic, 4);
    if (modern) {
        Byte model = mixing == Mixing::fixed || mixing == Mixing::single;
        if (v8) model = std::find(std::begin(models8), std::end(models8), mixing) - models8;
        if (is_atg11(mixing)) model = std::find(std::begin(models11), std::end(models11), mixing) - models11;
        write_bytes(out, &model, 1);
    } else if (persistent) write_bytes(out, &history, 1);
    Bytes data(capacity);
    while (size_t n = fread(data.data(), 1, capacity, in)) {
        data.resize(n);
        uint32_t crc = crc32(data);
        Layout grid = mode == Mode::plain || n < 8 ? Layout{} : layout(data, mode);
        Bytes packed;
        bool use_memory = stream.memory && stream.memory->useful(data);
        if (n > 4)
            transform(data, packed, grid.width, mode, false, persistent ? &stream : nullptr, use_memory);
        else if (stream.graph)
            for (Byte b : data) stream.graph->observe_byte(b);
        uint32_t descriptor = grid.width | (use_memory ? recall_flag : 0);
        // Repeated records can also score highly. Compare actual sizes
        // before committing to ATG2's independent plane predictors.
        if ((mode == Mode::context || aligned) && grid.score >= 750) {
            Bytes alternative;
            transform(data, alternative, grid.width, Mode::adaptive, false);
            if (alternative.size() < packed.size()) {
                packed.swap(alternative);
                descriptor = grid.width | grid_flag;
            }
        }
        if (mode == Mode::votes && !(descriptor & grid_flag)) descriptor |= votes_flag;
        if (factors) factor::try_block(data, grid, packed, descriptor);
        if (packed.empty() || packed.size() >= n) {
            descriptor = 0;
            packed = data;
        }
        // The graph sees all bytes, but only ordinary coded blocks
        // continue a run of shared literal statistics.
        if (packed.size() == n || (descriptor & grid_flag)) stream.stats.reset();
        if (stream.memory) stream.memory->remember(data);
        put32(out, n);
        put32(out, packed.size());
        put32(out, descriptor);
        put32(out, crc);
        write_bytes(out, packed.data(), packed.size());
        data.resize(capacity);
    }
    if (ferror(in)) throw Error("read failed");
    put32(out, 0);
}

void decompress(FILE *in, FILE *out) {
    char magic[4];
    read_bytes(in, magic, 4);
    bool factors = !memcmp(magic, "ATG4", 4);
    bool v8 = !memcmp(magic, "ATG8", 4);
    bool v9 = !memcmp(magic, "ATG9", 4);
    // Keep a four-byte magic. "ATG10" would overlap ATG1 block lengths.
    bool v10 = !memcmp(magic, "AT10", 4);
    bool v11 = !memcmp(magic, "AT11", 4);
    bool v7 = !memcmp(magic, "ATG7", 4);
    bool modern = v7 || v8 || v9 || v10 || v11;
    bool persistent = modern || !memcmp(magic, "ATG6", 4);
    Mode mode;
    if (!memcmp(magic, "ATG1", 4)) mode = Mode::legacy;
    else if (!memcmp(magic, "ATG2", 4)) mode = Mode::adaptive;
    else if (factors || !memcmp(magic, "ATG3", 4)) mode = Mode::context;
    else if (persistent || !memcmp(magic, "ATG5", 4)) mode = Mode::aligned;
    else throw Error("unknown ATG stream version");
    History history = History::reset;
    Mixing mixing = Mixing::legacy;
    if (modern) {
        history = History::merged;
        Byte model;
        read_bytes(in, &model, 1);
        if (v11 && model < std::size(models11)) mixing = models11[model];
        else if (v10 && model < 2) mixing = model ? Mixing::single : Mixing::phrases;
        else if (v9 && model == 0) mixing = Mixing::recall;
        else if (v8 && model < std::size(models8)) mixing = models8[model];
        else if (v7 && model < 2) mixing = model ? Mixing::fixed : Mixing::learned;
        else throw Error("unknown predictor model");
    } else if (persistent) {
        read_bytes(in, &history, 1);
        if (history >= History::reset) throw Error("unknown ATG6 model");
    }
#ifdef ATG_OBSERVE
    if (mixing != Mixing::combined) throw Error("diagnostic expects an ATG11 model 0 archive");
#endif
    Stream stream(history, mixing);
    while (unsigned n = get32(in)) {
        unsigned size = get32(in), w = get32(in), crc = get32(in);
        bool use_grid = (mode == Mode::context || mode == Mode::aligned) && (w & grid_flag);
        bool use_memory = stream.memory && (w & recall_flag);
        bool factored = factors && (w & factor::flag);
        bool use_votes = !persistent && mode == Mode::aligned && (w & votes_flag);
        if (use_memory) w &= ~recall_flag;
        if (use_grid) w &= ~grid_flag;
        if (factored) w &= ~factor::flag;
        if (use_votes) w &= ~votes_flag;
        if (n > (modern ? large_block : block_size) || size > n || (size == n && w) ||
            (use_memory && (use_grid || size == n || n < 8 + Memory::minimum ||
                            stream.memory->index.empty())) ||
            (use_grid && !w) || (factored && (use_grid || !w)) ||
            (use_votes && (use_grid || size == n)) ||
            (size < n && size < 4) || w == 1 || w > std::min(1024u, n / 4))
            throw Error("invalid block header");
        Bytes packed(size);
        read_bytes(in, packed.data(), size);
        Bytes data(n);
        if (size == n) data.swap(packed);
        else if (factored) factor::code(data, packed, w, true);
        else {
            Mode model = use_grid ? Mode::adaptive : mode;
            transform(data, packed, w, use_votes ? Mode::votes : model, true,
                      persistent && !use_grid ? &stream : nullptr, use_memory);
        }
        if (crc32(data) != crc) throw Error("block checksum mismatch");
        if (size == n || use_grid) {
            stream.stats.reset();
            if (stream.graph)
                for (Byte b : data) stream.graph->observe_byte(b);
        }
        if (stream.memory) stream.memory->remember(data);
        if (out) write_bytes(out, data.data(), n);
    }
    if (getc(in) != EOF) throw Error("trailing data");
    if (ferror(in)) throw Error("read failed");
}

#if !defined(ATG_PROBE) && !defined(ATG_OBSERVE) && !defined(ATG_LATENT)
int main(int argc, char **argv) {
    bool encode = argc > 1 && !strcmp(argv[1], "c");
    Mode mode = Mode::aligned;
    History history = History::merged;
    Mixing mixing = Mixing::learned;
    bool factors = false, small = false, selected = false;
    int arg = 2;
    while (encode && arg < argc && !strncmp(argv[arg], "--", 2)) {
        const char *opt = argv[arg++];
        if (!strcmp(opt, "--small") && !small) {
            small = true;
            continue;
        }
        if (selected) {
            fprintf(stderr, "choose one compression model\n");
            return 2;
        }
        selected = true;
        history = History::reset;
        mixing = Mixing::legacy;
        if (!strcmp(opt, "--plain")) mode = Mode::plain;
        else if (!strcmp(opt, "--legacy")) mode = Mode::legacy;
        else if (!strcmp(opt, "--v2")) mode = Mode::adaptive;
        else if (!strcmp(opt, "--v3")) mode = Mode::context;
        else if (!strcmp(opt, "--votes")) mode = Mode::votes;
        else if (!strcmp(opt, "--factor")) { mode = Mode::context; factors = true; }
        else if (!strcmp(opt, "--stats-only")) history = History::stats;
        else if (!strcmp(opt, "--no-merge")) history = History::frozen;
        else if (!strcmp(opt, "--v6")) history = History::merged;
        else if (!strcmp(opt, "--v11")) { history = History::merged; mixing = Mixing::combined; }
        else if (!strcmp(opt, "--orient")) { history = History::merged; mixing = Mixing::orient; }
        else if (!strcmp(opt, "--blend")) { history = History::merged; mixing = Mixing::blend; }
        else if (!strcmp(opt, "--weighted")) { history = History::merged; mixing = Mixing::weighted; }
        else if (!strcmp(opt, "--weighted-fixed")) { history = History::merged; mixing = Mixing::weighted_fixed; }
        else if (!strcmp(opt, "--v10")) { history = History::merged; mixing = Mixing::phrases; }
        else if (!strcmp(opt, "--single")) { history = History::merged; mixing = Mixing::single; }
        else if (!strcmp(opt, "--v9")) { history = History::merged; mixing = Mixing::recall; }
        else if (!strcmp(opt, "--v8")) { history = History::merged; mixing = Mixing::geometry; }
        else if (!strcmp(opt, "--independent")) { history = History::merged; mixing = Mixing::independent; }
        else if (!strcmp(opt, "--calibrate")) { history = History::merged; mixing = Mixing::calibrated; }
        else if (!strcmp(opt, "--v7")) { history = History::merged; mixing = Mixing::learned; }
        else if (!strcmp(opt, "--fixed")) { history = History::merged; mixing = Mixing::fixed; }
        else if (strcmp(opt, "--v5")) {
            fprintf(stderr, "unknown option: %s\n", opt);
            return 2;
        }
    }
    if (small && mixing == Mixing::legacy) {
        fprintf(stderr, "--small requires ATG7 through ATG11\n");
        return 2;
    }
    if (argc < 2 || (!encode && strcmp(argv[1], "d")) || argc > arg + 2) {
        bool help = argc == 2 && !strcmp(argv[1], "--help");
        fprintf(help ? stdout : stderr,
                "usage: atg c [--small] [MODEL] [INPUT [OUTPUT]]\n"
                "       atg d [INPUT [OUTPUT]]\n"
                "Use - or omit paths for stdin/stdout. Output must be new.\n"
                "Default is ATG7 (--v7). --fixed disables its learned square.\n"
                "--v11 combines ATG10 phrase prediction with ATG9 cross-block copies.\n"
                "--orient learns diagonal placements in ATG11. --blend fixes their weights.\n"
                "--weighted uses additive votes. --weighted-fixed keeps the original placement.\n"
                "--v10 learns phrases at three levels. --single uses one level.\n"
                "--v9 adds cross-block copies from an associative dictionary.\n"
                "--v8 learns predictor overlap. --independent assumes independent hits.\n"
                "--calibrate uses ATG8 probability calibration alone.\n"
                "ATG7 through ATG11 use 4 MiB blocks. --small limits them to 256 KiB.\n"
                "--v6 writes ATG6. --no-merge and --stats-only are ATG6 controls.\n"
                "--v5 writes ATG5. --votes uses equal votes for the alignments.\n"
                "--factor tries ATG4 block factorizations. --v3 writes ATG3.\n"
                "--v2 writes ATG2. --legacy writes ATG1.\n"
                "--plain disables geometry and writes ATG1.\n");
        return help ? 0 : 2;
    }
    FILE *in = stdin, *out = stdout;
    if (argc > arg && strcmp(argv[arg], "-")) {
        in = fopen(argv[arg], "rb");
        if (!in) { perror(argv[arg]); return 1; }
    }
    const char *path = argc > arg + 1 ? argv[arg + 1] : "-";
    bool named = strcmp(path, "-") != 0;
    if (named) {
        out = fopen(path, "wbx");
        if (!out) { perror(path); return 1; }
    }
    try {
        if (encode) compress(in, out, mode, factors, history, mixing, small);
        else decompress(in, out);
    } catch (const std::exception &e) {
        fprintf(stderr, "atg: %s\n", e.what());
        fclose(out);
        if (named) remove(path);
        return 1;
    }
    if (fclose(out)) {
        perror("atg: closing output");
        if (named) remove(path);
        return 1;
    }
}
#endif
