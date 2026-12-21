// Replay candidate forecasts on literal bits from a checked ATG11 stream.
// Run one rule alone to skip the inactive forecasts after each selection.
#define ATG_OBSERVE
#include "atg.cpp"

#include <numeric>

namespace {
constexpr unsigned bank = 256, budget = 8, explore = 256, period = 4096;
enum Rule { full, random_set, top, distance_rule, conditional, rules };
constexpr const char *names[] = {"full", "random", "top", "distance", "conditional"};
using Set = std::vector<unsigned>;

// Each forecast is a byte of binary signals. The probability model below
// learns how reliable each direction is instead of trusting it literally.
struct HistoryBank {
    Byte past[1024]{};
    unsigned pos = 0;
    uint32_t history = 0;
    struct Slot { uint32_t key = 0; Byte last[8]{}; };
    std::vector<Slot> suffix = std::vector<Slot>(4 * 4096);
    Slot *recent[4]{};

    Byte lag(unsigned d) const { return past[(pos - d) % std::size(past)]; }

    void prepare() {
        for (unsigned k = 0; k < 4; ++k) {
            uint32_t key = history & (UINT32_MAX >> (24 - 8*k));
            auto &s = suffix[k*4096 + ((key * 2654435761u) >> 20)];
            if (s.key != key) s = {key, {}};
            recent[k] = &s;
        }
    }

    Byte forecast(unsigned id, const Byte *direction, const Byte *strong) const {
        if (id < 64) return lag(id + 1);
        if (id < 128) {
            // Three corners of a square at 32 candidate row widths.
            unsigned width = 2 + 2 * (id % 32);
            Byte a = lag(1), b = lag(width), c = lag(width+1);
            return id < 96 ? a ^ b ^ c : Byte(a + b - c);
        }
        if (id < 192) {
            unsigned d = 1 + id % 32;
            return id < 160 ? Byte(2 * lag(d) - lag(2*d)) : lag(d) ^ lag(2*d);
        }
        if (id < 224) return recent[(id-192)/8]->last[id%8];
        // Graph or phrase direction, backing off to a power-of-two lag
        // where the evidence has magnitude below one log-odds bit.
        unsigned j = (id-224)/8;
        return (direction[j] & strong[j]) | (lag(1u << (id%8)) & ~strong[j]);
    }

    void learn(Byte actual) {
        for (auto *s : recent) {
            std::memmove(s->last+1, s->last, 7);
            s->last[0] = actual;
        }
        past[pos++ % std::size(past)] = actual;
        history = (history << 8) | actual;
    }
};

// Pack all eight bit planes in parallel. Each group of 64 literals takes
// eight words. A partial final word has zeros beyond the supplied count.
struct Tape {
    uint64_t words[period/64][8]{};

    void put(unsigned i, Byte x) {
        for (unsigned k = 0; k < 8; ++k)
            words[i/64][k] |= uint64_t((x >> k) & 1) << (i%64);
    }
};

unsigned pop(uint64_t x) {
    return PredictorGeometry::population(uint32_t(x)) + PredictorGeometry::population(x >> 32);
}

// Negative log2 probability of a binary stream with a half-count prior.
struct KT {
    double half[period+1]{}, one[period+1]{};
    KT() {
        for (unsigned i = 0; i < period; ++i) {
            half[i+1] = half[i] + std::log2(i + .5);
            one[i+1] = one[i] + std::log2(i + 1.);
        }
    }
    double operator()(unsigned ones, unsigned count) const {
        return one[count] - half[ones] - half[count-ones];
    }
};
const KT cost;

struct Counts2 {
    unsigned a = 0, b = 0, both = 0;
    void add(uint64_t x, uint64_t y) {
        a += pop(x);
        b += pop(y);
        both += pop(x & y);
    }
    double given_a(unsigned count) const {
        return cost(both, a) + cost(b - both, count - a);
    }
    double distance() const {
        double given_b = cost(both, b) + cost(a - both, 8*explore - b);
        return std::min(1., std::max(given_a(8*explore), given_b) /
                            std::max(cost(a, 8*explore), cost(b, 8*explore)));
    }
};

Counts2 joint(const Tape &a, const Tape &b) {
    Counts2 c;
    for (unsigned j = 0; j < explore/64; ++j)
        for (unsigned k = 0; k < 8; ++k)
            c.add(a.words[j][k], b.words[j][k]);
    return c;
}

// For conditional selection group the exploration bits by the predictions
// already selected. Price each possible binary split of these groups.
struct Groups {
    Byte label[8*explore]{};
    Byte actual[8*explore]{};
    unsigned groups = 1;
    explicit Groups(const Tape &y) {
        for (unsigned i = 0; i < 8*explore; ++i) actual[i] = get(y, i);
    }
    static unsigned get(const Tape &x, unsigned i) {
        return (x.words[i/512][i/64%8] >> (i%64)) & 1;
    }
    void split(const Tape &x) {
        for (unsigned i = 0; i < 8*explore; ++i) label[i] = 2*label[i] + get(x,i);
        groups *= 2;
    }
    double loss(const Tape &x) const {
        unsigned count[1 << budget][2]{};
        for (unsigned i = 0; i < 8*explore; ++i)
            ++count[2*label[i] + get(x,i)][actual[i]];
        double bits = 0;
        for (unsigned j = 0; j < 2*groups; ++j)
            bits += cost(count[j][1], count[j][0] + count[j][1]);
        return bits;
    }
};

struct Window {
    Tape target, signals[bank];
    std::array<double, 8> base{};
    unsigned size = 0;

    Set select(Rule rule, uint32_t &seed) const {
        if (rule == random_set) {
            Set ids(bank);
            std::iota(ids.begin(), ids.end(), 0);
            for (unsigned i = 0; i < budget; ++i) {
                seed = seed * 1664525u + 1013904223u;
                unsigned j = i + ((uint64_t(seed) * (bank-i)) >> 32);
                std::swap(ids[i], ids[j]);
            }
            ids.resize(budget);
            return ids;
        }
        double gain[bank], nearest[bank];
        bool used[bank]{};
        for (unsigned i = 0; i < bank; ++i) {
            auto c = joint(signals[i], target);
            gain[i] = cost(c.b, 8*explore) - c.given_a(8*explore);
            nearest[i] = 1;
        }
        Groups groups(target);
        Set chosen;
        for (unsigned step = 0; step < budget; ++step) {
            double best = -1e30;
            unsigned winner = 0;
            for (unsigned i = 0; i < bank; ++i) {
                if (used[i]) continue;
                double score = gain[i];
                if (step && rule == distance_rule) {
                    double d = joint(signals[i], signals[chosen.back()]).distance();
                    nearest[i] = std::min(nearest[i], d);
                    if (score > 0) score *= nearest[i];
                }
                if (step && rule == conditional) score = -groups.loss(signals[i]);
                if (score > best) {
                    best = score;
                    winner = i;
                }
            }
            used[winner] = true;
            chosen.push_back(winner);
            if (rule == conditional && step+1 < budget) groups.split(signals[winner]);
        }
        return chosen;
    }
};
} // namespace

namespace {
using Costs = std::array<double, 8>;

// Score continuation probabilities only. Subtract the exploration cost
// from the joint cost to keep the KT counts warm without scoring twice.
Costs continuation(const Tape &signal, const Tape &y, unsigned size) {
    Costs out{};
    for (unsigned k = 0; k < 8; ++k) {
        Counts2 c;
        for (unsigned j = 0; j < (size+63)/64; ++j) {
            if (j == explore/64) out[k] = -c.given_a(explore);
            c.add(signal.words[j][k], y.words[j][k]);
        }
        out[k] += c.given_a(size);
    }
    return out;
}

double blend(double a, double b) {
    return std::min(a,b) + 1 - std::log2(1 + std::exp2(-std::abs(a-b)));
}

struct Score {
    double alone = 0, mixed = 0;
    void add(const Costs &base, const Costs *loss, const Set &ids) {
        for (unsigned k = 0; k < 8; ++k) {
            // Equal initial model weights. Log-sum-exp gives the exact
            // sequence likelihood of an online Bayesian mixture.
            double best = 1e30, sum = 0;
            for (auto id : ids) best = std::min(best, loss[id][k]);
            for (auto id : ids) sum += std::exp2(best - loss[id][k]);
            double bits = best - std::log2(sum / ids.size());
            alone += bits;
            mixed += blend(base[k], bits);
        }
    }
};

struct Study {
    HistoryBank history;
    Window window;
    Set all, selected[rules];
    Score scores[rules];
    int only = -1;
    uint32_t seed = 99;
    Byte actual = 0, direction[4]{}, strong[4]{};
    uint64_t seen = 0, tested = 0, rounds = 0, evaluations = 0;
    double base = 0, coin = 0, warmup = 0;

    Study() : all(bank) { std::iota(all.begin(), all.end(), 0); }
    bool run(int r) const { return only == -1 || r == only; }

    void bit(unsigned shift, const int *x, unsigned p, bool y) {
        if (shift == 7) {
            actual = 0;
            std::fill_n(direction, 4, 0);
            std::fill_n(strong, 4, 0);
        }
        double bits = 16 - std::log2(double(y ? scale-p : p));
        if (window.size < explore) warmup += bits;
        else window.base[shift] += bits;
        actual |= unsigned(y) << shift;
        for (unsigned j = 0; j < 4; ++j) {
            int value = x[j == 0 ? 32 : 35+j];
            direction[j] |= unsigned(value < 0) << shift;
            strong[j] |= unsigned(std::abs(value) >= 16) << shift;
        }
        if (shift) return;

        // Choose before recording the first test observation. No selector
        // reads past the first 256 literals, even during full replay.
        if (window.size == explore) {
            for (int r = random_set; r < rules; ++r)
                if (run(r)) selected[r] = window.select(Rule(r), seed);
        }
        history.prepare();
        const Set &ids = window.size < explore || only <= full ? all : selected[only];
        for (auto id : ids)
            window.signals[id].put(window.size, history.forecast(id, direction, strong));
        window.target.put(window.size, actual);
        history.learn(actual);
        evaluations += ids.size();
        ++seen;
        if (++window.size == period) finish();
    }

    void finish() {
        if (window.size <= explore) return;
        ++rounds;
        tested += window.size - explore;
        for (auto bits : window.base) {
            base += bits;
            coin += blend(bits, window.size - explore);
        }
        Costs loss[bank];
        const Set &ids = only <= full ? all : selected[only];
        for (auto id : ids)
            loss[id] = continuation(window.signals[id], window.target, window.size);
        for (int r = 0; r < rules; ++r)
            if (run(r)) scores[r].add(window.base, loss, r == full ? all : selected[r]);
        window = {};
    }

    void report() {
        finish();
        printf("literals %llu tested %llu rounds %llu evaluations %llu\n",
               (unsigned long long)seen, (unsigned long long)tested,
               (unsigned long long)rounds, (unsigned long long)evaluations);
        printf("ATG11 %.6f coin %.6f warmup %.6f\n", base+warmup, coin+warmup, warmup);
        for (int r = 0; r < rules; ++r)
            if (run(r)) printf("%s %.6f alone %.6f\n", names[r],
                               scores[r].mixed+warmup, scores[r].alone+warmup);
    }
};
Study study;
} // namespace

void observe_prediction(unsigned shift, const int *x, unsigned p, bool bit) {
    study.bit(shift, x, p, bit);
}

int main(int argc, char **argv) {
    if (argc == 2)
        for (int r = 0; r < rules; ++r)
            if (!strcmp(argv[1], names[r])) study.only = r;
    if (argc > 2 || (argc == 2 && study.only == -1)) {
        fprintf(stderr, "usage: sparse [full|random|top|distance|conditional] < ATG11-archive\n");
        return 2;
    }
    try {
        decompress(stdin, nullptr);
        study.report();
    } catch (const std::exception &e) {
        fprintf(stderr, "sparse: %s\n", e.what());
        return 1;
    }
}
