// Score causal predictor choices while decoding a real ATG11 archive.
#define ATG_DISTANCE
#include "atg.cpp"

namespace {
// Count-based predictions in sixteenths of a log-odds bit. The first
// eight are ATG8's voters. The remaining three are ATG10's phrase levels.
constexpr unsigned inputs[] = {0, 1, 2, 3, 4, 7, 32, 35, 36, 37, 38};
constexpr unsigned n = std::size(inputs), alphabet = 5;
constexpr unsigned max_window = 4096;
enum Rule { top, disagree, distance_score, tree, joint, rules };
constexpr const char *names[rules] = {"top", "disagree", "distance", "tree", "joint"};

unsigned symbol(int evidence) {
    return (evidence > -16) + (evidence >= 0) + (evidence > 0) + (evidence >= 16);
}

// KT sequential code length. For an alphabet of k symbols, the next
// probability is (count + 1/2) / (total + k/2). Summing log rising
// factorials gives exactly the same ideal cost without replaying a window.
struct Costs {
    double half[2 * max_window + 1]{}, one[2 * max_window + 1]{};
    double five[2 * max_window + 1]{};
    Costs() {
        for (unsigned i = 0; i < 2 * max_window; ++i) {
            half[i+1] = half[i] + std::log2(i + .5);
            one[i+1] = one[i] + std::log2(i + 1.);
            five[i+1] = five[i] + std::log2(i + 2.5);
        }
    }
    double binary(unsigned a, unsigned b) const {
        return one[a+b] - half[a] - half[b];
    }
    double signals(const unsigned *counts) const {
        unsigned total = 0;
        double cost = 0;
        for (unsigned j = 0; j < alphabet; ++j) {
            total += counts[j];
            cost -= half[counts[j]];
        }
        return cost + five[total];
    }
};
const Costs costs;

struct Pair {
    unsigned counts[alphabet][alphabet][2]{};

    double loss() const {
        double bits = 0;
        for (auto &row : counts)
            for (auto &c : row) bits += costs.binary(c[0], c[1]);
        return bits;
    }

    // Normalized conditional lengths on the signal streams, independent
    // of the target bit. Sparse conditional models can cost more than
    // their marginals, so cap the dissimilarity at one.
    double distance(double a, double b) const {
        double given_a = 0, given_b = 0;
        for (unsigned i = 0; i < alphabet; ++i) {
            unsigned row[alphabet], col[alphabet];
            for (unsigned j = 0; j < alphabet; ++j) {
                row[j] = counts[i][j][0] + counts[i][j][1];
                col[j] = counts[j][i][0] + counts[j][i][1];
            }
            given_a += costs.signals(row);
            given_b += costs.signals(col);
        }
        return std::min(1., std::max(given_a, given_b) / std::max(a, b));
    }
};

using Matrix = std::array<std::array<double, n>, n>;

// Average linkage. Record the distance at which each pair of leaves
// first belongs to the same cluster (the cophenetic distance).
Matrix hierarchy(Matrix d) {
    Matrix heights{};
    unsigned group[n], size[n];
    for (unsigned i = 0; i < n; ++i) {
        group[i] = i;
        size[i] = 1;
    }
    for (unsigned step = 1; step < n; ++step) {
        unsigned a = 0, b = 0;
        double best = 2;
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = i+1; j < n; ++j)
                if (size[i] && size[j] && d[i][j] < best) {
                    best = d[i][j];
                    a = i;
                    b = j;
                }
        for (unsigned i = 0; i < n; ++i) {
            if (group[i] == a)
                for (unsigned j = 0; j < n; ++j)
                    if (group[j] == b) heights[i][j] = heights[j][i] = best;
            if (size[i] && i != a && i != b)
                d[a][i] = d[i][a] = (size[a]*d[a][i] + size[b]*d[b][i]) / (size[a]+size[b]);
        }
        for (auto &g : group) if (g == b) g = a;
        size[a] += size[b];
        size[b] = 0;
    }
    return heights;
}

struct Choice {
    unsigned first, second;
    Pair training;
    double score(const Pair &test) const {
        // The test counts only enter the score after the choice is frozen.
        double bits = 0;
        for (unsigned i = 0; i < alphabet; ++i)
            for (unsigned j = 0; j < alphabet; ++j) {
                auto &c = training.counts[i][j];
                auto &t = test.counts[i][j];
                bits += costs.binary(c[0]+t[0], c[1]+t[1]) - costs.binary(c[0], c[1]);
            }
        return bits;
    }
};

struct Window {
    Pair pairs[n][n]{}; // Upper triangle. Diagonal entries score single signals.
    unsigned outcomes[2]{};
    double mixer = 0;

    void add(const unsigned *s, bool bit, unsigned p) {
        ++outcomes[bit];
        mixer += 16 - std::log2(double(bit ? scale - p : p));
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = i; j < n; ++j)
                ++pairs[i][j].counts[s[i]][s[j]][bit];
    }

    void select(Choice *chosen) const {
        double loss[n], marginal[n];
        double base = costs.binary(outcomes[0], outcomes[1]);
        for (unsigned i = 0; i < n; ++i) {
            loss[i] = pairs[i][i].loss();
            unsigned freq[alphabet];
            for (unsigned j = 0; j < alphabet; ++j) {
                auto &c = pairs[i][i].counts[j][j];
                freq[j] = c[0] + c[1];
            }
            marginal[i] = costs.signals(freq);
        }
        unsigned a = std::min_element(loss, loss+n) - loss;
        Matrix d{};
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = i+1; j < n; ++j)
                d[i][j] = d[j][i] = pairs[i][j].distance(marginal[i], marginal[j]);
        Matrix h = hierarchy(d);
        double best[rules]{};
        bool first = true;
        for (unsigned j = 0; j < n; ++j) {
            if (a == j) continue;
            unsigned lo = std::min(a, j), hi = std::max(a, j);
            const Pair &pair = pairs[lo][hi];
            double gain = base - loss[j];
            unsigned same = 0;
            for (unsigned k = 0; k < alphabet; ++k)
                same += pair.counts[k][k][0] + pair.counts[k][k][1];
            double different = 1 - double(same) / (outcomes[0] + outcomes[1]);
            // Discount positive individual savings for redundant signals.
            auto discount = [gain](double factor) { return gain > 0 ? gain * factor : gain; };
            double scores[rules] = {gain, discount(different), discount(d[a][j]),
                                    discount(h[a][j]), base - pair.loss()};
            for (unsigned k = 0; k < rules; ++k)
                if (first || scores[k] > best[k]) {
                    best[k] = scores[k];
                    chosen[k] = {lo, hi, pair};
                }
            first = false;
        }
    }
};

struct Result {
    double bits = 0, mixture = 0;
    size_t changed = 0, wins = 0, losses = 0;
};

// Equal prior on two experts, updated after each outcome. The causal
// Bayesian mixture telescopes to this sequence cost. It pays up to one
// bit more than the better expert and needs no winner signal.
double blend(double a, double b) {
    return std::min(a, b) + 1 - std::log2(1 + std::exp2(-std::abs(a - b)));
}

struct Study {
    unsigned window = 0;
    Window current[8];
    Choice chosen[8][rules]{};
    bool ready[8]{};
    size_t seen = 0, scored = 0, rounds = 0;
    double mixer = 0, coin = 0;
    Result result[rules];

    void finish(unsigned shift, bool complete) {
        auto &w = current[shift];
        unsigned count = w.outcomes[0] + w.outcomes[1];
        if (!count) return;
        if (ready[shift]) {
            scored += count;
            ++rounds;
            mixer += w.mixer;
            coin += blend(count, w.mixer);
            auto &anchor = chosen[shift][top];
            double reference = 0;
            for (unsigned k = 0; k < rules; ++k) {
                const auto &c = chosen[shift][k];
                double bits = c.score(w.pairs[c.first][c.second]);
                if (k == top) reference = bits;
                auto &r = result[k];
                r.bits += bits;
                r.mixture += blend(bits, w.mixer);
                r.changed += c.first != anchor.first || c.second != anchor.second;
                r.wins += bits < reference - 1e-8;
                r.losses += bits > reference + 1e-8;
            }
        }
        if (complete) {
            w.select(chosen[shift]);
            ready[shift] = true;
        }
        w = {};
    }

    void add(unsigned shift, const unsigned *s, unsigned p, bool bit) {
        current[shift].add(s, bit, p);
        if (current[shift].outcomes[0] + current[shift].outcomes[1] == window)
            finish(shift, true);
        ++seen;
    }

    void report() {
        for (unsigned i = 0; i < 8; ++i) finish(i, false);
        printf("seen %zu scored %zu rounds %zu mixer %.6f coin %.6f\n",
               seen, scored, rounds, mixer, coin);
        for (unsigned k = 0; k < rules; ++k) {
            auto &r = result[k];
            printf("%s %.6f mixture %.6f changed %zu wins %zu losses %zu\n",
                   names[k], r.bits, r.mixture, r.changed, r.wins, r.losses);
        }
    }
};
Study study;

// Positive control. Two copies of a strong signal compete with a weaker
// independent signal. The target is the XOR of the two distinct signals.
void demo() {
    for (unsigned i = 0; i < 2 * study.window; ++i) {
        bool a = i % 4 != 0, b = i / 4 % 8 == 0;
        unsigned s[n];
        std::fill_n(s, n, 2);
        s[0] = s[1] = a ? 0 : 4;
        s[2] = b ? 0 : 4;
        for (unsigned k = 0; k < 8; ++k) study.add(k, s, scale / 2, a != b);
    }
}
} // namespace

void observe_prediction(unsigned shift, const int *x, unsigned p, bool bit) {
    unsigned s[n];
    for (unsigned i = 0; i < n; ++i) s[i] = symbol(x[inputs[i]]);
    study.add(shift, s, p, bit);
}

int main(int argc, char **argv) {
    bool synthetic = argc == 3 && !strcmp(argv[2], "--demo");
    if (argc == 2 || synthetic) {
        if (!strcmp(argv[1], "256")) study.window = 256;
        if (!strcmp(argv[1], "1024")) study.window = 1024;
        if (!strcmp(argv[1], "4096")) study.window = 4096;
    }
    if (!study.window) {
        fprintf(stderr, "usage: distance {256|1024|4096} [--demo] < ATG11-archive\n");
        return 2;
    }
    try {
        if (synthetic) demo();
        else decompress(stdin, nullptr);
        study.report();
    } catch (const std::exception &e) {
        fprintf(stderr, "distance: %s\n", e.what());
        return 1;
    }
}
