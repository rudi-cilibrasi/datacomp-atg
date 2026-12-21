// Standalone pricing experiment. Reuse the actual codec without adding a
// stream version, a new decoder entry point or any work to the normal build.
#define ATG_PROBE
#include "atg.cpp"

namespace {
enum Source { direct, errors, delta, sources };
enum Plan { planes = sources, combined, bypass, plans };
constexpr const char *names[] = {"direct", "errors", "delta", "planes", "combined", "bypass"};
constexpr unsigned entry_bytes = 8, directory_bytes = 2;

struct Tile {
    Bytes raw, mistakes;
    size_t emitted = 0;
};

struct Choice {
    unsigned source = 0, width = 0;
    Bytes packed;

    size_t cost() const { return entry_bytes + packed.size(); }
};

// Recording and replay run sequentially in the diagnostic. During replay
// only selected literals bypass the arithmetic coder. The model still sees
// the exact decoded bits, including every prefix of the current byte.
struct Trace {
    unsigned size;
    size_t bits = 0;
    std::vector<Tile> tiles;
    struct Replacement { unsigned source; Bytes bytes; };
    std::vector<Replacement> replacements;

    bool literal(Coder &coder, bool bit, unsigned p) {
        size_t index = bits / 8 / size, offset = bits / 8 % size;
        unsigned shift = 7 - bits % 8;
        ++bits;
        bool guess = p < scale / 2;
        if (replacements.empty()) {
            if (index == tiles.size()) tiles.emplace_back();
            Tile &t = tiles[index];
            if (shift == 7) {
                t.raw.push_back(0);
                t.mistakes.push_back(0);
            }
            t.raw.back() |= unsigned(bit) << shift;
            t.mistakes.back() |= unsigned(bit != guess) << shift;
            size_t before = coder.packed.size();
            coder.code(bit, p);
            t.emitted += coder.packed.size() - before;
        } else {
            const auto &r = replacements.at(index);
            if (r.bytes.empty()) return coder.code(bit, p);
            bool restored = (r.bytes.at(offset) >> shift) & 1;
            if (r.source == errors) restored ^= guess;
            if (!coder.decoding && bit != restored) throw Error("incorrect prediction residual");
            bit = restored;
        }
        return bit;
    }

    void restart() { bits = 0; }
};

Trace *active;

struct Stats {
    size_t bytes = 9, used = 0, factored = 0, metadata = 0;
    size_t by_source[sources]{};
};

struct Report {
    size_t input = 0, baseline = 9, tiles = 0;
    Stats plan[plans];
};

using Options = std::array<Choice, plans>;

// Width one is the plane-only control. Even one term would require
// rows + 1 bits, more than the largest possible residual entropy.
Options search(Tile &tile) {
    Options out;
    if (tile.raw.size() + entry_bytes < tile.emitted)
        out[bypass] = {direct, 1, tile.raw};
    Bytes differences = tile.raw;
    for (size_t i = differences.size() - 1; i; --i)
        differences[i] = Byte(differences[i] - differences[i-1]);
    for (unsigned kind = 0; kind < sources; ++kind) {
        Bytes &bytes = kind == direct ? tile.raw : kind == errors ? tile.mistakes : differences;
        auto attempt = [&](unsigned width) {
            Choice choice{kind, width, {}};
            factor::code(bytes, choice.packed, width, false);
            auto consider = [&](Choice &best) {
                if (choice.cost() < tile.emitted && (!best.width || choice.cost() < best.cost()))
                    best = choice;
            };
            if (width == 1) consider(out[planes]);
            consider(out[kind]);
            consider(out[combined]);
        };
        if (tile.emitted <= entry_bytes + 10) continue;
        attempt(1);
        unsigned sampled = factor::rank_width(bytes);
        for (unsigned w : {16u, 32u, 64u, 128u, 256u})
            if (bytes.size() >= 8 * w && w != sampled) attempt(w);
        if (sampled) attempt(sampled);
    }
    return out;
}

// Size a sparse directory with four uint16 fields per selected tile:
// index, literal count, source + width, payload length. The tile size
// fits in the top two bits of the directory count. Two unused layout
// bits signal a directory and whether to reset statistics afterwards.
void price(unsigned plan, Trace &trace, const std::vector<Options> &options,
           const Stream &start, const Bytes &original, unsigned width,
           bool recall, size_t baseline, Stats &total) {
    Stats trial;
    trial.bytes = 0;
    trace.replacements.clear();
    trace.replacements.resize(options.size());
    for (unsigned i = 0; i < options.size(); ++i) {
        const Choice &choice = options[i][plan];
        if (!choice.width) continue;
        ++trial.used;
        ++trial.by_source[choice.source];
        trial.bytes += choice.packed.size();
        auto &r = trace.replacements[i];
        r.source = choice.source;
        if (plan == bypass) {
            r.bytes = choice.packed;
            continue;
        }
        r.bytes.resize(trace.tiles[i].raw.size());
        Bytes payload = choice.packed;
        if (factor::code(r.bytes, payload, choice.width, true)) ++trial.factored;
        if (r.source == delta)
            for (size_t j = 1; j < r.bytes.size(); ++j) r.bytes[j] += r.bytes[j-1];
    }
    if (!trial.used) {
        total.bytes += baseline;
        return;
    }
    trial.metadata = directory_bytes + entry_bytes * trial.used;
    trial.bytes += trial.metadata;

    // Re-encode the entire surviving arithmetic stream. The emitted-byte
    // count used for shortlisting tiles can move at interval boundaries.
    Bytes packed;
    auto replay = [&](bool decode) {
        Stream copy = start;
        Bytes bytes = decode ? Bytes(original.size()) : original;
        trace.restart();
        transform(bytes, packed, width, Mode::aligned, decode, &copy, recall);
        if (bytes != original) throw Error("probe replay mismatch");
    };
    replay(false);
    trial.bytes += packed.size();
    if (trial.bytes >= baseline) {
        total.bytes += baseline;
        return;
    }
    replay(true);
    total.bytes += trial.bytes;
    total.used += trial.used;
    total.factored += trial.factored;
    total.metadata += trial.metadata;
    for (unsigned k = 0; k < sources; ++k) total.by_source[k] += trial.by_source[k];
}

Report measure(FILE *in, unsigned tile_size) {
    Report report;
    Stream state(History::merged, Mixing::combined);
    Bytes data(large_block);
    while (size_t n = fread(data.data(), 1, large_block, in)) {
        data.resize(n);
        report.input += n;
        report.baseline += 16;
        for (auto &s : report.plan) s.bytes += 16;
        if (n <= 4) {
            report.baseline += n;
            for (auto &s : report.plan) s.bytes += n;
            break;
        }
        Layout grid = n < 8 ? Layout{} : layout(data, Mode::aligned);
        bool recall = state.memory->useful(data);
        Stream next = state;
        Trace trace{};
        trace.size = tile_size;
        active = &trace;
        Bytes normal;
        transform(data, normal, grid.width, Mode::aligned, false, &next, recall);
        size_t baseline = std::min(n, normal.size());
        if (grid.score >= 750) {
            Bytes alternative;
            transform(data, alternative, grid.width, Mode::adaptive, false);
            baseline = std::min(baseline, alternative.size());
        }
        report.baseline += baseline;
        report.tiles += trace.tiles.size();
        std::vector<Options> options;
        for (auto &t : trace.tiles) options.push_back(search(t));
        for (unsigned j = 0; j < plans; ++j)
            price(j, trace, options, state, data, grid.width, recall, baseline, report.plan[j]);
        active = nullptr;

        // Match the original ATG11 boundary state even if a local trial
        // beat a raw or grid block. This makes later blocks comparable.
        if (baseline == n || baseline < normal.size()) next.stats.reset();
        next.memory->remember(data);
        state = std::move(next);
        data.resize(large_block);
    }
    if (ferror(in)) throw Error("probe read failed");
    return report;
}
} // namespace

bool probe_literal(Coder &coder, bool bit, unsigned p) {
    return active->literal(coder, bit, p);
}

int main(int argc, char **argv) {
    unsigned size = 0;
    if (argc == 2) {
        if (!strcmp(argv[1], "1024")) size = 1024;
        if (!strcmp(argv[1], "4096")) size = 4096;
        if (!strcmp(argv[1], "16384")) size = 16384;
    }
    if (!size) {
        fprintf(stderr, "usage: probe {1024|4096|16384} < input\n");
        return 2;
    }
    try {
        Report report = measure(stdin, size);
        printf("input %zu ATG11 %zu tiles %zu\n", report.input, report.baseline, report.tiles);
        for (unsigned j = 0; j < plans; ++j) {
            const Stats &s = report.plan[j];
            printf("%s %zu used %zu factored %zu metadata %zu from_direct %zu from_errors %zu from_delta %zu\n",
                   names[j], s.bytes, s.used, s.factored, s.metadata,
                   s.by_source[direct], s.by_source[errors], s.by_source[delta]);
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "probe: %s\n", e.what());
        return 1;
    }
}
