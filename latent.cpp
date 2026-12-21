// In-memory description-length experiment. Reuse the real binary coder.
#define ATG_LATENT
#include "atg.cpp"

#include <numeric>
#include <map>
#include <charconv>

namespace {
using Row = uint64_t;
using Rows = std::vector<Row>;
constexpr unsigned limit = 65536, fields = 64;
unsigned bit(Row r, unsigned j) { return (r >> j) & 1; }

Rows records(const Bytes &data, unsigned width) {
    Rows rows((data.size()+width-1)/width);
    for (unsigned i = 0; i < data.size(); ++i)
        rows[i/width] |= Row(data[i]) << (8*(i%width));
    return rows;
}

void put(Bytes &out, uint32_t n) {
    for (int k = 0; k < 4; ++k) out.push_back(n >> (8*k));
}

struct Reader {
    const Bytes &buf;
    size_t pos = 0;
    unsigned byte() { return buf.at(pos++); }
    unsigned word() {
        unsigned value = 0;
        for (int k = 0; k < 4; ++k) value |= byte() << (8*k);
        return value;
    }
    Bytes take(unsigned n) {
        if (n > buf.size()-pos) throw Error("short latent payload");
        pos += n;
        return Bytes(buf.begin()+pos-n, buf.begin()+pos);
    }
};

// K=0 uses independent columns. K=1 is a directed tree of observed
// columns. K=2,4 sum over a shared hidden state separately for each row.
struct Group {
    unsigned k = 0;
    Bytes cols, params;
    size_t bytes = 0;
    unsigned stride() const { return cols.size()+1; }
    unsigned param_size() const { return k == 1 ? cols.size() : k*stride(); }

    void code(Rows &rows, Bytes &payload, bool decode) const {
        Coder coder{payload, decode};
        Counts counts[fields][2]{};
        for (Row &row : rows) {
            uint64_t weight[4]{};
            if (k > 1)
                for (unsigned z = 0; z < k; ++z) weight[z] = params[z*stride()]+1;
            for (unsigned i = 0; i < cols.size(); ++i) {
                unsigned field = cols[i];
                bool y = bit(row,field);
                if (k <= 1) {
                    unsigned context = k && params[i] != 255 ? bit(row,params[i]) : 0;
                    Counts &c = counts[i][context];
                    y = coder.code(y, c.predict(scale/2, 1));
                    c.learn(y);
                } else {
                    // Contract the hidden index with the fields already
                    // decoded. Quantized emissions are odd multiples of 1/512.
                    uint64_t mass[4], sum = 0, ones = 0;
                    for (unsigned z = 0; z < k; ++z) {
                        sum += weight[z];
                        mass[z] = weight[z] * (2*params[z*stride()+1+i]+1);
                        ones += mass[z];
                    }
                    y = coder.code(y, scale - (ones*128 + sum/2)/sum);
                    uint64_t total = y ? ones : sum*512-ones;
                    for (unsigned z = 0; z < k; ++z) {
                        uint64_t m = y ? mass[z] : weight[z]*512-mass[z];
                        weight[z] = 1 + ((m << 20) + total/2)/total;
                    }
                }
                if (decode && y) row |= Row(1) << field;
            }
        }
        coder.finish();
    }

    Bytes encode(Rows &rows) const {
        Bytes payload;
        code(rows, payload, false);
        Bytes out{Byte(k), Byte(cols.size())};
        out.insert(out.end(), cols.begin(), cols.end());
        out.insert(out.end(), params.begin(), params.end());
        put(out, payload.size());
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    }
};

using Forest = std::vector<Group>;
size_t price(const Forest &forest) {
    size_t total = 0;
    for (auto &g : forest) total += g.bytes;
    return total;
}

// Only this experiment reads these descriptions. No new ATG stream type.
Bytes describe(const Bytes &data, unsigned width, const Forest &forest) {
    Bytes out{'L','T','N','1'};
    put(out,data.size());
    put(out,crc32(data));
    out.push_back(width);
    out.push_back(forest.size());
    if (!width) out.insert(out.end(), data.begin(), data.end());
    else {
        Rows rows = records(data,width);
        for (auto &g : forest) {
            Bytes encoded = g.encode(rows);
            out.insert(out.end(), encoded.begin(), encoded.end());
        }
    }
    return out;
}

Bytes restore(const Bytes &wire) {
    Reader in{wire};
    if (in.take(4) != Bytes{'L','T','N','1'}) throw Error("bad latent signature");
    unsigned n = in.word(), crc = in.word(), width = in.byte(), groups = in.byte();
    if (n > limit || width > 8 || (!width != !groups)) throw Error("bad latent header");
    Bytes data;
    if (!width) data = in.take(n);
    else {
        Rows rows((n+width-1)/width);
        bool seen[fields]{};
        unsigned count = 0;
        for (unsigned i = 0; i < groups; ++i) {
            Group g;
            g.k = in.byte();
            if (g.k > 4 || g.k == 3) throw Error("invalid state count");
            g.cols = in.take(in.byte());
            g.params = in.take(g.param_size());
            for (unsigned j = 0; j < g.cols.size(); ++j) {
                unsigned f = g.cols[j];
                if (f >= 8*width || seen[f]) throw Error("bad latent field");
                if (g.k == 1 && g.params[j] != 255 &&
                    (g.params[j] >= 8*width || !seen[g.params[j]])) throw Error("bad parent");
                seen[f] = true;
                ++count;
            }
            Bytes payload = in.take(in.word());
            g.code(rows,payload,true);
        }
        if (count != width*8) throw Error("incomplete latent model");
        for (unsigned i = 0; i < n; ++i) data.push_back(rows[i/width] >> (8*(i%width)));
    }
    if (in.pos != wire.size() || crc32(data) != crc) throw Error("latent replay failed");
    return data;
}

// Conditional coding distances on columns of the observation matrix.
using Matrix = std::array<std::array<double, fields>, fields>;
struct Relations {
    Matrix distance{}, cooccurrence{}, gain{};
    Relations(const Rows &rows, unsigned size) {
        unsigned n = rows.size();
        std::vector<double> half(n+1), full(n+1);
        for (unsigned i = 0; i < n; ++i) {
            half[i+1] = half[i]+std::log2(i+.5);
            full[i+1] = full[i]+std::log2(i+1.);
        }
        auto cost = [&](unsigned a, unsigned total) {
            return full[total]-half[a]-half[total-a];
        };
        unsigned freq[fields]{}, both[fields][fields]{};
        for (Row row : rows)
            for (unsigned i = 0; i < size; ++i) if (bit(row,i)) {
                ++freq[i];
                for (unsigned j = 0; j < i; ++j) both[i][j] += bit(row,j);
            }
        for (unsigned i = 0; i < size; ++i)
            for (unsigned j = 0; j < i; ++j) {
                unsigned a = freq[i], b = freq[j], c = both[i][j];
                double x = cost(a,n), y = cost(b,n);
                double xy = cost(c,b)+cost(a-c,n-b);
                double yx = cost(c,a)+cost(b-c,n-a);
                gain[i][j] = x-xy;
                gain[j][i] = y-yx;
                distance[i][j] = distance[j][i] = std::min(1.,std::max(xy,yx)/std::max(x,y));
                double d = 2;
                if (c && std::min(a,b) < n)
                    d = std::log(double(std::max(a,b))/c)/std::log(double(n)/std::min(a,b));
                cooccurrence[i][j] = cooccurrence[j][i] = d;
            }
    }

    // Greedily connect the best remaining child to an observed parent.
    Group observed(const Bytes &cols) const {
        Group g{1, {}, {}};
        Bytes available = cols;
        while (!available.empty()) {
            unsigned best = 0, parent = 255;
            double score = 0;
            for (unsigned i = 0; i < available.size(); ++i)
                for (Byte p : g.cols) if (gain[available[i]][p] > score) {
                    best = i;
                    parent = p;
                    score = gain[available[i]][p];
                }
            g.cols.push_back(available[best]);
            g.params.push_back(parent);
            available.erase(available.begin()+best);
        }
        return g;
    }
};

// Fit a mixture of Bernoulli products. Seed the latent states from the
// most connected bit and, for four states, a less redundant second bit.
Group fit(const Rows &rows, const Bytes &cols, const Relations &rel, unsigned k) {
    using Weights = std::array<double,4>;
    unsigned m = std::min<unsigned>(2048,rows.size());
    std::vector<Weights> resp(m);
    auto sample = [&](unsigned t) { return rows[size_t(t)*rows.size()/m]; };
    auto pivot = [&](int skip) {
        double best = -1;
        unsigned result = cols.front();
        for (Byte i : cols) {
            if (i == skip) continue;
            double score = 0;
            for (Byte j : cols) score += std::max(0.,rel.gain[j][i]);
            if (skip >= 0) score *= rel.distance[i][skip];
            if (score > best) {
                best = score;
                result = i;
            }
        }
        return result;
    };
    unsigned a = pivot(-1), b = pivot(a);
    for (unsigned t = 0; t < m; ++t) {
        unsigned state = bit(sample(t),a) + (k == 4 ? 2*bit(sample(t),b) : 0);
        for (unsigned z = 0; z < k; ++z) resp[t][z] = .05/k + .95*(state == z);
    }

    Weights prior, prob[fields];
    for (unsigned iter = 0; iter < 12; ++iter) {
        for (unsigned z = 0; z < k; ++z) {
            double mass = 0, ones[fields]{};
            for (unsigned t = 0; t < m; ++t) {
                double weight = resp[t][z];
                mass += weight;
                Row row = sample(t);
                for (Byte j : cols) ones[j] += weight * bit(row,j);
            }
            prior[z] = (mass+.5)/(m+.5*k);
            for (Byte j : cols) prob[j][z] = (ones[j]+.5)/(mass+1);
        }
        if (iter == 11) break;
        double change = 0;
        for (unsigned t = 0; t < m; ++t) {
            Row row = sample(t);
            Weights next{};
            double total = 0;
            for (unsigned z = 0; z < k; ++z) {
                double p = prior[z];
                for (Byte j : cols) p *= bit(row,j) ? prob[j][z] : 1-prob[j][z];
                next[z] = p;
                total += p;
            }
            for (unsigned z = 0; z < k; ++z) {
                change += std::abs(resp[t][z] - next[z]/total);
                resp[t][z] = next[z]/total;
            }
        }
        if (change < .0001*m) break;
    }
    Group g{k, cols, {}};
    for (unsigned z = 0; z < k; ++z) {
        g.params.push_back(std::clamp(int(prior[z]*256+.5),1,256)-1);
        for (Byte j : cols) g.params.push_back(std::min(255,int(prob[j][z]*256)));
    }
    return g;
}

enum Method { independent, observed, adjacent, distance_tree, contexts, methods };
constexpr const char *names[] = {"independent", "observed", "adjacent", "distance", "contexts"};

struct Search {
    Rows rows;
    Bytes fields_in_order;
    Relations rel;
    std::map<Row,Group> cache;

    Search(const Bytes &data, unsigned width)
        : rows(records(data,width)), fields_in_order(width*8), rel(rows,width*8) {
        std::iota(fields_in_order.begin(),fields_in_order.end(),0);
    }

    Group evaluate(Group candidate) {
        candidate.bytes = candidate.encode(rows).size();
        return candidate;
    }

    // Price every proposed group by serializing it. Keep one group if
    // it beats the cheapest partitions of both children together.
    Forest merge(Bytes cols, Forest children) {
        std::sort(cols.begin(),cols.end());
        Row mask = 0;
        for (Byte j : cols) mask |= Row(1)<<j;
        auto entry = cache.find(mask);
        if (entry == cache.end()) {
            Group best = evaluate({0,cols,{}});
            auto compare = [&](Group g) {
                g = evaluate(std::move(g));
                if (g.bytes < best.bytes) best = std::move(g);
            };
            if (cols.size() >= 2) compare(rel.observed(cols));
            if (cols.size() >= 3) compare(fit(rows,cols,rel,2));
            if (cols.size() >= 4) compare(fit(rows,cols,rel,4));
            entry = cache.emplace(mask,std::move(best)).first;
        }
        if (!children.empty() && price(children) < entry->second.bytes) return children;
        return {entry->second};
    }

    Forest contiguous(const Bytes &cols) {
        if (cols.size() == 1) return merge(cols,{});
        auto mid = cols.begin()+cols.size()/2;
        Forest left = contiguous(Bytes(cols.begin(),mid));
        Forest right = contiguous(Bytes(mid,cols.end()));
        left.insert(left.end(),right.begin(),right.end());
        return merge(cols,std::move(left));
    }

    Forest cluster(Matrix d) {
        std::vector<Bytes> nodes;
        std::vector<Forest> cuts;
        for (Byte j : fields_in_order) {
            nodes.push_back({j});
            cuts.push_back(merge({j},{}));
        }
        // Average linkage updates the distance to a union by group size.
        for (size_t step = 1; step < nodes.size(); ++step) {
            double best = 1e100;
            unsigned a = 0, b = 0;
            for (unsigned i = 0; i < nodes.size(); ++i)
                for (unsigned j = i+1; j < nodes.size(); ++j)
                    if (!nodes[i].empty() && !nodes[j].empty() && d[i][j] < best) {
                        best = d[i][j];
                        a = i;
                        b = j;
                    }
            unsigned x = nodes[a].size(), y = nodes[b].size();
            for (unsigned i = 0; i < nodes.size(); ++i)
                d[i][a] = d[a][i] = (x*d[i][a]+y*d[i][b])/(x+y);
            nodes[a].insert(nodes[a].end(),nodes[b].begin(),nodes[b].end());
            nodes[b].clear();
            cuts[a].insert(cuts[a].end(),cuts[b].begin(),cuts[b].end());
            cuts[a] = merge(nodes[a],std::move(cuts[a]));
        }
        return cuts[0];
    }
};

struct Model {
    unsigned width = 0;
    Forest forest;
    size_t size = SIZE_MAX;
    size_t verify(const Bytes &data) const {
        Bytes wire = describe(data,width,forest);
        if (restore(wire) != data) throw Error("lossless check failed");
        return wire.size();
    }
    void print(const char *name, const Bytes &test) const {
        printf("{\"method\":\"%s\",\"width\":%u,\"bytes\":%zu,\"test\":%zu,\"groups\":[",
               name,width,size,test.empty() ? 0 : verify(test));
        for (unsigned i = 0; i < forest.size(); ++i) {
            const auto &g = forest[i];
            printf("%s{\"k\":%u,\"bytes\":%zu,\"cols\":[",i ? "," : "",g.k,g.bytes);
            for (unsigned j = 0; j < g.cols.size(); ++j) printf("%s%u",j ? "," : "",g.cols[j]);
            printf("],\"params\":[");
            for (unsigned j = 0; j < g.params.size(); ++j) printf("%s%u",j ? "," : "",g.params[j]);
            printf("]}");
        }
        puts("]}");
    }
};

void analyze(const Bytes &data, unsigned fixed, const Bytes &test) {
    Model raw;
    raw.size = raw.verify(data);
    Model models[methods];
    for (unsigned width : {1u,2u,4u,8u}) {
        if (fixed && width != fixed) continue;
        if (data.empty()) break;
        Search search(data,width);
        auto update = [&](Method m, Forest forest) {
            size_t bytes = 14 + price(forest);
            if (bytes < models[m].size) models[m] = {width,std::move(forest),bytes};
        };
        update(independent,{search.evaluate({0,search.fields_in_order,{}})});
        update(observed,{search.evaluate(search.rel.observed(search.fields_in_order))});
        update(adjacent,search.contiguous(search.fields_in_order));
        update(distance_tree,search.cluster(search.rel.distance));
        update(contexts,search.cluster(search.rel.cooccurrence));
    }
    raw.print("raw",test);
    for (unsigned i = 0; i < methods && !data.empty(); ++i) {
        if (models[i].verify(data) != models[i].size) throw Error("incorrect model price");
        models[i].print(names[i],test);
    }
}
} // namespace

bool parse(const char *s, unsigned &value) {
    const char *end = s + strlen(s);
    auto r = std::from_chars(s,end,value);
    return r.ec == std::errc{} && r.ptr == end;
}

int main(int argc, char **argv) {
    unsigned fixed = 0, split = 0;
    if (argc != 3 || !parse(argv[1],fixed) || !parse(argv[2],split) ||
        (fixed && fixed != 1 && fixed != 2 && fixed != 4 && fixed != 8)) {
        fprintf(stderr,"usage: latent {0|1|2|4|8} TRAIN_BYTES < sample\n");
        return 2;
    }
    try {
        Bytes data(limit+1);
        size_t n = fread(data.data(),1,data.size(),stdin);
        if (ferror(stdin) || n > limit || split > n) throw Error("invalid sample or split (max 65536 bytes)");
        data.resize(n);
        if (!split) split = n;
        Bytes test(data.begin()+split,data.end());
        data.resize(split);
        analyze(data,fixed,test);
    } catch (const std::exception &e) {
        fprintf(stderr,"latent: %s\n",e.what());
        return 1;
    }
}
