// hashjoin_seq.cpp
//
// Sequential reference implementation for Module 2.
// Partitioned Hash Join with Duplicates.
//
// This is the provided hashjoin_seq.cpp with two modifications:
//   1. compute_partition_id replaced with the Module 1 multiply-shift hash.
//   2. Per-phase timing added to support performance analysis.
//
// Usage:
//   ./hashjoin_seq -nr NR -ns NS -seed SEED -max-key K -p P
//
// Output:
//   join_count, checksum1, checksum2, time per phase, total time
//

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

// ------------------------------------------------------------
// Record definition
// ------------------------------------------------------------
struct Record {
    std::uint64_t key{};
};

// ------------------------------------------------------------
// Utility: command-line parsing
// ------------------------------------------------------------
static bool read_arg_u64(int argc, char** argv, const std::string& name, std::uint64_t& out) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (name == argv[i]) {
            out = std::strtoull(argv[i + 1], nullptr, 10);
            return true;
        }
    }
    return false;
}
static void usage(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " -nr NR -ns NS -seed SEED -max-key K -p P\n\n"
        << "Parameters:\n"
        << "  -nr         Number of records in relation R\n"
        << "  -ns         Number of records in relation S\n"
        << "  -seed       Deterministic seed\n"
        << "  -max-key    Keys are generated in [0, max-key)\n"
        << "  -p          Number of partitions (power of two)\n";
}
static bool is_power_of_two(std::uint32_t x) {
    return x != 0 && (x & (x - 1U)) == 0;
}

// ------------------------------------------------------------
// Deterministic pseudo-random generation (splitmix64)
// ------------------------------------------------------------
static inline std::uint64_t splitmix64_mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return x;
}
static inline std::uint64_t splitmix64(std::uint64_t x) {
    return splitmix64_mix(x + 0x9e3779b97f4a7c15ULL);
}
static inline std::uint64_t splitmix64_next(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    return splitmix64_mix(state);
}

static std::vector<Record> generate_relation(std::size_t n, std::uint64_t seed, std::uint64_t max_key) {
    std::vector<Record> out(n);
    std::uint64_t state = seed;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = splitmix64_next(state);
        out[i].key = (max_key == 0) ? 0ULL : (r % max_key);
    }
    return out;
}

// ------------------------------------------------------------
// Partition mapping: Module 1 multiply-shift hash (32-bit variant)
//
// Extracts the upper 32 bits of the key, multiplies by Knuth's
// 32-bit golden-ratio constant, then shifts right by (32 - log2(P)).
// Produces a partition ID in [0, P) for any power-of-two P.
// ------------------------------------------------------------
static constexpr std::uint32_t HASH_CONST32 = 0x9E3779B9U;

static inline std::uint32_t compute_partition_id(std::uint64_t key, std::uint32_t p) {
    const std::uint32_t shift = 32U - static_cast<std::uint32_t>(__builtin_ctz(p));
    const std::uint32_t hi    = static_cast<std::uint32_t>(key >> 32);
    return (hi * HASH_CONST32) >> shift;
}

// ------------------------------------------------------------
// Histogram
// ------------------------------------------------------------
static std::vector<std::size_t> compute_histogram(const std::vector<Record>& rel, std::uint32_t p) {
    std::vector<std::size_t> hist(p, 0);
    for (const auto& rec : rel) {
        ++hist[compute_partition_id(rec.key, p)];
    }
    return hist;
}

// ------------------------------------------------------------
// Prefix sum (exclusive scan)
// ------------------------------------------------------------
static std::vector<std::size_t> exclusive_prefix_sum(const std::vector<std::size_t>& hist) {
    std::vector<std::size_t> begin(hist.size(), 0);
    std::size_t running = 0;
    for (std::size_t p = 0; p < hist.size(); ++p) {
        begin[p] = running;
        running += hist[p];
    }
    return begin;
}

// ------------------------------------------------------------
// Scatter into a partitioned array
// ------------------------------------------------------------
static std::vector<Record> scatter_partitioned(const std::vector<Record>& rel,
                                               std::uint32_t p,
                                               const std::vector<std::size_t>& begin) {
    std::vector<Record> out(rel.size());
    std::vector<std::size_t> next = begin;
    for (const auto& rec : rel) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        out[next[pid]++] = rec;
    }
    return out;
}

// ------------------------------------------------------------
// Partitioned relation metadata
// ------------------------------------------------------------
struct PartitionedRelation {
    std::vector<Record>      data;
    std::vector<std::size_t> begin;
    std::vector<std::size_t> end;
};

// ------------------------------------------------------------
// Full partitioning pipeline for one relation
// ------------------------------------------------------------
static PartitionedRelation partition_relation(const std::vector<Record>& rel, std::uint32_t p) {
    const auto hist  = compute_histogram(rel, p);
    const auto begin = exclusive_prefix_sum(hist);
    auto data        = scatter_partitioned(rel, p, begin);

    std::vector<std::size_t> end(p, 0);
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        end[pid] = begin[pid] + hist[pid];
    }
    return PartitionedRelation{
        .data  = std::move(data),
        .begin = begin,
        .end   = end
    };
}

// ------------------------------------------------------------
// Join result
// ------------------------------------------------------------
struct JoinResult {
    std::uint64_t join_count = 0;
    std::uint64_t checksum1  = 0;
    std::uint64_t checksum2  = 0;
};

// ------------------------------------------------------------
// Local join on one partition
// ------------------------------------------------------------
static JoinResult join_one_partition(const PartitionedRelation& Rpart,
                                     const PartitionedRelation& Spart,
                                     std::uint32_t pid) {
    JoinResult result{};

    const std::size_t r_begin = Rpart.begin[pid];
    const std::size_t r_end   = Rpart.end[pid];
    const std::size_t s_begin = Spart.begin[pid];
    const std::size_t s_end   = Spart.end[pid];

    if (r_begin == r_end || s_begin == s_end) return result;

    // Build: count key occurrences in R_p
    std::unordered_map<std::uint64_t, std::uint32_t> countR;
    countR.reserve((r_end - r_begin) * 2);
    for (std::size_t i = r_begin; i < r_end; ++i) {
        ++countR[Rpart.data[i].key];
    }

    // Probe: for each key in S_p, accumulate matches weighted by multiplicity
    for (std::size_t i = s_begin; i < s_end; ++i) {
        const std::uint64_t key = Spart.data[i].key;
        const auto it = countR.find(key);
        if (it != countR.end()) {
            const std::uint64_t m = it->second;
            result.join_count += m;
            result.checksum1  += splitmix64(key) * m;
            result.checksum2  += splitmix64(key ^ 0x9e3779b97f4a7c15ULL) * m;
        }
    }
    return result;
}

// ------------------------------------------------------------
// Full sequential partitioned hash join (with per-phase timing)
// ------------------------------------------------------------
static JoinResult partitioned_hash_join_sequential(const std::vector<Record>& R,
                                                   const std::vector<Record>& S,
                                                   std::uint32_t p,
                                                   double& t_partition_R,
                                                   double& t_partition_S,
                                                   double& t_join) {
    using clock = std::chrono::steady_clock;

    auto t0 = clock::now();
    const PartitionedRelation Rpart = partition_relation(R, p);
    auto t1 = clock::now();
    const PartitionedRelation Spart = partition_relation(S, p);
    auto t2 = clock::now();

    JoinResult total{};
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        const JoinResult local = join_one_partition(Rpart, Spart, pid);
        total.join_count += local.join_count;
        total.checksum1  += local.checksum1;
        total.checksum2  += local.checksum2;
    }
    auto t3 = clock::now();

    t_partition_R = std::chrono::duration<double>(t1 - t0).count();
    t_partition_S = std::chrono::duration<double>(t2 - t1).count();
    t_join        = std::chrono::duration<double>(t3 - t2).count();

    return total;
}

// ------------------------------------------------------------
// Brute-force verifier for small inputs
// ------------------------------------------------------------
static JoinResult naive_join_verifier(const std::vector<Record>& R,
                                      const std::vector<Record>& S) {
    JoinResult result{};
    for (const auto& r : R) {
        for (const auto& s : S) {
            if (r.key == s.key) {
                result.join_count += 1;
                result.checksum1  += splitmix64(r.key);
                result.checksum2  += splitmix64(r.key ^ 0x9e3779b97f4a7c15ULL);
            }
        }
    }
    return result;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------
int main(int argc, char** argv) {
    std::uint64_t nr = 0, ns = 0, seed = 0, max_key = 0, p = 0;

    if (!read_arg_u64(argc, argv, "-nr",      nr)      ||
        !read_arg_u64(argc, argv, "-ns",      ns)      ||
        !read_arg_u64(argc, argv, "-seed",    seed)    ||
        !read_arg_u64(argc, argv, "-max-key", max_key) ||
        !read_arg_u64(argc, argv, "-p",       p)) {
        usage(argv[0]);
        return 1;
    }

    if (p > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Error: P too large.\n";
        return 1;
    }
    const std::uint32_t P = static_cast<std::uint32_t>(p);

    if (!is_power_of_two(P)) {
        std::cerr << "Error: P must be a power of two.\n";
        return 1;
    }

    const std::size_t NR = static_cast<std::size_t>(nr);
    const std::size_t NS = static_cast<std::size_t>(ns);

    // Input generation (not timed)
    const auto R = generate_relation(NR, seed,                          max_key);
    const auto S = generate_relation(NS, seed ^ 0xdeadebdecdeedef1ULL, max_key);

    // Run the join pipeline
    double t_partition_R, t_partition_S, t_join;
    const auto t0     = std::chrono::steady_clock::now();
    const JoinResult result = partitioned_hash_join_sequential(
        R, S, P, t_partition_R, t_partition_S, t_join);
    const auto t1     = std::chrono::steady_clock::now();
    const double t_total = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "NR=" << NR << " NS=" << NS << " P=" << P
              << " seed=" << seed << " [0," << max_key << ")\n";
    std::cout << "join_count=" << result.join_count << "\n";
    std::cout << "checksum1="  << result.checksum1  << "\n";
    std::cout << "checksum2="  << result.checksum2  << "\n";

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "t_partition_R=" << t_partition_R << " s\n";
    std::cout << "t_partition_S=" << t_partition_S << " s\n";
    std::cout << "t_join="        << t_join        << " s\n";
    std::cout << "t_total="       << t_total       << " s\n";

    // Correctness check for small inputs (outside timed region)
    if (NR <= 500 && NS <= 500) {
        const JoinResult naive = naive_join_verifier(R, S);
        const bool ok = (result.join_count == naive.join_count &&
                         result.checksum1  == naive.checksum1  &&
                         result.checksum2  == naive.checksum2);
        std::cout << "naive_join_count=" << naive.join_count << "\n";
        std::cout << "naive_checksum1="  << naive.checksum1  << "\n";
        std::cout << "naive_checksum2="  << naive.checksum2  << "\n";
        std::cout << "correctness=" << (ok ? "PASS" : "FAIL") << "\n";
    }

    return 0;
}
