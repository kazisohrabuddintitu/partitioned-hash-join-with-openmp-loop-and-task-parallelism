// hashjoin_omp_loop.cpp
//
// OpenMP loop-level parallel implementation of Partitioned Hash Join.
// Module 3 - SPM course a.y. 25/26
// Author: Kazi Sohrab Uddin Titu (715980)
//
// Parallelization strategy:
//
//   Partition phase (R and S independently):
//     a) #pragma omp parallel — each thread builds a local histogram over its
//        static chunk of the input. No synchronization needed.
//     b-c) Merge local histograms and compute exclusive prefix sum (sequential,
//          O(T*P) and O(P) respectively — negligible).
//     d) Per-thread write offsets derived from local histograms (sequential, O(T*P)).
//     e) #pragma omp parallel — each thread scatters its own records using its
//        pre-computed, non-overlapping write cursors. No synchronization needed.
//
//   Join phase:
//     #pragma omp parallel for schedule(dynamic) over partitions.
//     Dynamic scheduling redistributes work at runtime, naturally balancing load
//     under skewed workloads where partitions have very different sizes.
//     Each thread reuses one FlatHashMap across all its assigned partitions,
//     avoiding repeated heap allocation.
//     Three scalar reductions (join_count, checksum1, checksum2) are handled by
//     the OpenMP reduction clause.
//
//   The join schedule can be overridden at compile time:
//     make EXTRA_CXXFLAGS="-DOMP_JOIN_SCHEDULE=static"
//
// Usage:
//   ./hashjoin_omp_loop -nr NR -ns NS -seed SEED -max-key K -p P -t T [-skew FACTOR]
//
//   -skew FACTOR  Skewed dataset: 80% of keys drawn from [0, max_key/FACTOR),
//                 20% drawn uniformly from [0, max_key).
//                 FACTOR=1 (default) = uniform dataset.
//                 Requires max_key >= 2^33 for the multiply-shift hash to
//                 distribute keys across multiple partitions.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
#include <omp.h>

#ifndef OMP_JOIN_SCHEDULE
#define OMP_JOIN_SCHEDULE dynamic
#endif

// ------------------------------------------------------------
// Record
// ------------------------------------------------------------
struct Record { std::uint64_t key{}; };

// ------------------------------------------------------------
// Command-line parsing
// ------------------------------------------------------------
static bool read_arg_u64(int argc, char** argv, const std::string& name, std::uint64_t& out) {
    for (int i = 1; i + 1 < argc; ++i)
        if (name == argv[i]) { out = std::strtoull(argv[i+1], nullptr, 10); return true; }
    return false;
}
static void usage(const char* prog) {
    std::cerr
        << "Usage: " << prog
        << " -nr NR -ns NS -seed SEED -max-key K -p P -t T [-skew FACTOR]\n\n"
        << "  -skew FACTOR  80% keys from [0,max_key/FACTOR), 20% uniform (default: 1)\n";
}
static bool is_power_of_two(std::uint32_t x) { return x && !(x & (x - 1)); }

// ------------------------------------------------------------
// splitmix64
// ------------------------------------------------------------
static inline std::uint64_t splitmix64_mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline std::uint64_t splitmix64(std::uint64_t x) {
    return splitmix64_mix(x + 0x9e3779b97f4a7c15ULL);
}
static inline std::uint64_t splitmix64_next(std::uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    return splitmix64_mix(s);
}

// ------------------------------------------------------------
// Key generation
//
// skew_factor == 1  : uniform keys in [0, max_key)  (same as Module 2)
// skew_factor >  1  : 80% of keys in [0, max_key/skew_factor),
//                     20% uniform in [0, max_key).
//                     Uses two RNG steps per record in skewed mode.
// ------------------------------------------------------------
static std::vector<Record> generate_relation(
        std::size_t n, std::uint64_t seed, std::uint64_t max_key,
        std::uint64_t skew_factor = 1) {
    std::vector<Record> out(n);
    std::uint64_t state = seed;
    const std::uint64_t hot_max = (skew_factor > 1 && max_key >= skew_factor)
                                   ? max_key / skew_factor : max_key;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = splitmix64_next(state);
        if (skew_factor > 1) {
            const std::uint64_t sel = splitmix64_next(state);
            out[i].key = (sel % 10 < 8) ? (r % hot_max) : (r % max_key);
        } else {
            out[i].key = (max_key == 0) ? 0ULL : (r % max_key);
        }
    }
    return out;
}

// ------------------------------------------------------------
// Partition mapping: Module 1 multiply-shift hash (32-bit variant)
// Uses the upper 32 bits of the key. For meaningful distribution,
// max_key should be >= 2^33 so upper bits are non-zero.
// ------------------------------------------------------------
static constexpr std::uint32_t HASH_CONST32 = 0x9E3779B9U;

static inline std::uint32_t compute_partition_id(std::uint64_t key, std::uint32_t p) {
    const std::uint32_t shift = 32U - static_cast<std::uint32_t>(__builtin_ctz(p));
    const std::uint32_t hi    = static_cast<std::uint32_t>(key >> 32);
    return (hi * HASH_CONST32) >> shift;
}

// ------------------------------------------------------------
// FlatHashMap: open-addressing hash map (linear probing)
// One instance per thread, reused across all partitions that
// thread processes (amortizes allocation via prepare()).
// ------------------------------------------------------------
struct FlatHashMap {
    static constexpr std::uint64_t EMPTY_KEY = ~std::uint64_t{0};

    std::vector<std::uint64_t> keys;
    std::vector<std::uint32_t> vals;
    std::uint32_t mask{0};

    void prepare(std::size_t num_records) {
        std::uint32_t needed = 1;
        while (needed < 2 * num_records) needed <<= 1;
        if (needed > mask + 1) {
            keys.resize(needed);
            vals.resize(needed);
            mask = needed - 1;
        }
        std::fill(keys.begin(), keys.begin() + mask + 1, EMPTY_KEY);
        std::fill(vals.begin(), vals.begin() + mask + 1, std::uint32_t{0});
    }

    void increment(std::uint64_t key) {
        std::uint32_t h = static_cast<std::uint32_t>(
            (key * 0x9e3779b97f4a7c15ULL) >> 32) & mask;
        while (keys[h] != EMPTY_KEY && keys[h] != key) h = (h + 1) & mask;
        keys[h] = key;
        ++vals[h];
    }

    std::uint32_t find(std::uint64_t key) const {
        std::uint32_t h = static_cast<std::uint32_t>(
            (key * 0x9e3779b97f4a7c15ULL) >> 32) & mask;
        while (keys[h] != EMPTY_KEY && keys[h] != key) h = (h + 1) & mask;
        return (keys[h] == key) ? vals[h] : 0;
    }
};

// ------------------------------------------------------------
// Data structures
// ------------------------------------------------------------
struct PartitionedRelation {
    std::vector<Record>      data;
    std::vector<std::size_t> begin;
    std::vector<std::size_t> end;
};

struct JoinResult {
    std::uint64_t join_count = 0;
    std::uint64_t checksum1  = 0;
    std::uint64_t checksum2  = 0;
};

// ------------------------------------------------------------
// Local join on one partition (same as Module 2)
// ------------------------------------------------------------
static JoinResult join_one_partition(const PartitionedRelation& Rpart,
                                     const PartitionedRelation& Spart,
                                     std::uint32_t pid,
                                     FlatHashMap& countR) {
    JoinResult result{};
    const std::size_t r_begin = Rpart.begin[pid], r_end = Rpart.end[pid];
    const std::size_t s_begin = Spart.begin[pid], s_end = Spart.end[pid];

    if (r_begin == r_end || s_begin == s_end) return result;

    countR.prepare(r_end - r_begin);
    for (std::size_t i = r_begin; i < r_end; ++i)
        countR.increment(Rpart.data[i].key);

    for (std::size_t i = s_begin; i < s_end; ++i) {
        const std::uint64_t key = Spart.data[i].key;
        const std::uint32_t m   = countR.find(key);
        if (m > 0) {
            result.join_count += m;
            result.checksum1  += splitmix64(key) * m;
            result.checksum2  += splitmix64(key ^ 0x9e3779b97f4a7c15ULL) * m;
        }
    }
    return result;
}

// ------------------------------------------------------------
// Partition one relation using OpenMP loop-level parallelism
//
// Steps a-e mirror the Module 2 C++ threads implementation,
// replacing std::thread with #pragma omp parallel.
// ------------------------------------------------------------
static PartitionedRelation partition_relation_omp(
        const std::vector<Record>& rel, std::uint32_t P, int T) {
    const std::size_t N     = rel.size();
    const std::size_t chunk = (N + static_cast<std::size_t>(T) - 1)
                               / static_cast<std::size_t>(T);

    // Step a: each thread counts its chunk into its own histogram.
    std::vector<std::vector<std::size_t>> local_hist(
        T, std::vector<std::size_t>(P, 0));

    #pragma omp parallel num_threads(T)
    {
        const int tid = omp_get_thread_num();
        const std::size_t start = static_cast<std::size_t>(tid) * chunk;
        const std::size_t end   = std::min(start + chunk, N);
        auto& lh = local_hist[tid];
        for (std::size_t i = start; i < end; ++i)
            lh[compute_partition_id(rel[i].key, P)]++;
    }

    // Step b: merge into global histogram (sequential).
    std::vector<std::size_t> hist(P, 0);
    for (int t = 0; t < T; ++t)
        for (std::uint32_t p = 0; p < P; ++p)
            hist[p] += local_hist[t][p];

    // Step c: exclusive prefix sum (sequential).
    std::vector<std::size_t> beg(P, 0);
    {
        std::size_t running = 0;
        for (std::uint32_t p = 0; p < P; ++p) { beg[p] = running; running += hist[p]; }
    }

    // Step d: per-thread write offsets (sequential).
    std::vector<std::vector<std::size_t>> thread_offset(
        T, std::vector<std::size_t>(P, 0));
    for (std::uint32_t p = 0; p < P; ++p) {
        std::size_t off = beg[p];
        for (int t = 0; t < T; ++t) {
            thread_offset[t][p] = off;
            off += local_hist[t][p];
        }
    }

    // Step e: each thread scatters its own chunk using pre-assigned cursors.
    std::vector<Record> data(N);
    #pragma omp parallel num_threads(T)
    {
        const int tid = omp_get_thread_num();
        const std::size_t start = static_cast<std::size_t>(tid) * chunk;
        const std::size_t end   = std::min(start + chunk, N);
        std::vector<std::size_t> cursor = thread_offset[tid];
        for (std::size_t i = start; i < end; ++i) {
            const std::uint32_t pid = compute_partition_id(rel[i].key, P);
            data[cursor[pid]++]     = rel[i];
        }
    }

    std::vector<std::size_t> end_arr(P);
    for (std::uint32_t p = 0; p < P; ++p) end_arr[p] = beg[p] + hist[p];

    return PartitionedRelation{
        .data  = std::move(data),
        .begin = beg,
        .end   = end_arr
    };
}

// ------------------------------------------------------------
// Join phase: loop-level parallelism with dynamic scheduling
//
// #pragma omp parallel for schedule(OMP_JOIN_SCHEDULE) distributes
// partitions across threads. Dynamic scheduling rebalances at
// runtime so that threads with small partitions pick up more work,
// which is essential under skewed workloads.
//
// Each thread owns one FlatHashMap (indexed by thread ID) that is
// reused across all its assigned partitions, amortizing allocation.
// ------------------------------------------------------------
static JoinResult join_omp_loop(const PartitionedRelation& Rpart,
                                const PartitionedRelation& Spart,
                                std::uint32_t P, int T) {
    std::vector<FlatHashMap> maps(T);
    std::uint64_t jc = 0, cs1 = 0, cs2 = 0;

    #pragma omp parallel for num_threads(T) schedule(OMP_JOIN_SCHEDULE) \
        reduction(+: jc, cs1, cs2)
    for (std::uint32_t pid = 0; pid < P; ++pid) {
        FlatHashMap& countR     = maps[omp_get_thread_num()];
        const JoinResult local  = join_one_partition(Rpart, Spart, pid, countR);
        jc  += local.join_count;
        cs1 += local.checksum1;
        cs2 += local.checksum2;
    }

    return JoinResult{jc, cs1, cs2};
}

// ------------------------------------------------------------
// End-to-end parallel join with per-phase timing
// ------------------------------------------------------------
static JoinResult partitioned_hash_join_omp_loop(
        const std::vector<Record>& R,
        const std::vector<Record>& S,
        std::uint32_t P, int T,
        double& t_partition_R,
        double& t_partition_S,
        double& t_join) {
    using clk = std::chrono::steady_clock;

    auto t0    = clk::now();
    auto Rpart = partition_relation_omp(R, P, T);
    auto t1    = clk::now();
    auto Spart = partition_relation_omp(S, P, T);
    auto t2    = clk::now();
    auto total = join_omp_loop(Rpart, Spart, P, T);
    auto t3    = clk::now();

    t_partition_R = std::chrono::duration<double>(t1 - t0).count();
    t_partition_S = std::chrono::duration<double>(t2 - t1).count();
    t_join        = std::chrono::duration<double>(t3 - t2).count();
    return total;
}

// ------------------------------------------------------------
// Brute-force verifier (small inputs only)
// ------------------------------------------------------------
static JoinResult naive_join_verifier(const std::vector<Record>& R,
                                      const std::vector<Record>& S) {
    JoinResult r{};
    for (const auto& a : R)
        for (const auto& b : S)
            if (a.key == b.key) {
                r.join_count++;
                r.checksum1 += splitmix64(a.key);
                r.checksum2 += splitmix64(a.key ^ 0x9e3779b97f4a7c15ULL);
            }
    return r;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------
int main(int argc, char** argv) {
    std::uint64_t nr=0, ns=0, seed=0, max_key=0, p=0, t=0, skew=1;

    if (!read_arg_u64(argc, argv, "-nr",      nr)      ||
        !read_arg_u64(argc, argv, "-ns",      ns)      ||
        !read_arg_u64(argc, argv, "-seed",    seed)    ||
        !read_arg_u64(argc, argv, "-max-key", max_key) ||
        !read_arg_u64(argc, argv, "-p",       p)       ||
        !read_arg_u64(argc, argv, "-t",       t)) {
        usage(argv[0]);
        return 1;
    }
    read_arg_u64(argc, argv, "-skew", skew);

    const std::uint32_t P = static_cast<std::uint32_t>(p);
    const int            T = static_cast<int>(t);

    if (!is_power_of_two(P)) { std::cerr << "Error: P must be a power of two.\n"; return 1; }
    if (T <= 0)               { std::cerr << "Error: T must be >= 1.\n";            return 1; }

    const std::size_t NR = static_cast<std::size_t>(nr);
    const std::size_t NS = static_cast<std::size_t>(ns);

    const auto R = generate_relation(NR, seed,                          max_key, skew);
    const auto S = generate_relation(NS, seed ^ 0xdeadebdecdeedef1ULL, max_key, skew);

    double t_partition_R, t_partition_S, t_join;
    const auto wall0   = std::chrono::steady_clock::now();
    const JoinResult result = partitioned_hash_join_omp_loop(
        R, S, P, T, t_partition_R, t_partition_S, t_join);
    const auto wall1   = std::chrono::steady_clock::now();
    const double t_total = std::chrono::duration<double>(wall1 - wall0).count();

    std::cout << "NR=" << NR << " NS=" << NS << " P=" << P << " T=" << T
              << " seed=" << seed << " [0," << max_key << ")"
              << " skew=" << skew << "\n";
    std::cout << "join_count=" << result.join_count << "\n";
    std::cout << "checksum1="  << result.checksum1  << "\n";
    std::cout << "checksum2="  << result.checksum2  << "\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "t_partition_R=" << t_partition_R << " s\n";
    std::cout << "t_partition_S=" << t_partition_S << " s\n";
    std::cout << "t_join="        << t_join        << " s\n";
    std::cout << "t_total="       << t_total       << " s\n";

    // Correctness: brute-force check for small uniform inputs
    if (NR <= 500 && NS <= 500 && skew == 1) {
        const JoinResult naive = naive_join_verifier(R, S);
        const bool ok = result.join_count == naive.join_count &&
                        result.checksum1  == naive.checksum1  &&
                        result.checksum2  == naive.checksum2;
        std::cout << "naive_join_count=" << naive.join_count << "\n";
        std::cout << "naive_checksum1="  << naive.checksum1  << "\n";
        std::cout << "naive_checksum2="  << naive.checksum2  << "\n";
        std::cout << "correctness=" << (ok ? "PASS" : "FAIL") << "\n";
    }

    return 0;
}
