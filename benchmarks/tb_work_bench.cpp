// How much of the dense sweep's work is actually needed?
//
// The GPU sweep recomputes every live position on every pass. A position's value
// depends only on its children, so it can change only if a child changed on the
// pass before. This counts, for each pass:
//   * needed  — live positions with at least one child that just changed (all of
//               them on pass 1, which also picks up results from captures)
//   * changed — live positions whose value did change
// It also counts how many child lookups would leave a GPU if the table were cut
// into equal index ranges. The index is ordered by king pair, so only king moves
// can cross a cut.
//
// These are counts, not timings, so they do not depend on the machine. live x
// passes / needed is an UPPER limit on what a frontier solver could save: finding
// the needed positions (un-moves, duplicate removal, a work-list) is not free.
//
// The counting runs the same Jacobi iteration as cuda/sweep_check.cu, but stores
// the child indices once instead of regenerating moves on every pass. That needs
// ~200 MB at 4 pieces and would need tens of GB at 5, which is why the real
// solver does not do it; here it turns minutes into seconds.
//
// Usage: tb_work_bench [--csv FILE] [--check] [MATERIAL...]   (default: KBNK KQKR KRKN)
//   --check  also run the project's own solver and require an identical table

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "movegen_device.hpp"
#include "parallel_for.hpp"
#include "slider.hpp"
#include "slider_device.hpp"
#include "tb_material.hpp"
#include "tb_sweep_setup.hpp"

namespace {

constexpr int kKingPairs = 462;  // canonical king pairs: the index's leading digit

// Forward graph in CSR form. Captures lead to finished tables, so their best
// result is folded into one constant per position.
struct Graph {
    std::vector<uint8_t>  state;
    std::vector<uint64_t> first;  // children of i are child[first[i] .. first[i+1])
    std::vector<uint32_t> child;
    std::vector<int16_t>  best_capture;
};

// Calls fn(captured_group or -1, position after the move) for each legal move.
template <class Fn>
void for_each_move(const tb::SweepSetup& s, const slider::DeviceSliders& sliders,
                   std::size_t i, Fn&& fn) {
    int sq[tb::kDevMaxMen];
    int bit;
    tb::comb_decode(i, sq, &bit, s.kt, s.mat);
    Position pos = tb::sweep_make_position(sq, bit ? Color::Black : Color::White, s.mat);
    const Color us = pos.side_to_move, them = ~us;
    MoveList pseudo;
    movegen_dev::generate_pseudo_legal(pos, pseudo, sliders);
    for (int k = 0; k < pseudo.size(); ++k) {
        const Move m = pseudo[k];
        StateInfo st;
        movegen_dev::make_move(pos, m, st);
        if (!movegen_dev::is_attacked(pos, movegen_dev::king_square(pos, us), them, sliders)) {
            int captured = -1;
            for (int g = 0; g < s.mat.num_groups && captured < 0; ++g) {
                const tb::DeviceGroup& G = s.mat.groups[g];
                if (tb::dev_popcount(pos.by_type[G.type] & pos.by_color[G.color]) < G.count) captured = g;
            }
            fn(captured, pos);
        }
        movegen_dev::unmake_move(pos, m, st);
    }
}

Graph build_graph(const tb::SweepSetup& s) {
    slider::DeviceSliders sliders;
    slider::get_device_sliders(sliders);
    std::vector<tb::DeviceSub> subs(static_cast<std::size_t>(s.mat.num_groups));
    s.device_subs(subs.data());
    const int threads = default_threads();

    Graph g;
    g.state = tb::classify_on_host(s, threads);
    g.first.assign(s.N + 1, 0);
    g.best_capture.assign(s.N, static_cast<int16_t>(-(tb::MATE + 1)));

    // Two passes, count then fill, so the child array is allocated exactly once.
    parallel_for(s.N, threads, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            if (g.state[i] != tb::SW_SOLVE) continue;
            for_each_move(s, sliders, i, [&](int captured, const Position& p) {
                if (captured < 0) { ++g.first[i + 1]; return; }
                const tb::DeviceSub& sub = subs[static_cast<std::size_t>(captured)];
                const int v = sub.draw ? 0 : sub.value[tb::sweep_encode_position(p, s.kt, sub.mat)];
                const int cand = tb::sweep_age(-v);
                if (cand > g.best_capture[i]) g.best_capture[i] = static_cast<int16_t>(cand);
            });
        }
    });
    for (std::size_t i = 0; i < s.N; ++i) g.first[i + 1] += g.first[i];
    g.child.resize(g.first[s.N]);
    parallel_for(s.N, threads, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) {
            if (g.state[i] != tb::SW_SOLVE) continue;
            uint64_t at = g.first[i];
            for_each_move(s, sliders, i, [&](int captured, const Position& p) {
                if (captured < 0)
                    g.child[at++] = static_cast<uint32_t>(tb::sweep_encode_position(p, s.kt, s.mat));
            });
        }
    });
    return g;
}

double lookups_leaving(const Graph& g, std::size_t n, int gpus) {
    const std::size_t per_king_pair = n / kKingPairs;
    auto owner = [&](std::size_t i) { return i / per_king_pair * static_cast<std::size_t>(gpus) / kKingPairs; };
    uint64_t crossing = 0;
    for (std::size_t i = 0; i < n; ++i)
        for (uint64_t k = g.first[i]; k < g.first[i + 1]; ++k) crossing += owner(i) != owner(g.child[k]);
    return 100.0 * static_cast<double>(crossing) / static_cast<double>(g.child.size());
}

bool run(const char* material, std::FILE* csv, bool check) {
    std::vector<tb::Piece> extras;
    std::string name;
    if (!tb::parse_material(material, extras, name)) {
        std::fprintf(stderr, "%s: not a pawnless material with up to 4 pieces\n", material);
        return false;
    }
    const tb::CombIndex index(extras);
    const auto setup = tb::build_sweep_setup(index);
    if (!setup) return false;
    const std::size_t n = setup->N;
    const Graph g = build_graph(*setup);
    const int threads = default_threads();

    std::vector<int16_t> old_v(n);
    uint64_t live = 0;
    for (std::size_t i = 0; i < n; ++i) {
        old_v[i] = tb::sweep_start_value(g.state[i]);
        live += g.state[i] == tb::SW_SOLVE;
    }
    std::vector<int16_t> new_v = old_v;
    std::vector<uint8_t> was_changed(n, 1), is_changed(n, 0);  // all 1: pass 1 checks everything

    uint64_t total_needed = 0, total_changed = 0;
    int pass = 0;
    for (bool again = true; again;) {
        ++pass;
        std::atomic<uint64_t> needed{0}, changed{0};
        parallel_for(n, threads, [&](std::size_t lo, std::size_t hi) {
            uint64_t my_needed = 0, my_changed = 0;
            for (std::size_t i = lo; i < hi; ++i) {
                // Written for every index: the two flag buffers swap, so a skipped
                // one would keep its "all changed" start value and be seen later.
                is_changed[i] = 0;
                if (g.state[i] != tb::SW_SOLVE) continue;
                bool need = pass == 1;
                int best = g.best_capture[i];
                for (uint64_t k = g.first[i]; k < g.first[i + 1]; ++k) {
                    need |= was_changed[g.child[k]] != 0;
                    const int cand = tb::sweep_age(-old_v[g.child[k]]);
                    if (cand > best) best = cand;
                }
                new_v[i] = static_cast<int16_t>(best);
                is_changed[i] = new_v[i] != old_v[i];
                my_needed += need;
                my_changed += is_changed[i];
            }
            needed += my_needed;
            changed += my_changed;
        });
        if (csv)
            std::fprintf(csv, "%s,%d,%llu,%llu,%llu\n", name.c_str(), pass,
                         static_cast<unsigned long long>(live),
                         static_cast<unsigned long long>(needed.load()),
                         static_cast<unsigned long long>(changed.load()));
        total_needed += needed;
        total_changed += changed;
        again = changed != 0;
        old_v.swap(new_v);
        was_changed.swap(is_changed);
    }

    const double updates = static_cast<double>(live) * pass;
    std::printf("== %s ==\n", name.c_str());
    std::printf("  live positions         %llu   (%d passes)\n", static_cast<unsigned long long>(live), pass);
    std::printf("  updates done / needed  %.0f M / %.1f M   (%.1fx)\n", updates / 1e6,
                static_cast<double>(total_needed) / 1e6, updates / static_cast<double>(total_needed));
    std::printf("  unchanged per pass     %.1f%%   (average)\n",
                100.0 * (1.0 - static_cast<double>(total_changed) / updates));
    std::printf("  lookups leaving a GPU  %.1f%% on 2, %.1f%% on 4, %.1f%% on 8\n",
                lookups_leaving(g, n, 2), lookups_leaving(g, n, 4), lookups_leaving(g, n, 8));

    if (!check) return true;
    int solver_passes = 0;
    const bool same = tb::sweep_on_host(*setup, threads, &solver_passes) == old_v && solver_passes == pass;
    std::printf("  same table and passes as the solver: %s\n", same ? "yes" : "NO");
    return same;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<const char*> materials;
    std::FILE* csv = nullptr;
    bool check = false;
    for (int a = 1; a < argc; ++a) {
        if (!std::strcmp(argv[a], "--check")) {
            check = true;
        } else if (!std::strcmp(argv[a], "--csv") && a + 1 < argc) {
            csv = std::fopen(argv[++a], "wb");
            if (!csv) { std::perror(argv[a]); return 1; }
            std::fprintf(csv, "material,pass,live,needed,changed\n");
        } else {
            materials.push_back(argv[a]);
        }
    }
    if (materials.empty()) materials = {"KBNK", "KQKR", "KRKN"};

    slider::init();
    bool ok = true;
    for (const char* m : materials) ok &= run(m, csv, check);
    if (csv) std::fclose(csv);
    return ok ? 0 : 1;
}
