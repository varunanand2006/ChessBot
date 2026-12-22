#include "tb_pawn_sweep_setup.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <utility>

#include "slider.hpp"
#include "tb_disk.hpp"
#include "tb_material.hpp"
#include "tb_sweep_setup.hpp"

namespace tb {

namespace {

// Run fn(begin, end) over [0, n) on `threads` threads, in chunks.
template <class F>
void parallel_for(std::size_t n, int threads, F&& fn) {
    constexpr std::size_t kChunk = 1u << 15;
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (std::size_t b; (b = next.fetch_add(kChunk)) < n;) fn(b, std::min(b + kChunk, n));
        });
    for (std::thread& t : pool) t.join();
}

}  // namespace

TableLoader default_child_loader(MaterialTables& tables, std::string dir) {
    return [&tables, dir = std::move(dir)](const std::vector<Piece>& extras, std::vector<int16_t>& value) {
        const LoadResult r = dir.empty() ? LoadResult::NotFound : load_values(dir, extras, value);
        if (r != LoadResult::NotFound) return r == LoadResult::Loaded;

        const std::string name = material_name_canonical(extras);
        if (extras.size() > 2) {
            std::fprintf(stderr, "%s is needed but is not in the table directory\n", name.c_str());
            return false;
        }
        if (!dir.empty()) std::fprintf(stderr, "note: %s is not in %s, solving it on the CPU\n", name.c_str(), dir.c_str());
        value = has_pawns(extras) ? tables.pawn_table(extras).table.value : solve_sub_comb(extras);
        return true;
    };
}

std::unique_ptr<PawnSweepSetup> build_pawn_sweep(const std::vector<Piece>& extras,
                                                 const TableLoader& load) {
    std::unique_ptr<PawnSweepSetup> s(new PawnSweepSetup{PawnIndex(extras), {}, {}, {}, {}});
    std::fill_n(&s->child_id[0][0][0], sizeof(s->child_id), int8_t{-1});

    for (ChildMaterial& m : child_materials(extras)) {
        // Two moves can lead to the same material; share the table.
        const std::string name = material_name_canonical(m.extras);
        std::size_t id = 0;
        while (id < s->children.size() && material_name_canonical(s->children[id].extras) != name) ++id;
        if (id == s->children.size()) {
            PawnSweepSetup::Child c;
            if (!m.extras.empty()) {
                if (!load(m.extras, c.value)) return nullptr;
                std::size_t want;
                if (has_pawns(m.extras)) {
                    c.pawn.reset(new PawnIndex(m.extras));
                    want = c.pawn->size();
                } else {
                    c.comb.reset(new CombIndex(m.extras));
                    want = c.comb->size();
                }
                if (c.value.size() != want) {
                    std::fprintf(stderr, "%s: table has %zu entries, expected %zu\n", name.c_str(),
                                 c.value.size(), want);
                    return nullptr;
                }
            }
            c.extras = std::move(m.extras);
            s->children.push_back(std::move(c));
        }
        s->child_id[m.mover][m.captured][m.promo] = static_cast<int8_t>(id);
    }

    s->order = solving_order(s->index);
    return s;
}

DevicePawnSweep PawnSweepSetup::view(const int16_t* value, std::vector<DeviceChildTable>& views) const {
    views.assign(children.size(), DeviceChildTable{});
    for (std::size_t i = 0; i < children.size(); ++i) {
        const Child& c = children[i];
        views[i].value = c.value.data();
        if (c.comb) {
            DeviceKingTable unused;  // the king table is the same for every material
            views[i].kind = CHILD_COMB;
            c.comb->fill_device(unused, views[i].comb);
        } else if (c.pawn) {
            views[i].kind       = CHILD_PAWN;
            views[i].pawn       = c.pawn->material();
            views[i].pawn_table = c.pawn->table();
        }
    }
    DevicePawnSweep P{};
    P.mat   = index.material();
    P.table = index.table();
    P.kings = {kings.id_data(), kings.transform_data(), kings.canon_pair_data(), kings.count()};
    slider::init();
    slider::get_device_sliders(P.sliders);
    P.value      = value;
    P.children   = views.data();
    P.slice_size = index.slice_size();
    std::copy_n(&child_id[0][0][0], sizeof(child_id), &P.child_id[0][0][0]);
    return P;
}

std::vector<int16_t> pawn_sweep_host(const PawnSweepSetup& s, int threads, std::size_t max_slices) {
    const std::size_t    S = s.index.slice_size();
    std::vector<int16_t> value(s.index.size(), 0), a(S), b(S), outside(S);
    std::vector<DeviceChildTable> views;
    const DevicePawnSweep P = s.view(value.data(), views);

    for (std::size_t n = 0; n < s.order.size() && n < max_slices; ++n) {
        const std::size_t slice = s.order[n];
        parallel_for(S, threads, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t k = lo; k < hi; ++k) pawn_boundary(slice, k, P, &a[k], &outside[k]);
        });
        // Jacobi passes, the shape the GPU runs.
        for (bool changed = true; changed;) {
            std::atomic<bool> any{false};
            parallel_for(S, threads, [&](std::size_t lo, std::size_t hi) {
                bool mine = false;
                for (std::size_t k = lo; k < hi; ++k) {
                    b[k] = pawn_iterate(slice, k, P, a.data(), outside.data());
                    mine |= b[k] != a[k];
                }
                if (mine) any = true;
            });
            a.swap(b);
            changed = any;
        }
        std::copy(a.begin(), a.end(), value.begin() + static_cast<std::ptrdiff_t>(slice * S));
    }
    return value;
}

}  // namespace tb
