#include "tb_pawn_solve.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <thread>
#include <utility>

#include "bitboard.hpp"
#include "movegen.hpp"

namespace tb {

namespace {

// Piece counts packed 4 bits per (color, type). Independent of piece order, so
// every route into a material finds the same table.
uint64_t material_key(const Position& pos) {
    uint64_t key = 0;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < type_index(PieceType::King); ++t)
            key = key << 4 | static_cast<uint64_t>(popcount(pos.by_type[t] & pos.by_color[c]));
    return key;
}

uint64_t material_key(const std::vector<Piece>& extras) {
    uint64_t key = 0;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < type_index(PieceType::King); ++t) {
            uint64_t n = 0;
            for (const Piece& p : extras) n += color_index(p.color) == c && type_index(p.type) == t;
            key = key << 4 | n;
        }
    return key;
}

std::vector<Piece> extras_of(const Position& pos) {
    std::vector<Piece> extras;
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < type_index(PieceType::King); ++t)
            for (int n = popcount(pos.by_type[t] & pos.by_color[c]); n > 0; --n)
                extras.push_back({static_cast<Color>(c), static_cast<PieceType>(t)});
    return extras;
}

// Total ranks the pawns have advanced. Every pawn move raises it, so solving
// slices in descending order means each pawn move lands in a finished slice.
int advancement(const PawnIndex& idx, std::size_t slice) {
    int sq[kDevMaxMen];
    Color stm;
    idx.decode(slice * idx.slice_size(), sq, &stm);
    int total = 0;
    for (std::size_t e = 0; e < idx.extras().size(); ++e) {
        if (idx.extras()[e].type != PieceType::Pawn) continue;
        const int rank = sq[2 + e] / 8;
        total += idx.extras()[e].color == Color::White ? rank : 7 - rank;
    }
    return total;
}

}  // namespace

std::vector<ChildMaterial> child_materials(const std::vector<Piece>& extras) {
    int count[2][5] = {};
    for (const Piece& p : extras) ++count[color_index(p.color)][type_index(p.type)];

    std::vector<ChildMaterial> out;
    for (int us = 0; us < 2; ++us)
        for (int cap = 0; cap <= kNoCapture; ++cap)
            for (int promo = 0; promo < 5; ++promo) {
                const int them = 1 - us;
                if (cap == kNoCapture && promo == 0) continue;        // same material
                if (cap != kNoCapture && count[them][cap] == 0) continue;
                if (promo != 0 && count[us][0] == 0) continue;        // no pawn to promote
                if (promo != 0 && cap == 0) continue;                 // no pawns on the last rank
                ChildMaterial m{us, cap, promo, {}};
                for (int c = 0; c < 2; ++c)
                    for (int t = 0; t < 5; ++t) {
                        const int n = count[c][t] - (c == them && t == cap) +
                                      (promo != 0 && c == us) * ((t == promo) - (t == 0));
                        for (int k = 0; k < n; ++k)
                            m.extras.push_back({static_cast<Color>(c), static_cast<PieceType>(t)});
                    }
                out.push_back(std::move(m));
            }
    return out;
}

std::vector<std::size_t> solving_order(const PawnIndex& idx) {
    std::vector<std::size_t> order(idx.num_slices());
    for (std::size_t s = 0; s < order.size(); ++s) order[s] = s;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return advancement(idx, a) > advancement(idx, b);
    });
    return order;
}

bool live_position(const PawnIndex& idx, std::size_t i, Position& pos) {
    return idx.decode_pos(i, pos) &&
           !movegen::is_attacked(pos, movegen::king_square(pos, ~pos.side_to_move), pos.side_to_move);
}

const MaterialTables::Entry& MaterialTables::entry(const std::vector<Piece>& extras) {
    const uint64_t key = material_key(extras);
    if (const auto it = tables_.find(key); it != tables_.end()) return it->second;

    if (extras.size() > 2) {
        std::fprintf(stderr, "MaterialTables: at most 4 men\n");
        std::abort();
    }
    Entry e;
    if (has_pawns(extras)) {
        e.pawn.reset(new PawnTable{PawnIndex(extras), {}});
        solve(*e.pawn);  // recurses into the tables this one leads to
    } else if (!extras.empty()) {
        Index idx(extras);
        Table t = solve_sweep(idx);
        e.dense.reset(new DenseTable{std::move(idx), std::move(t)});
    }
    return tables_.emplace(key, std::move(e)).first->second;
}

const MaterialTables::PawnTable& MaterialTables::pawn_table(const std::vector<Piece>& extras) {
    if (!has_pawns(extras)) {
        std::fprintf(stderr, "MaterialTables::pawn_table: material has no pawn\n");
        std::abort();
    }
    return *entry(extras).pawn;
}

int16_t MaterialTables::stored_value(const Position& pos) {
    const auto   it = tables_.find(material_key(pos));
    const Entry& e  = it != tables_.end() ? it->second : entry(extras_of(pos));
    if (e.dense) return e.dense->table.value[e.dense->index.encode(pos)];
    if (e.pawn)  return e.pawn->table.value[e.pawn->index.encode(pos)];
    return 0;  // bare kings
}

int16_t MaterialTables::value(const Position& pos) {
    Position p = pos;
    return with_en_passant(p, stored_value(p));
}

// `stored` is the value of `pos` if en passant did not exist.
int16_t MaterialTables::with_en_passant(Position& pos, int16_t stored) {
    if (pos.ep_square == Square::None) return stored;
    MoveList ml;
    movegen::generate_legal(pos, ml);
    int best = -(MATE + 1), ep_moves = 0;
    for (const Move m : ml) {
        if (move_flag(m) != MoveFlag::EnPassant) continue;
        ++ep_moves;
        StateInfo st;
        make_move(pos, m, st);
        best = std::max(best, age(-stored_value(pos)));
        unmake_move(pos, m, st);
    }
    if (ep_moves == 0) return stored;
    // Only move available: a stored stalemate (0) or mate no longer applies.
    if (ep_moves == ml.size()) return static_cast<int16_t>(best);
    return static_cast<int16_t>(std::max<int>(best, stored));
}

void MaterialTables::solve(PawnTable& out) {
    const PawnIndex& idx = out.index;
    out.table.value.assign(idx.size(), 0);
    // Solve everything a move can lead to first. After this the workers below
    // only read tables_, so they need no locking.
    for (const ChildMaterial& m : child_materials(idx.extras())) entry(m.extras);

    std::map<int, std::vector<std::size_t>, std::greater<int>> levels;
    for (std::size_t s = 0; s < idx.num_slices(); ++s) levels[advancement(idx, s)].push_back(s);

    // Capped at 8: each worker holds one slice's move graph (up to ~50 MB).
    const std::size_t max_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
    for (const auto& [adv, slices] : levels) {
        const std::size_t        n = std::min(max_threads, slices.size());
        std::vector<Table>       stats(n);
        std::vector<std::thread> workers;
        std::atomic<std::size_t> next{0};
        for (std::size_t w = 0; w < n; ++w)
            workers.emplace_back([&, w] {
                for (std::size_t i; (i = next.fetch_add(1)) < slices.size();)
                    solve_slice(out, slices[i], stats[w]);
            });
        for (std::thread& w : workers) w.join();
        Table& t = out.table;
        for (const Table& x : stats) {
            t.wins   += x.wins;
            t.losses += x.losses;
            t.draws  += x.draws;
            t.passes       = std::max(t.passes, x.passes);
            t.max_win_dtm  = std::max(t.max_win_dtm, x.max_win_dtm);
            t.max_loss_dtm = std::max(t.max_loss_dtm, x.max_loss_dtm);
        }
    }
}

void MaterialTables::solve_slice(PawnTable& out, std::size_t slice, Table& stats) {
    const PawnIndex&  idx  = out.index;
    const std::size_t S    = idx.slice_size();
    const std::size_t base = slice * S;
    const uint64_t    self = material_key(idx.extras());
    std::vector<int16_t>& value = out.table.value;

    // One node per live, non-terminal position of the slice. Moves leaving the
    // slice have final values, so they collapse into one number (`outside`).
    struct Node {
        uint32_t offset;   // position within the slice
        uint32_t first;    // first edge; the next node's `first` ends the list
        int      outside;  // best aged value over moves that leave the slice
    };
    std::vector<Node>     nodes;
    std::vector<uint32_t> edges;  // child offsets within the slice

    constexpr int kNone = -(MATE + 1);  // below every real value
    for (std::size_t k = 0; k < S; ++k) {
        Position pos;
        if (!live_position(idx, base + k, pos)) continue;
        MoveList ml;
        movegen::generate_legal(pos, ml);
        if (ml.size() == 0) {
            if (movegen::in_check(pos)) { value[base + k] = static_cast<int16_t>(-MATE); ++stats.losses; }
            else                        { ++stats.draws; }  // stalemate
            continue;
        }
        Node n{static_cast<uint32_t>(k), static_cast<uint32_t>(edges.size()), kNone};
        for (const Move m : ml) {
            StateInfo st;
            make_move(pos, m, st);
            int16_t child = 0;
            bool    final_value = true;
            if (material_key(pos) != self) {
                child = stored_value(pos);  // capture and/or promotion
            } else {
                const std::size_t c = idx.encode(pos);
                if (c / S == slice) { edges.push_back(static_cast<uint32_t>(c - base)); final_value = false; }
                else                { child = with_en_passant(pos, value[c]); }  // pawn push: finished slice
            }
            if (final_value) n.outside = std::max(n.outside, age(-child));
            unmake_move(pos, m, st);
        }
        nodes.push_back(n);
    }
    const std::size_t live = nodes.size();
    nodes.push_back({0, static_cast<uint32_t>(edges.size()), kNone});  // end marker

    // Same negamax fixpoint as solve_sweep, limited to this slice.
    int16_t* v = value.data() + base;
    int  passes  = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (std::size_t i = 0; i < live; ++i) {
            int best = nodes[i].outside;
            for (uint32_t e = nodes[i].first; e < nodes[i + 1].first; ++e)
                best = std::max(best, age(-v[edges[e]]));
            if (static_cast<int16_t>(best) != v[nodes[i].offset]) {
                v[nodes[i].offset] = static_cast<int16_t>(best);
                changed = true;
            }
        }
        if (++passes > MATE) {
            std::fprintf(stderr, "MaterialTables: slice did not converge\n");
            std::abort();
        }
    }
    stats.passes = std::max(stats.passes, passes);

    for (std::size_t i = 0; i < live; ++i) {
        const int16_t x = v[nodes[i].offset];
        if (x > 0)      { ++stats.wins;   stats.max_win_dtm  = std::max(stats.max_win_dtm, win_dtm(x)); }
        else if (x < 0) { ++stats.losses; stats.max_loss_dtm = std::max(stats.max_loss_dtm, loss_dtm(x)); }
        else            { ++stats.draws; }
    }
}

}  // namespace tb
