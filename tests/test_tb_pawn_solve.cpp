// KPK gate: the slice solver matches an independent solver on every position.
//
// The reference solver below shares only the (perft-verified) move generator. It
// has no symmetry, no compact index and no sub-tables: KPK and the four endgames
// a promotion leads to are solved together over raw squares, by labelling
// positions in order of distance to mate. So a bug in the pawn index, the slice
// order, the mirror or the promotion lookup cannot hide in both.
//
// It also checks KKP (Black's pawn) against KPK with colours swapped, which covers
// Black's promotions and pawn direction.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bitboard.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "slider.hpp"
#include "tb_pawn_solve.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* m) { std::printf("[FAIL] %s\n", m); ++g_failures; }

constexpr PieceType kKinds[5] = {PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
                                 PieceType::Rook, PieceType::Queen};
constexpr int kStates = 5 * 64 * 64 * 64 * 2;

int state_id(int kind, int wk, int bk, int x, int stm) {
    return (((kind * 64 + wk) * 64 + bk) * 64 + x) * 2 + stm;
}

// White king, black king, one white piece. False if the position is illegal.
bool make_state(int id, Position& pos) {
    const int stm = id & 1, x = (id >> 1) & 63, bk = (id >> 7) & 63, wk = (id >> 13) & 63;
    const PieceType kind = kKinds[id >> 19];
    if (wk == bk || wk == x || bk == x) return false;
    if (kind == PieceType::Pawn && (x < 8 || x >= 56)) return false;
    pos.clear();
    pos.by_type[type_index(PieceType::King)] = 1ull << wk | 1ull << bk;
    pos.by_type[type_index(kind)] |= 1ull << x;
    pos.by_color[0] = 1ull << wk | 1ull << x;
    pos.by_color[1] = 1ull << bk;
    pos.side_to_move = stm ? Color::Black : Color::White;
    return !movegen::is_attacked(pos, movegen::king_square(pos, ~pos.side_to_move), pos.side_to_move);
}

// Plies to mate per state: win/loss for the side to move, 0 = draw or illegal.
std::vector<int16_t> reference_solve() {
    constexpr int kDraw = -1;  // child is bare kings
    std::vector<int>     first(kStates + 1, 0), child;
    std::vector<int16_t> v(kStates, 0);
    std::vector<int>     open;
    for (int s = 0; s < kStates; ++s) {
        first[s] = static_cast<int>(child.size());
        Position pos;
        if (!make_state(s, pos)) continue;
        MoveList ml;
        movegen::generate_legal(pos, ml);
        if (ml.size() == 0) {
            if (movegen::in_check(pos)) v[s] = -tb::MATE;
            continue;
        }
        open.push_back(s);
        for (const Move m : ml) {
            StateInfo st;
            make_move(pos, m, st);
            int c = kDraw;
            for (int k = 0; k < 5; ++k)
                if (const Bitboard b = pos.by_type[type_index(kKinds[k])])
                    c = state_id(k, sq_index(movegen::king_square(pos, Color::White)),
                                 sq_index(movegen::king_square(pos, Color::Black)), sq_index(lsb(b)),
                                 color_index(pos.side_to_move));
            child.push_back(c);
            unmake_move(pos, m, st);
        }
    }
    first[kStates] = static_cast<int>(child.size());

    // Layer n: a win if some child is lost in n-1; lost if every child is a win
    // for the opponent (all were labelled in earlier layers). Labels are applied
    // after the scan so a layer never sees itself.
    for (int n = 1;; ++n) {
        std::vector<std::pair<int, int16_t>> found;
        std::vector<int> still;
        for (const int s : open) {
            bool win = false, lost = true;
            for (int e = first[s]; e < first[s + 1]; ++e) {
                const int c = child[static_cast<std::size_t>(e)] == kDraw ? 0 : v[child[static_cast<std::size_t>(e)]];
                win  = win || c < 0;
                lost = lost && c > 0;
            }
            if (win)       found.push_back({s, static_cast<int16_t>(tb::MATE - n)});
            else if (lost) found.push_back({s, static_cast<int16_t>(n - tb::MATE)});
            else           still.push_back(s);
        }
        if (found.empty()) return v;
        for (const auto& [s, x] : found) v[s] = x;
        open.swap(still);
    }
}

// Same position with colours swapped and the board turned upside down.
Position swap_colours(const Position& p) {
    Position q;
    q.clear();
    for (int t = 0; t < NUM_PIECE_TYPES; ++t) q.by_type[t] = __builtin_bswap64(p.by_type[t]);
    q.by_color[0] = __builtin_bswap64(p.by_color[1]);
    q.by_color[1] = __builtin_bswap64(p.by_color[0]);
    q.side_to_move = ~p.side_to_move;
    return q;
}

}  // namespace

int main() {
    slider::init();
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    tb::MaterialTables tables;
    const auto t0 = now();
    const auto& kpk = tables.pawn_table({{Color::White, PieceType::Pawn}});
    const auto t1 = now();
    const std::vector<int16_t> ref = reference_solve();
    const auto t2 = now();
    std::printf("slice solver %.2fs (incl. the 4 promotion tables), reference %.2fs\n", secs(t0, t1), secs(t1, t2));

    static const char* names[5] = {"KPK", "KNK", "KBK", "KRK", "KQK"};
    for (int kind = 0; kind < 5; ++kind) {
        std::size_t live = 0, wins = 0, bad = 0, bad_swap = 0;
        int deepest = 0;
        for (int s = state_id(kind, 0, 0, 0, 0); s < state_id(kind + 1, 0, 0, 0, 0); ++s) {
            Position pos;
            if (!make_state(s, pos)) continue;
            ++live;
            bad += tables.value(pos) != ref[s];
            if (kind == 0) bad_swap += tables.value(swap_colours(pos)) != ref[s];
            if (ref[s] > 0) { ++wins; deepest = std::max(deepest, tb::win_dtm(ref[s])); }
        }
        std::printf("%s  legal=%zu  wins=%zu  deepest mate %d plies  mismatches=%zu\n", names[kind], live,
                    wins, deepest, bad);
        if (bad) fail("slice solver and reference disagree");
        if (bad_swap) fail("KKP is not KPK with colours swapped");
        if (kind == 0) {
            // The table folds left-right, so it holds half the raw positions.
            const tb::Table& t = kpk.table;
            if ((t.wins + t.losses + t.draws) * 2 != live) fail("KPK legal count is not half the raw count");
            if (t.max_win_dtm != deepest) fail("KPK deepest mate differs");
            std::printf("     table: W=%zu L=%zu D=%zu  slices=%zu  most passes in a slice=%d\n", t.wins,
                        t.losses, t.draws, kpk.index.num_slices(), t.passes);
        }
    }

    if (g_failures == 0) { std::printf("\nAll pawn solver tests passed.\n"); return 0; }
    std::printf("\n%d pawn solver check(s) failed.\n", g_failures);
    return 1;
}
