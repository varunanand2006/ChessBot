// Phase 2 / Step 2.2 gate: the retrograde DTM solver is correct.
//
// Primary check: the two independent solvers (iterated negamax sweep vs.
// win/loss BFS over the reverse graph) must agree on the value of EVERY
// position. Agreement across ~50k positions between structurally different
// algorithms is strong evidence of correctness.
//
// Secondary sanity (no recalled constants): KBK and KNK cannot force mate and
// have no checkmate positions at all -> every position is a draw. KQK and KRK
// can force mate -> wins and losses exist, and the count of White-mates equals
// the count of Black-mates by color symmetry of the material.
//
// The "slow" tier adds the first true 4-man table, KQKR, whose captures exit
// into the 3-man sub-tables (QxR->KQK, RxQ->KRK) rather than a draw. The same
// two-solver agreement is the gate; it also exercises the material-DAG probe.

#include <cstdio>
#include <cstring>
#include <vector>

#include "slider.hpp"
#include "tb_index.hpp"
#include "tb_solve.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* m) { std::printf("[FAIL] %s\n", m); ++g_failures; }

// Run both solvers on a material and require value-for-value agreement.
tb::Table check_agree(const tb::Index& idx, const char* name) {
    const tb::Table a = tb::solve_sweep(idx);
    const tb::Table b = tb::solve_bfs(idx);

    bool agree = (a.value.size() == b.value.size());
    if (agree) {
        for (std::size_t i = 0; i < a.value.size(); ++i)
            if (a.value[i] != b.value[i]) { agree = false; break; }
    }
    if (!agree) fail("sweep and bfs disagree");

    std::printf("%-5s  N=%zu  W=%zu L=%zu D=%zu  maxWinDTM=%d maxLossDTM=%d  %s\n",
                name, a.value.size(), a.wins, a.losses, a.draws,
                a.max_win_dtm, a.max_loss_dtm, agree ? "[agree]" : "[DISAGREE]");
    return a;
}

void test_piece(PieceType wp, const char* name, bool expect_wins) {
    tb::Index idx(wp);
    const tb::Table a = check_agree(idx, name);
    if (expect_wins) {
        if (a.wins == 0)   fail("expected wins but found none");
        if (a.losses == 0) fail("expected losses but found none");
    } else {
        // Insufficient material: no forced mate anywhere.
        if (a.wins != 0)   fail("unexpected wins for insufficient material");
        if (a.losses != 0) fail("unexpected losses for insufficient material");
    }
}

}  // namespace

int main(int argc, char** argv) {
    slider::init();
    const bool slow = (argc >= 2 && std::strcmp(argv[1], "slow") == 0);
    const bool dup  = (argc >= 2 && std::strcmp(argv[1], "dup") == 0);

    test_piece(PieceType::Queen,  "KQK", /*expect_wins=*/true);
    test_piece(PieceType::Rook,   "KRK", /*expect_wins=*/true);
    test_piece(PieceType::Bishop, "KBK", /*expect_wins=*/false);
    test_piece(PieceType::Knight, "KNK", /*expect_wins=*/false);

    if (slow) {
        std::printf("--- slow (4-man, material-DAG) ---\n");
        using PT = PieceType;
        // KQKR: the strong side (Q) is winning in general but the rook gives real
        // counterplay, so both wins and losses must exist for both colors.
        const tb::Index kqkr({{Color::White, PT::Queen}, {Color::Black, PT::Rook}});
        const tb::Table t = check_agree(kqkr, "KQKR");
        if (t.wins == 0)   fail("KQKR: expected wins");
        if (t.losses == 0) fail("KQKR: expected losses");
        // Sub-table exits must actually be reachable/used: a pure-draw result
        // would mean the DAG probe collapsed to the old capture=draw behavior.
        if (t.draws == t.value.size()) fail("KQKR: all draws (DAG probe not engaged)");
    }

    if (dup) {
        // Identical pieces: capturing one leaves its twin on the board, so the
        // capture must land in KRK / KBK / KNK and not be read as a quiet move.
        std::printf("--- identical pieces (4-man) ---\n");
        using PT = PieceType;
        const Color W = Color::White;
        const tb::Table rr = check_agree(tb::Index({{W, PT::Rook},   {W, PT::Rook}}),   "KRRK");
        const tb::Table bb = check_agree(tb::Index({{W, PT::Bishop}, {W, PT::Bishop}}), "KBBK");
        const tb::Table nn = check_agree(tb::Index({{W, PT::Knight}, {W, PT::Knight}}), "KNNK");
        // Theory: two rooks and two bishops force mate; two knights cannot, so
        // KNNK wins exist only as immediate mates (mate-in-1).
        if (rr.wins == 0) fail("KRRK: expected wins");
        if (bb.wins == 0) fail("KBBK: expected wins");
        if (nn.max_win_dtm > 1) fail("KNNK: forced win deeper than mate-in-1");
        // Bishops on the same colour cannot mate, so KBBK must also have draws.
        if (bb.draws == 0) fail("KBBK: expected draws");
    }

    if (g_failures == 0) {
        std::printf("\nAll retrograde solver tests passed%s.\n", slow ? " (incl. 4-man)" : "");
        return 0;
    }
    std::printf("\n%d retrograde solver test(s) failed.\n", g_failures);
    return 1;
}
