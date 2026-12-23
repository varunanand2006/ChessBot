// Tablebase-probing gates.
//   A. probe() returns the right WDL for known materials (both sides to move),
//      and declines when it has no table or castling is possible.
//   B. With probing on, the search returns an exact result and PRUNES: an
//      endgame search visits far fewer nodes than the heuristic-only search,
//      while still choosing a winning move.
//   C. The engine wins a pawn ending in exactly the promised number of moves.
//   D. From files: opposite colours and en passant.
// Mostly 3-man tables, which build near-instantly, plus one 4-man (KRRK).
//
// Manual: `test_tb_probe <dir> [N] [ep.csv]` checks N random positions of every
// table in <dir>: each must be worth the best of its moves, probed one by one. With
// a third argument it saves the en-passant positions for verify_tablebase.py --csv.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "movegen.hpp"
#include "position.hpp"
#include "search.hpp"
#include "slider.hpp"
#include "tb_disk.hpp"
#include "tb_material.hpp"
#include "tb_pawn_solve.hpp"
#include "tb_probe.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* m) { std::printf("[FAIL] %s\n", m); ++g_failures; }

void expect_wdl(const char* fen, int wdl, const char* label) {
    Position pos;
    set_fen(pos, fen);
    const tb::ProbeResult r = tb::probe(pos);
    if (!r.found || r.wdl != wdl) {
        std::printf("[FAIL] %s: found=%d wdl=%d (want %d)\n", label, r.found, r.wdl, wdl);
        ++g_failures;
    } else {
        std::printf("[ OK ] %-28s wdl %+d  dtm %d\n", label, r.wdl, r.dtm);
    }
}

void expect_declined(const char* fen, const char* label) {
    Position pos;
    set_fen(pos, fen);
    if (tb::probe(pos).found) fail(label);
    else std::printf("[ OK ] %-28s declined\n", label);
}

// The probe result as one number: higher is better for the side to move.
int score(const tb::ProbeResult& r) { return r.wdl * (100000 - r.dtm); }

struct Counts { long checked = 0, no_table = 0, ep = 0, ep_matters = 0, wrong = 0; };

// probe(pos) must equal the best of its moves, each probed on its own.
void check_one_ply(Position& pos, Counts& n, FILE* ep_csv) {
    const tb::ProbeResult r = tb::probe(pos);
    if (!r.found) { ++n.no_table; return; }
    MoveList ml;
    movegen::generate_legal(pos, ml);
    int best = -1000000, best_quiet = -1000000;
    bool ep = false;
    for (const Move m : ml) {
        StateInfo st;
        make_move(pos, m, st);
        const tb::ProbeResult c = tb::probe(pos);
        unmake_move(pos, m, st);
        if (!c.found) { ++n.no_table; return; }
        const int s = -c.wdl * (100000 - c.dtm - 1);
        best = std::max(best, s);
        if (move_flag(m) == MoveFlag::EnPassant) ep = true;
        else best_quiet = std::max(best_quiet, s);
    }
    if (ml.size() == 0) best = movegen::in_check(pos) ? -100000 : 0;
    ++n.checked;
    if (ep) {
        ++n.ep;
        n.ep_matters += best != best_quiet;
        if (ep_csv && best != best_quiet)
            std::fprintf(ep_csv, "%s,%s,%d\n", to_fen(pos).c_str(),
                         r.wdl > 0 ? "win" : r.wdl < 0 ? "loss" : "draw", r.wdl * r.dtm);
    }
    if (score(r) != best) {
        if (++n.wrong <= 5)
            std::printf("[FAIL] %s: probe %d, moves say %d\n", to_fen(pos).c_str(), score(r), best);
        ++g_failures;
    }
}

int check_dir(const std::string& dir, long samples, const char* ep_path) {
    std::vector<std::string> names;
    for (const auto& f : std::filesystem::directory_iterator(dir))
        if (f.path().extension() == ".tb") names.push_back(f.path().stem().string());
    std::sort(names.begin(), names.end());
    if (names.empty()) { std::printf("no tables in %s\n", dir.c_str()); return 1; }

    FILE* ep_csv = ep_path ? std::fopen(ep_path, "w") : nullptr;
    tb::set_table_dir(dir);
    std::mt19937_64 rng(1);
    Counts all;
    for (const std::string& name : names) {
        const auto t = tb::DiskTable::map(dir + "/" + name + ".tb");
        if (!t) { fail(name.c_str()); continue; }
        Counts n;
        for (long done = 0; done < samples;) {
            Position pos;
            if (!t->decode_pos(rng() % t->size(), pos)) continue;
            if (rng() & 1) pos = tb::swap_colors(pos);
            pos.zobrist = compute_zobrist(pos);
            if (movegen::is_attacked(pos, movegen::king_square(pos, ~pos.side_to_move), pos.side_to_move)) continue;
            ++done;
            check_one_ply(pos, n, ep_csv);
            // Positions just after a double push, where en passant may be possible.
            MoveList ml;
            movegen::generate_legal(pos, ml);
            for (const Move m : ml) {
                StateInfo st;
                make_move(pos, m, st);
                if (pos.ep_square != Square::None) check_one_ply(pos, n, ep_csv);
                unmake_move(pos, m, st);
            }
        }
        std::printf("[%s] %-6s %7ld checked, %5ld with en passant (%ld decided by it), %ld skipped: a table is missing\n",
                    n.wrong ? "FAIL" : " OK ", name.c_str(), n.checked, n.ep, n.ep_matters, n.no_table);
        all.checked += n.checked;
        all.ep += n.ep;
        all.ep_matters += n.ep_matters;
        all.wrong += n.wrong;
    }
    if (ep_csv) std::fclose(ep_csv);
    std::printf("\n%zu tables, %ld positions checked, %ld with en passant (%ld decided by it), %ld wrong\n",
                names.size(), all.checked, all.ep, all.ep_matters, all.wrong);
    return g_failures ? 1 : 0;
}

// KPK.tb is real. KPKP takes minutes to solve, so its file is a stand-in: a
// table saying "draw" everywhere, so any other answer must come from adding
// the en-passant capture, which leads to KPK in either colour.
void check_files() {
    using PT = PieceType;
    const std::vector<tb::Piece> kpk  = {{Color::White, PT::Pawn}};
    const std::vector<tb::Piece> kpkp = {{Color::White, PT::Pawn}, {Color::Black, PT::Pawn}};
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "chess_test_tb_probe";
    std::filesystem::create_directories(dir);
    tb::MaterialTables cpu;
    const tb::PawnIndex pair(kpkp);
    if (!tb::write_table((dir / "KPK.tb").string(), tb::PawnIndex(kpk), cpu.pawn_table(kpk).table.value) ||
        !tb::write_table((dir / "KPKP.tb").string(), pair, std::vector<int16_t>(pair.size(), 0)))
        fail("cannot write test tables");
    tb::set_table_dir(dir.string());

    // Every KPK position from the file, in both colours, against the solver.
    const tb::PawnIndex idx(kpk);
    long same = 0, bad = 0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
        Position pos;
        if (!tb::live_position(idx, i, pos)) continue;
        const int16_t v = cpu.value(pos);
        const int want = v > 0 ? 100000 - tb::win_dtm(v) : v < 0 ? -(100000 - tb::loss_dtm(v)) : 0;
        for (const Position& p : {pos, tb::swap_colors(pos)}) {
            const tb::ProbeResult r = tb::probe(p);
            (r.found && score(r) == want ? same : bad)++;
        }
    }
    if (bad) fail("KPK from a file");
    else std::printf("[ OK ] KPK.tb: %ld positions in both colours match the solver\n", same);

    expect_wdl("8/8/8/8/3pP3/8/8/K6k w - - 0 1",   0,  "no en passant: stored draw");
    expect_wdl("8/8/8/3pP3/8/1K6/8/7k w - d6 0 1", +1, "en passant wins for White");
    expect_wdl("7K/8/1k6/8/3Pp3/8/8/8 b - d3 0 1", +1, "en passant wins for Black");
    expect_wdl("8/8/8/3p4/4P3/1K6/8/7k w - d6 0 1", 0, "en passant square, no capture");

    tb::set_table_dir("");  // closes the files so that they can be deleted
    std::filesystem::remove(dir / "KPK.tb");
    std::filesystem::remove(dir / "KPKP.tb");
    std::filesystem::remove(dir);
}

constexpr int kSearchMate = 99'999;  // MATE in search.cpp

// Mates the search finds without tables must have the distance the table gives.
void check_mate_distance(const std::vector<tb::Piece>& extras, const char* label) {
    const tb::Index idx(extras);
    std::mt19937_64 rng(1);
    int checked = 0, wrong = 0;
    while (checked < 100) {
        Position pos = idx.decode(rng() % idx.size());
        if (rng() & 1) pos = tb::swap_colors(pos);
        pos.zobrist = compute_zobrist(pos);
        const tb::ProbeResult r = tb::probe(pos);
        if (r.wdl == 0 || r.dtm < 1 || r.dtm > 7) continue;
        search::new_game();
        search::history_add(pos.zobrist);
        const int score = search::find_best_move(pos, r.dtm + 1).score;
        const bool white_wins = (r.wdl > 0) == (pos.side_to_move == Color::White);
        wrong += score != (white_wins ? 1 : -1) * (kSearchMate - r.dtm);
        ++checked;
    }
    if (wrong) { std::printf("%d of %d wrong: ", wrong, checked); fail(label); }
    else std::printf("[ OK ] %-28s %d mates found by search, same distance as the table\n", label, checked);
}

// The engine plays both sides. With exact results for every move, the game must end
// in mate after exactly as many plies as the table says at the start.
void play_out(const char* fen, const char* label) {
    Position pos;
    set_fen(pos, fen);
    const tb::ProbeResult start = tb::probe(pos);
    search::set_use_tablebase(true);
    search::new_game();
    search::history_add(pos.zobrist);
    int plies = 0;
    for (; plies <= start.dtm; ++plies) {
        const search::SearchResult r = search::find_best_move(pos, 2);
        if (r.best_move == MOVE_NONE) break;
        if (std::abs(r.score) != kSearchMate - (start.dtm - plies)) fail("score is not the distance to mate");
        StateInfo st;
        make_move(pos, r.best_move, st);
        search::history_add(pos.zobrist);
    }
    search::set_use_tablebase(false);
    if (start.wdl == 0 || plies != start.dtm || !movegen::in_check(pos)) fail(label);
    else std::printf("[ OK ] %-28s mate after %d plies, as the table says\n", label, plies);
}

}  // namespace

int main(int argc, char** argv) {
    slider::init();
    if (argc > 1) return check_dir(argv[1], argc > 2 ? std::atol(argv[2]) : 2000, argc > 3 ? argv[3] : nullptr);

    // A. WDL for known materials.
    expect_wdl("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", +1, "KQK, strong side to move");
    expect_wdl("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", -1, "KQK, lone king to move");
    expect_wdl("4k3/8/8/8/8/8/8/3RK3 w - - 0 1", +1, "KRK, strong side to move");
    expect_wdl("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1", 0, "KBK, draw (insufficient)");
    expect_wdl("4k3/8/8/8/8/8/8/4K3 w - - 0 1",   0, "KK, draw");

    // Identical pieces (builds the 4-man table, ~seconds).
    expect_wdl("4k3/8/8/8/8/8/8/R3K2R w - - 0 1", +1, "KRRK, strong side to move");
    expect_wdl("8/8/8/8/8/2k5/1R6/K6R b - - 0 1", -1, "KRRK, lone king to move");

    // Pawns: the defender draws with the king in front of the pawn, if to move here.
    expect_wdl("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", +1, "KPK, king on the 6th wins");
    expect_wdl("4k3/8/8/8/8/4p3/8/4K3 w - - 0 1",  0, "KKP, black pawn, draw");

    // No table: the search has to use its evaluation.
    expect_declined("4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1",  "KPKP without a file");
    expect_declined("4k3/8/8/8/8/8/8/RQ2K2R w - - 0 1",   "5 pieces without a file");
    expect_declined("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1",     "castling possible");

    // B. Probing prunes the search and still wins. KRK, White to move, winning.
    {
        const char* fen = "8/8/8/4k3/8/8/8/R3K3 w - - 0 1";
        Position pos;

        set_fen(pos, fen);
        search::set_use_tablebase(false);
        search::new_game(); search::history_add(pos.zobrist);
        const search::SearchResult heur = search::find_best_move(pos, 8);

        set_fen(pos, fen);
        search::set_use_tablebase(true);
        search::new_game(); search::history_add(pos.zobrist);
        const search::SearchResult tbon = search::find_best_move(pos, 8);
        search::set_use_tablebase(false);  // leave global state clean

        std::printf("[info] KRK depth 8: heuristic %llu nodes, tablebase %llu nodes\n",
                    static_cast<unsigned long long>(heur.nodes),
                    static_cast<unsigned long long>(tbon.nodes));
        if (tbon.nodes >= heur.nodes) fail("tablebase probing did not reduce nodes");
        if (heur.score <= 0)          fail("heuristic search: KRK should be winning for White");
        if (tbon.score <= 0)          fail("tablebase search: KRK should be winning for White");
    }

    check_mate_distance({{Color::White, PieceType::Rook}},  "KRK, distance to mate");
    check_mate_distance({{Color::White, PieceType::Queen}}, "KQK, distance to mate");

    // C. The engine plays a pawn ending perfectly, promotion included.
    play_out("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", "KPK, White wins");
    play_out("8/8/8/8/4p3/4k3/8/4K3 w - - 0 1", "KKP, White is mated");

    // D. From files.
    check_files();

    if (g_failures == 0) { std::printf("\nAll tablebase-probe tests passed.\n"); return 0; }
    std::printf("\n%d tablebase-probe test(s) failed.\n", g_failures);
    return 1;
}
