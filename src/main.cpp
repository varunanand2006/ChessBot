// Chess engine driver.
//
// One program with a subcommand for each job: perft and divide (move generation
// checks), search and play, the tablebase tools (tb, tbdump, tbsave, tbload), and
// api, which the web UI talks to. Run it without arguments for the list;
// docs/COMMANDS.md has examples.
// A FEN may be given as the remaining args (unquoted, space-separated); if
// omitted, the standard start position is used.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "bitboard.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "perft.hpp"
#include "position.hpp"
#include "search.hpp"
#include "slider.hpp"
#include "tb_comb_index.hpp"
#include "tb_disk.hpp"
#include "tb_index.hpp"
#include "tb_material.hpp"
#include "tb_pawn_index.hpp"
#include "tb_pawn_solve.hpp"
#include "tb_pawn_sweep_setup.hpp"
#include "tb_probe.hpp"
#include "tb_solve.hpp"
#include "tb_sweep_setup.hpp"
#include "types.hpp"

namespace {

constexpr const char* START_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Join argv[first..argc) into a single space-separated FEN string.
std::string join_fen(int argc, char** argv, int first) {
    if (first >= argc) return START_FEN;
    std::string fen = argv[first];
    for (int i = first + 1; i < argc; ++i) {
        fen += ' ';
        fen += argv[i];
    }
    return fen;
}

int run_perft(int argc, char** argv, bool divide) {
    const int depth = std::atoi(argv[2]);
    const std::string fen = join_fen(argc, argv, 3);

    Position pos;
    if (!set_fen(pos, fen)) {
        std::fprintf(stderr, "invalid FEN: %s\n", fen.c_str());
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t nodes = divide ? perft::divide(pos, depth) : perft::perft(pos, depth);
    const auto t1 = std::chrono::steady_clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    if (!divide) std::printf("perft(%d) = %llu\n", depth, static_cast<unsigned long long>(nodes));
    const double nps = secs > 0 ? static_cast<double>(nodes) / secs : 0.0;
    std::printf("time %.3fs   %.2f Mnps\n", secs, nps / 1e6);
    return 0;
}

// Material-name parsing (letter_to_type / type_letter / parse_material) lives in
// tb_material.hpp so the CUDA solve/dump harness shares one parser. The dense
// tb::Index tools below cap at 4 men (max_extras = 2); the comb harness passes a
// larger cap for 5-man.

// A solved <=4-man table with or without pawns, behind one interface.
struct SolvedTable {
    tb::Table table;
    std::function<bool(std::size_t, Position&)> decode;  // false: not a legal position
};

// Parse argv[2] and solve it. Prints the reason and returns false if it can't.
bool solve_named(int argc, char** argv, std::string& name, SolvedTable& out) {
    std::vector<tb::Piece> extras;
    if (argc < 3 || !tb::parse_material(argv[2], extras, name, /*max_extras=*/2, /*allow_pawns=*/true)) {
        std::fprintf(stderr, "usage: chess tb|tbdump <material>   e.g. Q, KQK, KQKR, KPK, KRPK\n");
        return false;
    }
    if (!tb::has_pawns(extras)) {
        const auto idx = std::make_shared<tb::Index>(std::move(extras));
        out.table  = tb::solve_sweep(*idx);
        out.decode = [idx](std::size_t i, Position& pos) { pos = idx->decode(i); return true; };
        return true;
    }
    const auto tables = std::make_shared<tb::MaterialTables>();
    const tb::MaterialTables::PawnTable& pt = tables->pawn_table(extras);
    out.table  = pt.table;
    out.decode = [tables, &pt](std::size_t i, Position& pos) { return tb::live_position(pt.index, i, pos); };
    return true;
}

int run_tb(int argc, char** argv) {
    std::string name;
    SolvedTable solved;
    if (!solve_named(argc, argv, name, solved)) return 1;
    const tb::Table& t = solved.table;

    std::printf("%-5s indices=%zu  W=%zu L=%zu D=%zu  maxWinDTM=%d plies (%d moves)\n",
                name.c_str(), t.value.size(), t.wins, t.losses, t.draws,
                t.max_win_dtm, (t.max_win_dtm + 1) / 2);

    // Show a deepest-forced-mate position (the hardest win) as a concrete,
    // externally-verifiable FEN. Longest mate => smallest positive value.
    if (t.wins > 0) {
        std::size_t deepest = 0;
        for (std::size_t i = 0; i < t.value.size(); ++i)
            if (t.value[i] > 0 && tb::win_dtm(t.value[i]) == t.max_win_dtm) { deepest = i; break; }
        Position pos;
        solved.decode(deepest, pos);
        std::printf("deepest win (%d-ply mate): %s\n", t.max_win_dtm, to_fen(pos).c_str());
    }
    return 0;
}

// Dump a sample of tablebase positions as CSV ("fen,category,signed_dtm") for
// external verification. signed_dtm is plies to mate: +ve if the side to move
// wins (delivers mate), -ve if it is being mated, 0 for a draw — the same
// convention the Lichess/Gaviota API uses, so a verifier can compare directly.
int run_tbdump(int argc, char** argv) {
    std::string name;
    SolvedTable solved;
    if (!solve_named(argc, argv, name, solved)) return 1;
    const int n = (argc >= 4) ? std::atoi(argv[3]) : 32;

    const tb::Table& t = solved.table;
    const std::size_t N = t.value.size();
    if (N == 0 || n <= 0) return 0;

    // Sample indices spread across the table, plus the two hardest positions
    // (deepest win / deepest loss) where bugs are most likely to hide.
    std::vector<std::size_t> picks;
    for (int k = 0; k < n; ++k) picks.push_back(static_cast<std::size_t>(k) * N / static_cast<std::size_t>(n));
    std::size_t deepest_win = 0, deepest_loss = 0;
    int best_win = -1, best_loss = -1;
    for (std::size_t i = 0; i < N; ++i) {
        const int16_t v = t.value[i];
        if (v > 0 && tb::win_dtm(v)  > best_win)  { best_win  = tb::win_dtm(v);  deepest_win  = i; }
        if (v < 0 && tb::loss_dtm(v) > best_loss) { best_loss = tb::loss_dtm(v); deepest_loss = i; }
    }
    if (best_win  >= 0) picks.push_back(deepest_win);
    if (best_loss >= 0) picks.push_back(deepest_loss);

    for (std::size_t i : picks) {
        // Pawn tables contain unused slots: step to the next real position.
        Position pos;
        while (!solved.decode(i, pos)) i = (i + 1) % N;
        const int16_t v = t.value[i];
        const char* cat = (v > 0) ? "win" : (v < 0) ? "loss" : "draw";
        const int signed_dtm = (v > 0) ? tb::win_dtm(v) : (v < 0) ? -tb::loss_dtm(v) : 0;
        std::printf("%s,%s,%d\n", to_fen(pos).c_str(), cat, signed_dtm);
    }
    return 0;
}

// ---- Tablebase persistence -------------------------------------------------

// Recompute WDL + deepest mate over a value payload (comb-indexed). Used by both
// tbsave (report what was written) and tbload (report what was read), so the two
// commands print comparable numbers for the same material.
void value_stats(const std::vector<int16_t>& value, std::size_t& w, std::size_t& l,
                 std::size_t& d, int& max_win_dtm) {
    w = l = d = 0;
    max_win_dtm = 0;
    for (const int16_t v : value) {
        if (v > 0)      { ++w; max_win_dtm = std::max(max_win_dtm, tb::win_dtm(v)); }
        else if (v < 0) { ++l; }
        else            { ++d; }
    }
}

// chess tbsave <material> <path>: solve on the CPU with the GPU kernels' code and
// save the table. A stand-in for the GPU programs where there is no GPU, so it uses
// the same settings: smaller tables are read from CHESS_TB_DIR if that is set.
// CHESS_TB_THREADS limits the threads. Practical up to 4 men.
int run_tbsave(int argc, char** argv) {
    std::vector<tb::Piece> extras;
    std::string name;
    if (argc < 4 || !tb::parse_material(argv[2], extras, name, /*max_extras=*/3, /*allow_pawns=*/true)) {
        std::fprintf(stderr, "usage: chess tbsave <material> <path>   e.g. KQK, KQKR, KPK\n");
        return 1;
    }
    const char* path = argv[3];
    const char* dir  = std::getenv("CHESS_TB_DIR");
    const char* env  = std::getenv("CHESS_TB_THREADS");
    const int threads = env && std::atoi(env) > 0 ? std::atoi(env) : default_threads();

    const auto t0 = std::chrono::steady_clock::now();
    tb::MaterialTables cpu;
    const tb::TableLoader load = tb::default_child_loader(cpu, dir ? dir : "");
    tb::Table t;
    if (tb::has_pawns(extras)) {
        const auto setup = tb::build_pawn_sweep(extras, load);
        if (!setup) return 1;
        t.value = tb::pawn_sweep_host(*setup, threads);
        if (!tb::write_table(path, setup->index, t.value)) return 1;
    } else {
        const tb::CombIndex idx(extras);
        const auto setup = tb::build_sweep_setup(idx, load);
        if (!setup) return 1;
        t.value = tb::sweep_on_host(*setup, threads);
        if (!tb::write_table(path, idx, t)) return 1;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::size_t w, l, d; int mw;
    value_stats(t.value, w, l, d, mw);
    std::printf("wrote %s  N=%zu  W=%zu L=%zu D=%zu  maxWinDTM=%d plies (mate-in-%d)  %.1fs\n",
                path, t.value.size(), w, l, d, mw, (mw + 1) / 2, secs);
    return 0;
}

// chess tbload <path> [FEN...] — load a .tb, report its stats and deepest-mate
// FENs, and (if a FEN is given) probe that position, exercising the on-disk
// probe path end to end.
int run_tbload(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: chess tbload <path> [FEN...]\n"); return 1; }
    auto tbl = tb::DiskTable::open(argv[2]);
    if (!tbl) return 1;  // open() already explained why on stderr

    std::vector<int16_t> value(tbl->size());
    for (std::size_t i = 0; i < tbl->size(); ++i) value[i] = tbl->value_at(i);
    std::size_t w, l, d; int mw;
    value_stats(value, w, l, d, mw);
    std::printf("loaded %s  material=%s  N=%zu  W=%zu L=%zu D=%zu  maxWinDTM=%d plies (mate-in-%d)\n",
                argv[2], tbl->name().c_str(), tbl->size(), w, l, d, mw, (mw + 1) / 2);

    // Demo-ready positions: the deepest forced mate for each side to move. Both
    // are needed: in e.g. KRNKQ the deepest mate (mate-in-69) belongs to the
    // queen side, which the canonical name puts on Black. The side to move is
    // only decoded for a candidate that would beat that side's current best, so
    // the scan stays cheap.
    auto stm_of = [](std::size_t i) { return static_cast<int>(i & 1); };  // both index layouts
    std::size_t best_i[2] = {0, 0};
    int best[2] = {-1, -1};
    for (std::size_t i = 0; i < value.size(); ++i) {
        const int16_t v = value[i];
        if (v <= 0) continue;
        const int dtm = tb::win_dtm(v);
        if (dtm <= std::min(best[0], best[1])) continue;  // can't beat either side's best
        const int s = stm_of(i);
        if (dtm > best[s]) { best[s] = dtm; best_i[s] = i; }
    }
    for (int s = 0; s < 2; ++s)
        if (Position pos; best[s] >= 0 && tbl->decode_pos(best_i[s], pos))
            std::printf("deepest win, %s to move (%s mates in %d): %s\n",
                        s == 0 ? "White" : "Black", s == 0 ? "White" : "Black",
                        (best[s] + 1) / 2, to_fen(pos).c_str());

    if (argc >= 4) {
        Position pos;
        const std::string fen = join_fen(argc, argv, 3);
        if (!set_fen(pos, fen)) { std::fprintf(stderr, "invalid FEN: %s\n", fen.c_str()); return 1; }
        const int16_t v = tbl->probe(pos);
        if (v > 0)      std::printf("probe: WIN  for side to move, mate in %d plies\n", tb::win_dtm(v));
        else if (v < 0) std::printf("probe: LOSS for side to move, mated in %d plies\n", tb::loss_dtm(v));
        else            std::printf("probe: DRAW\n");
    }
    return 0;
}

// ---- Interactive play + one-shot search ------------------------------------

// A position is illegal to search if the side NOT to move is in check: the
// previous move would have been illegal, and the engine (which only guards the
// mover's own king) would happily "capture" the exposed king and then evaluate a
// king-less board. Reject such FENs up front rather than crash.
bool position_legal(const Position& pos) {
    // Exactly one king per side. A malformed FEN with a missing (or duplicate)
    // king otherwise reaches king_square()/evaluate(), which index a nonexistent
    // king's square and read out of bounds -> segfault. Reject up front so the
    // driver prints an error instead of crashing. (The attack test below assumes
    // both kings exist, so this must come first.)
    const Bitboard kings = pos.by_type[type_index(PieceType::King)];
    if (popcount(kings & pos.by_color[color_index(Color::White)]) != 1) return false;
    if (popcount(kings & pos.by_color[color_index(Color::Black)]) != 1) return false;

    const Square their_king = movegen::king_square(pos, ~pos.side_to_move);
    return !movegen::is_attacked(pos, their_king, pos.side_to_move);
}

char piece_char(const Position& pos, Square s) {
    const PieceType t = pos.piece_type_on(s);
    if (t == PieceType::None) return '.';
    const char c = "PNBRQK"[type_index(t)];
    return pos.color_on(s) == Color::White ? c : static_cast<char>(std::tolower(c));
}

void print_board(const Position& pos) {
    for (int rank = 7; rank >= 0; --rank) {
        std::printf(" %d  ", rank + 1);
        for (int file = 0; file < 8; ++file)
            std::printf("%c ", piece_char(pos, make_square(file, rank)));
        std::printf("\n");
    }
    std::printf("    a b c d e f g h      %s to move\n",
                pos.side_to_move == Color::White ? "White" : "Black");
}

char promo_letter(PieceType pt) {
    switch (pt) {
        case PieceType::Knight: return 'n';
        case PieceType::Bishop: return 'b';
        case PieceType::Rook:   return 'r';
        default:                return 'q';
    }
}

// Match a user string ("e2e4", "e7e8q") to a legal move by from/to (+promotion).
// The flags (capture/castle/en-passant/promotion) come from the generated move,
// so the user never types them. A 4-char promotion defaults to queen.
Move match_user_move(const MoveList& ml, const std::string& in) {
    if (in.size() < 4) return MOVE_NONE;
    const int ff = in[0] - 'a', fr = in[1] - '1';
    const int tf = in[2] - 'a', tr = in[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7)
        return MOVE_NONE;
    const Square from = make_square(ff, fr), to = make_square(tf, tr);
    const char promo = in.size() >= 5 ? static_cast<char>(std::tolower(in[4])) : 0;

    Move fallback = MOVE_NONE;
    for (const Move m : ml) {
        if (move_from(m) != from || move_to(m) != to) continue;
        if (!is_promotion(m)) return m;
        const char letter = promo_letter(promotion_type(m));
        if (promo == 0) { if (letter == 'q') fallback = m; }  // default to queen
        else if (letter == promo) return m;
    }
    return fallback;
}

// Python's depth ladder: search deeper as material comes off the board.
int scaled_depth(const Position& pos, int base) {
    const int pieces = popcount(pos.occupied());
    if (pieces <= 4)  return base + 5;
    if (pieces <= 6)  return base + 4;
    if (pieces <= 8)  return base + 3;
    if (pieces <= 12) return base + 2;
    if (pieces <= 20) return base + 1;
    return base;
}

int run_search(int argc, char** argv) {
    const int depth = std::atoi(argv[2]);
    const std::string fen = join_fen(argc, argv, 3);
    Position pos;
    if (!set_fen(pos, fen)) { std::fprintf(stderr, "invalid FEN: %s\n", fen.c_str()); return 1; }
    if (!position_legal(pos)) {
        std::fprintf(stderr, "illegal position (side to move can capture the enemy king): %s\n", fen.c_str());
        return 1;
    }

    search::new_game();
    search::history_add(pos.zobrist);

    const auto t0 = std::chrono::steady_clock::now();
    const search::SearchResult r = search::find_best_move(pos, depth, /*verbose=*/true);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::printf("bestmove %s   score %+d (White's view)   nodes %llu   %.2fs   %.2f Mnps\n",
                move_to_uci(r.best_move).c_str(), r.score,
                static_cast<unsigned long long>(r.nodes), secs,
                secs > 0 ? r.nodes / secs / 1e6 : 0.0);
    return 0;
}

int run_play(int argc, char** argv) {
    // Optional [depth] then optional [FEN...]. Human plays White, engine Black
    // (matching the Python driver).
    int base_depth = 4;
    int fen_start = 2;
    if (argc >= 3 && std::isdigit(static_cast<unsigned char>(argv[2][0]))) {
        base_depth = std::atoi(argv[2]);
        fen_start = 3;
    }
    const std::string fen = join_fen(argc, argv, fen_start);
    Position pos;
    if (!set_fen(pos, fen)) { std::fprintf(stderr, "invalid FEN: %s\n", fen.c_str()); return 1; }
    if (!position_legal(pos)) {
        std::fprintf(stderr, "illegal position (side to move can capture the enemy king): %s\n", fen.c_str());
        return 1;
    }

    search::new_game();
    search::history_add(pos.zobrist);

    while (true) {
        std::printf("\n");
        print_board(pos);

        MoveList ml;
        movegen::generate_legal(pos, ml);
        if (ml.size() == 0) {
            if (movegen::in_check(pos))
                std::printf("Checkmate! %s wins.\n",
                            pos.side_to_move == Color::White ? "Black" : "White");
            else
                std::printf("Stalemate! Draw.\n");
            return 0;
        }

        // Draw claims — checked after mate/stalemate, which take precedence (a
        // checkmating move ends the game even on the 50th move). Without these the
        // driver's while(true) never terminates a game that can't be won: against
        // the perfectly-defending tablebase, an inaccurate attacker just shuffles
        // forever. history_add already ran for the position on the board, so its
        // count includes the current occurrence; >= 3 is a threefold.
        if (search::history_count(pos.zobrist) >= 3) {
            std::printf("Draw by threefold repetition.\n");
            return 0;
        }
        // 100 plies (50 full moves) with no pawn move or capture.
        if (pos.halfmove_clock >= 100) {
            std::printf("Draw by fifty-move rule.\n");
            return 0;
        }

        if (pos.side_to_move == Color::White) {
            std::printf("Your move (e2e4, promo e7e8q): ");
            std::fflush(stdout);
            std::string line;
            if (!std::getline(std::cin, line)) { std::printf("\n(input closed)\n"); return 0; }
            // strip trailing whitespace/CR
            while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
            const Move m = match_user_move(ml, line);
            if (m == MOVE_NONE) { std::printf("Illegal / unparsed move.\n"); continue; }
            StateInfo st; make_move(pos, m, st);
            search::history_add(pos.zobrist);
        } else {
            const int depth = scaled_depth(pos, base_depth);
            std::printf("Bot thinking (depth %d)...\n", depth);
            const auto t0 = std::chrono::steady_clock::now();
            const search::SearchResult r = search::find_best_move(pos, depth, /*verbose=*/false);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  %s   score %+d   %.2fs   %llu nodes\n",
                        move_to_uci(r.best_move).c_str(), r.score, secs,
                        static_cast<unsigned long long>(r.nodes));
            StateInfo st; make_move(pos, r.best_move, st);
            search::history_add(pos.zobrist);
        }
    }
}

// ---------------------------------------------------------------------------
// JSON API mode (`chess api`) — the backend for the web frontend.
//
// A persistent line protocol over stdin/stdout so the bridge server keeps ONE
// engine process alive (magics/tables built once) instead of paying process
// startup per move. Stateless per request: every command carries the FEN, so
// undo/redo/history live entirely in the frontend and the engine is a pure
// query service. One JSON object per line out; the caller reads line by line.
//
//   legal <fen...>         -> { ok, stm, check, status, eval_cp, tb_enabled, tb, moves:[...] }
//                             tb = {wdl, dtm} (side-to-move relative, dtm in plies) or null
//   go <depth> <fen...>    -> { ok, bestmove, cp, mate, nodes, depth }
//   quit                   -> exit
//
// `moves[]` carries, per legal move, its resulting FEN and a human note
// ("Qd2-d5+", "exd5", "O-O", "e7-e8=Q#") so the frontend never re-implements
// chess rules or notation — the perft-verified movegen is the single source.
// ---------------------------------------------------------------------------
std::string sq_name(Square s) {
    std::string r;
    r += static_cast<char>('a' + file_of(s));
    r += static_cast<char>('1' + rank_of(s));
    return r;
}

char piece_upper(PieceType t) {
    switch (t) {
        case PieceType::Pawn:   return 'P';
        case PieceType::Knight: return 'N';
        case PieceType::Bishop: return 'B';
        case PieceType::Rook:   return 'R';
        case PieceType::Queen:  return 'Q';
        case PieceType::King:   return 'K';
        default:                return '?';
    }
}

// "What piece moved where, and was it a check" — from-to notation (no SAN
// disambiguation needed): piece letter (omitted for pawns), from, '-'/'x', to,
// '=' promo, then '+'/'#' if the move gives check/mate. `before` is the position
// prior to the move (for the moving piece); the check/mate flags are computed by
// the caller on the resulting position.
std::string move_note(const Position& before, Move m, bool child_check, bool child_no_moves) {
    const MoveFlag f = move_flag(m);
    std::string s;
    if (f == MoveFlag::KingCastle)       s = "O-O";
    else if (f == MoveFlag::QueenCastle) s = "O-O-O";
    else {
        const Square from = move_from(m), to = move_to(m);
        const PieceType pt = before.piece_type_on(from);
        if (pt != PieceType::Pawn) s += piece_upper(pt);
        s += sq_name(from);
        s += is_capture(m) ? 'x' : '-';
        s += sq_name(to);
        if (is_promotion(m)) { s += '='; s += piece_upper(promotion_type(m)); }
    }
    if (child_check) s += child_no_moves ? '#' : '+';
    return s;
}

bool g_tb_enabled = false;  // set in main() when CHESS_TB_DIR is given

int run_api() {
    // FEN/notation values contain only spaces, '/', '-', '+', '#', '=', letters
    // and digits — none of JSON's special characters — so they need no escaping;
    // we wrap them in quotes directly.
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "quit" || cmd == "exit") break;

        if (cmd == "legal") {
            std::string fen;
            std::getline(iss, fen);
            if (!fen.empty() && fen.front() == ' ') fen.erase(0, 1);
            Position pos;
            if (!set_fen(pos, fen) || !position_legal(pos)) {
                std::printf("{\"ok\":false,\"error\":\"illegal position\"}\n");
                std::fflush(stdout);
                continue;
            }
            MoveList ml;
            movegen::generate_legal(pos, ml);
            const bool inchk = movegen::in_check(pos);
            const char* status = ml.size() == 0 ? (inchk ? "checkmate" : "stalemate")
                                                 : "normal";
            std::string out = "{\"ok\":true,\"stm\":\"";
            out += (pos.side_to_move == Color::White ? "w" : "b");
            out += "\",\"check\":";
            out += inchk ? "true" : "false";
            out += ",\"status\":\"";
            out += status;
            out += "\",\"eval_cp\":";
            out += std::to_string(eval::evaluate(pos));
            // Exact tablebase result for this position (side-to-move relative)
            // when probing is on and the material has a table; null otherwise.
            out += ",\"tb_enabled\":";
            out += g_tb_enabled ? "true" : "false";
            out += ",\"tb\":";
            const tb::ProbeResult pr = g_tb_enabled ? tb::probe(pos) : tb::ProbeResult{};
            if (pr.found)
                out += "{\"wdl\":" + std::to_string(pr.wdl) + ",\"dtm\":" + std::to_string(pr.dtm) + "}";
            else
                out += "null";
            out += ",\"moves\":[";
            for (int i = 0; i < ml.size(); ++i) {
                const Move m = ml[i];
                StateInfo st;
                make_move(pos, m, st);
                const bool cchk = movegen::in_check(pos);
                MoveList cml;
                movegen::generate_legal(pos, cml);
                const bool cno = cml.size() == 0;
                const std::string cfen = to_fen(pos);
                unmake_move(pos, m, st);
                if (i) out += ",";
                out += "{\"uci\":\"" + move_to_uci(m) + "\",\"from\":\"" + sq_name(move_from(m))
                     + "\",\"to\":\"" + sq_name(move_to(m)) + "\",\"note\":\""
                     + move_note(pos, m, cchk, cno) + "\",\"check\":" + (cchk ? "true" : "false")
                     + ",\"fen\":\"" + cfen + "\"}";
            }
            out += "]}";
            std::printf("%s\n", out.c_str());
            std::fflush(stdout);

        } else if (cmd == "go") {
            int depth = 4;
            iss >> depth;
            std::string fen;
            std::getline(iss, fen);
            if (!fen.empty() && fen.front() == ' ') fen.erase(0, 1);
            Position pos;
            if (!set_fen(pos, fen) || !position_legal(pos)) {
                std::printf("{\"ok\":false,\"error\":\"illegal position\"}\n");
                std::fflush(stdout);
                continue;
            }
            if (depth < 1) depth = 1;
            // Stateless: seed a fresh game with just this position so the search
            // has a valid (if minimal) history. Game-level repetition tracking is
            // the frontend's job; this keeps the API a pure per-request function.
            search::new_game();
            search::history_add(pos.zobrist);
            const search::SearchResult r = search::find_best_move(pos, depth, /*verbose=*/false);
            // Mate-score decoding mirrors search.cpp's MATE = 99999: a |score|
            // near MATE is a mate, distance-in-plies = MATE - |score|; report it
            // in moves (rounded up). 0 mate means an ordinary centipawn score.
            constexpr int MATE = 99'999;
            int mate = 0;
            if (r.score > MATE - 1000)       mate =  (MATE - r.score + 1) / 2;
            else if (r.score < -(MATE - 1000)) mate = -((MATE + r.score + 1) / 2);
            std::string out = "{\"ok\":true,\"bestmove\":\"" + move_to_uci(r.best_move)
                            + "\",\"cp\":" + std::to_string(r.score)
                            + ",\"mate\":" + std::to_string(mate)
                            + ",\"nodes\":" + std::to_string(static_cast<unsigned long long>(r.nodes))
                            + ",\"depth\":" + std::to_string(r.depth) + "}";
            std::printf("%s\n", out.c_str());
            std::fflush(stdout);

        } else if (!cmd.empty()) {
            std::printf("{\"ok\":false,\"error\":\"unknown command\"}\n");
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    slider::init();  // build magic tables once at startup

    // Opt-in tablebase probing: point CHESS_TB_DIR at a directory of <MATERIAL>.tb
    // files and the search uses them — saved tables where there are any, and
    // small ones solved in RAM. Unset (default) leaves probing off.
    if (const char* dir = std::getenv("CHESS_TB_DIR")) {
        tb::set_table_dir(dir);
        search::set_use_tablebase(true);
        g_tb_enabled = true;
    }

    if (argc >= 3 && std::strcmp(argv[1], "perft") == 0)  return run_perft(argc, argv, false);
    if (argc >= 3 && std::strcmp(argv[1], "divide") == 0) return run_perft(argc, argv, true);
    if (argc >= 2 && std::strcmp(argv[1], "tb") == 0)     return run_tb(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "tbdump") == 0) return run_tbdump(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "tbsave") == 0) return run_tbsave(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "tbload") == 0) return run_tbload(argc, argv);
    if (argc >= 3 && std::strcmp(argv[1], "search") == 0) return run_search(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "play") == 0)   return run_play(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "api") == 0)    return run_api();

    std::printf("ChessEngine v0.1.0\n");
    std::printf("usage:\n");
    std::printf("  chess perft  <depth> [FEN...]\n");
    std::printf("  chess divide <depth> [FEN...]\n");
    std::printf("  chess tb     <material>   e.g. Q, KQK, KQKR, KPK, KRPK\n");
    std::printf("  chess tbdump <material> [N]        sample positions as CSV (fen,cat,dtm)\n");
    std::printf("  chess tbsave <material> <path>     solve + persist a table to disk (.tb)\n");
    std::printf("  chess tbload <path> [FEN...]       load a .tb, print deepest-mate FENs; probe a FEN if given\n");
    std::printf("  chess search <depth> [FEN...]      best move for a position\n");
    std::printf("  chess play   [depth] [FEN...]      play vs the engine (you are White)\n");
    std::printf("  chess api                          JSON stdin/stdout service (web frontend)\n");
    return 0;
}
