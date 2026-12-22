// GPU pawn kernel gate, on the host: pawn_boundary + pawn_iterate must agree with
// the CPU solver (MaterialTables) on every position.
//
//   default  KPK and KKP solved from scratch with the kernels, a save/load round
//            trip of the pawn table, and the forced en-passant rule.
//   KPPK     self-mirrored pawn configurations
//   KPKR     capture-promotions
//   KPKP     en passant
//
// 4-man materials use one pass instead of a full solve: load the CPU solver's
// table and require the kernels to reproduce every value. That is as strong,
// because the DTM table is the update's only fixpoint: a win or loss needs a child
// exactly one ply nearer mate, so a wrong value cannot support itself.

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "slider.hpp"
#include "tb_disk.hpp"
#include "tb_pawn_sweep_setup.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* name, const char* m) { std::printf("[FAIL] %s: %s\n", name, m); ++g_failures; }

const int kThreads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 6u));

void check_solve(tb::MaterialTables& cpu, const std::vector<tb::Piece>& extras, const char* name) {
    const auto setup = tb::build_pawn_sweep(extras, tb::default_child_loader(cpu, ""));
    if (!setup) { fail(name, "setup failed"); return; }
    const std::vector<int16_t>  got  = tb::pawn_sweep_host(*setup, kThreads);
    const std::vector<int16_t>& want = cpu.pawn_table(extras).table.value;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    std::printf("%s  full solve: %zu indices, %zu mismatches\n", name, want.size(), bad);
    if (bad || got.size() != want.size()) fail(name, "kernel solve differs from the CPU solver");
}

void check_fixpoint(tb::MaterialTables& cpu, const std::vector<tb::Piece>& extras, const char* name) {
    const auto setup = tb::build_pawn_sweep(extras, tb::default_child_loader(cpu, ""));
    if (!setup) { fail(name, "setup failed"); return; }
    const std::vector<int16_t>& want = cpu.pawn_table(extras).table.value;
    std::vector<tb::DeviceChildTable> views;
    const tb::DevicePawnSweep P = setup->view(want.data(), views);

    std::atomic<std::size_t> next{0}, bad{0}, live{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t)
        pool.emplace_back([&] {
            std::vector<int16_t> v(P.slice_size), outside(P.slice_size);
            for (std::size_t s; (s = next.fetch_add(1)) < setup->index.num_slices();) {
                const int16_t* w = want.data() + s * P.slice_size;
                std::size_t my_bad = 0, my_live = 0;
                for (std::size_t k = 0; k < P.slice_size; ++k) {
                    tb::pawn_boundary(s, k, P, &v[k], &outside[k]);
                    if (outside[k] >= tb::kOutTerminal) {
                        my_bad += v[k] != w[k];
                    } else {
                        ++my_live;
                        my_bad += tb::pawn_iterate(s, k, P, w, outside.data()) != w[k];
                    }
                }
                bad += my_bad;
                live += my_live;
            }
        });
    for (std::thread& t : pool) t.join();
    std::printf("%s  one pass: %zu positions with moves, %zu mismatches\n", name, live.load(), bad.load());
    if (bad) fail(name, "CPU table is not a fixpoint of the kernels");
}

// When en passant is the only legal move it must be played, even if it loses and
// the position would otherwise be a stalemate draw. That needs 5 men to occur, so
// it is checked directly here with a made-up child table in which White, to move
// after the capture, always wins.
void check_forced_en_passant() {
    const tb::PawnIndex child({{Color::White, PieceType::Queen}, {Color::Black, PieceType::Pawn}});
    const int16_t win = tb::MATE - 11;
    const std::vector<int16_t> value(child.size(), win);
    tb::DeviceChildTable table{};
    table.kind       = tb::CHILD_PAWN;
    table.value      = value.data();
    table.pawn       = child.material();
    table.pawn_table = child.table();
    tb::DevicePawnSweep P{};
    slider::get_device_sliders(P.sliders);
    P.children = &table;  // child_id is all zeros: every lookup uses this table

    auto run = [&](const char* fen, int stored) {
        Position pos;
        if (!set_fen(pos, fen)) { fail("en passant", "bad FEN"); return 0; }
        return tb::pawn_en_passant(pos, stored, P);
    };
    const int loses = tb::age(-win);
    // Black's king is boxed in and the d-pawn blocked: only dxe3 is legal.
    if (run("k7/8/1Q6/8/3pP3/3K4/8/8 b - e3 0 1", 0) != loses) fail("en passant", "forced capture ignored");
    // The king can move, so the drawn value stands.
    if (run("k7/8/8/2Q5/3pP3/3K4/8/8 b - e3 0 1", 0) != 0) fail("en passant", "losing capture forced");
    // No black pawn beside the pushed pawn: nothing to add.
    if (run("k7/8/1Q6/8/1p2P3/3K4/8/8 b - e3 0 1", 0) != 0) fail("en passant", "impossible capture");
    std::printf("en passant  forced, optional and impossible captures checked\n");
}

void check_disk(tb::MaterialTables& cpu, const std::vector<tb::Piece>& extras) {
    const auto& t = cpu.pawn_table(extras);
    const char* path = "test_pawn_sweep_kpk.tb";
    if (!tb::write_table(path, t.index, t.table.value)) { fail("disk", "write"); return; }
    {
        const auto d = tb::DiskTable::open(path);
        if (!d || d->size() != t.index.size()) { fail("disk", "open"); }
        else {
            std::size_t bad = 0;
            for (std::size_t i = 0; i < d->size(); ++i) {
                Position pos;
                if (d->decode_pos(i, pos)) bad += d->probe(pos) != t.table.value[i];
            }
            if (bad) fail("disk", "a loaded value differs");
            else     std::printf("%s  saved and loaded, every value matches\n", d->name().c_str());
        }
    }
    std::remove(path);
}

}  // namespace

int main(int argc, char** argv) {
    slider::init();
    using PT = PieceType;
    const tb::Piece P{Color::White, PT::Pawn}, p{Color::Black, PT::Pawn}, r{Color::Black, PT::Rook};
    const std::string mode = argc > 1 ? argv[1] : "";
    tb::MaterialTables cpu;

    if (mode == "KPPK")      check_fixpoint(cpu, {P, P}, "KPPK");
    else if (mode == "KPKR") check_fixpoint(cpu, {P, r}, "KPKR");
    else if (mode == "KPKP") check_fixpoint(cpu, {P, p}, "KPKP");
    else {
        check_solve(cpu, {P}, "KPK");
        check_solve(cpu, {p}, "KKP");
        check_disk(cpu, {P});
        check_forced_en_passant();
    }

    if (g_failures == 0) { std::printf("\nAll pawn kernel tests passed.\n"); return 0; }
    std::printf("\n%d pawn kernel check(s) failed.\n", g_failures);
    return 1;
}
