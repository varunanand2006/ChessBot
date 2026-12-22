// Pawn index gate: every legal placement has exactly one index, shared only with
// its file mirror.
//
// The reference is a plain enumeration written here: put every man on every
// square, keep the legal placements, and compare. It uses none of the index's
// tables or helpers. For each material:
//   A. encode is in range, and decode(encode(p)) is p or p mirrored a<->h. So two
//      positions that are not mirror images can never share an index.
//   B. each index is hit exactly twice (p and its mirror) or never, and it is
//      never hit exactly when decode calls it a hole. So nothing is missing.
//   C. all indices in one slice have the same pawns.
// 5-man spaces are too big to enumerate, so those are sampled (round trip only).
//
// "Legal placement" = kings apart, squares distinct, pawns on ranks 2-7. Side
// not to move in check is still included, as in the other indexers; the solver
// filters it.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "position.hpp"
#include "tb_pawn_index.hpp"
#include "types.hpp"

namespace {

int g_failures = 0;
void fail(const char* name, const char* m) { std::printf("[FAIL] %s: %s\n", name, m); ++g_failures; }

constexpr Color W = Color::White, B = Color::Black;
using PT = PieceType;
using Material = std::vector<tb::Piece>;

int flip(int s) { return (s / 8) * 8 + (7 - s % 8); }

bool kings_touch(int a, int b) {
    const int df = a % 8 - b % 8, dr = a / 8 - b / 8;
    return df >= -1 && df <= 1 && dr >= -1 && dr <= 1;
}

bool legal(const int* sq, const Material& m) {
    const int men = 2 + static_cast<int>(m.size());
    if (kings_touch(sq[0], sq[1])) return false;
    for (int a = 0; a < men; ++a)
        for (int b = a + 1; b < men; ++b) if (sq[a] == sq[b]) return false;
    for (std::size_t e = 0; e < m.size(); ++e)
        if (m[e].type == PT::Pawn && (sq[2 + e] < 8 || sq[2 + e] >= 56)) return false;
    return true;
}

// Same board? Each man of `a` must stand on a square where `b` has the same kind
// of man. Squares are distinct, so that is enough even for identical pieces.
bool same_board(const int* a, const int* b, const Material& m, bool mirrored) {
    auto at = [&](int s) { return mirrored ? flip(s) : s; };
    if (at(a[0]) != b[0] || at(a[1]) != b[1]) return false;
    for (std::size_t i = 0; i < m.size(); ++i) {
        bool found = false;
        for (std::size_t j = 0; j < m.size() && !found; ++j)
            found = m[i].color == m[j].color && m[i].type == m[j].type && at(a[2 + i]) == b[2 + j];
        if (!found) return false;
    }
    return true;
}

// Visit every legal placement once. Identical pieces must be listed next to each
// other; requiring ascending squares then counts each unordered set once.
template <class F>
void enumerate(const Material& m, int* sq, std::size_t slot, F&& visit) {
    if (slot == 2 + m.size()) { visit(); return; }
    for (int s = 0; s < 64; ++s) {
        bool ok = true;
        for (std::size_t k = 0; k < slot; ++k) ok = ok && sq[k] != s;
        if (slot == 1) ok = ok && !kings_touch(sq[0], s);
        if (slot >= 2) {
            const tb::Piece& p = m[slot - 2];
            if (p.type == PT::Pawn && (s < 8 || s >= 56)) ok = false;
            if (slot >= 3 && m[slot - 3].color == p.color && m[slot - 3].type == p.type &&
                s < sq[slot - 1]) ok = false;
        }
        if (!ok) continue;
        sq[slot] = s;
        enumerate(m, sq, slot + 1, visit);
    }
}

void check_full(const Material& m, const char* name) {
    const tb::PawnIndex idx(m);
    const std::size_t N = idx.size();
    std::vector<uint8_t> hits(N, 0);
    std::size_t placements = 0;
    bool range = true, orbit = true;

    int sq[8];
    enumerate(m, sq, 0, [&] {
        for (const Color stm : {W, B}) {
            ++placements;
            const std::size_t i = idx.encode(sq, stm);
            if (i >= N) { range = false; continue; }
            if (hits[i] < 255) ++hits[i];
            int back[8];
            Color s2;
            if (!idx.decode(i, back, &s2) || s2 != stm ||
                (!same_board(sq, back, m, false) && !same_board(sq, back, m, true))) orbit = false;
        }
    });
    if (!range) fail(name, "index out of range");
    if (!orbit) fail(name, "decode(encode(p)) is neither p nor its mirror");

    std::size_t used = 0;
    bool twice = true, holes = true, slices = true, round = true;
    int first[8];
    for (std::size_t i = 0; i < N; ++i) {
        int s[8];
        Color stm;
        const bool ok = idx.decode(i, s, &stm);
        if (hits[i] != 0 && hits[i] != 2) twice = false;
        if (ok != (hits[i] != 0)) holes = false;
        if (ok) {
            ++used;
            Position pos;
            if (idx.encode(s, stm) != i || !idx.decode_pos(i, pos) || idx.encode(pos) != i) round = false;
        }
        if (i % idx.slice_size() == 0) std::memcpy(first, s, sizeof(first));
        for (std::size_t e = 0; e < m.size(); ++e)
            if (m[e].type == PT::Pawn && s[2 + e] != first[2 + e]) slices = false;
    }
    if (!twice)  fail(name, "an index is not hit exactly twice (position + mirror)");
    if (!holes)  fail(name, "decode's holes differ from the indices never hit");
    if (!round)  fail(name, "encode(decode(i)) != i");
    if (!slices) fail(name, "pawns change inside a slice");
    if (used * 2 != placements) fail(name, "used indices != placements / 2");

    std::printf("%-6s size=%-9zu used=%-9zu holes=%.1f%%  placements=%-9zu slices=%zu\n", name, N,
                used, 100.0 * static_cast<double>(N - used) / static_cast<double>(N), placements,
                idx.num_slices());
}

void check_sampled(const Material& m, const char* name, std::size_t samples) {
    const tb::PawnIndex idx(m);
    const std::size_t step = (idx.size() / samples) | 1;  // odd, so both sides to move appear
    std::size_t used = 0;
    for (std::size_t i = 0; i < idx.size(); i += step) {
        int sq[8], mir[8];
        Color stm;
        if (!idx.decode(i, sq, &stm)) continue;
        ++used;
        if (!legal(sq, m)) { fail(name, "decoded an illegal placement"); return; }
        for (int k = 0; k < idx.men(); ++k) mir[k] = flip(sq[k]);
        Position pos;
        if (idx.encode(sq, stm) != i || idx.encode(mir, stm) != i ||
            !idx.decode_pos(i, pos) || idx.encode(pos) != i) { fail(name, "round trip"); return; }
    }
    std::printf("%-6s size=%-9zu sampled %zu round trips\n", name, idx.size(), used);
}

}  // namespace

int main(int argc, char** argv) {
    const tb::Piece P{W, PT::Pawn}, p{B, PT::Pawn};
    const tb::Piece R{W, PT::Rook}, r{B, PT::Rook}, n{B, PT::Knight};

    check_full({P}, "KPK");
    check_full({p}, "KKP");

    if (argc >= 2 && std::strcmp(argv[1], "slow") == 0) {
        std::printf("--- slow (4-man full, 5-man sampled) ---\n");
        check_full({P, p}, "KPKP");
        check_full({P, P}, "KPPK");  // has self-mirrored pawn pairs (a2+h2)
        check_full({R, P}, "KRPK");
        check_full({P, r}, "KPKR");
        check_sampled({R, P, r}, "KRPKR", 2'000'000);
        check_sampled({R, R, P}, "KRRPK", 2'000'000);
        check_sampled({P, P, p}, "KPPKP", 2'000'000);
        check_sampled({P, P, P}, "KPPPK", 2'000'000);
        check_sampled({P, P, n}, "KPPKN", 2'000'000);
    }

    if (g_failures == 0) { std::printf("\nAll pawn index tests passed.\n"); return 0; }
    std::printf("\n%d pawn index check(s) failed.\n", g_failures);
    return 1;
}
