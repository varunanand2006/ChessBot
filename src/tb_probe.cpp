#include "tb_probe.hpp"

#include <cstdio>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bitboard.hpp"
#include "tb_disk.hpp"
#include "tb_material.hpp"  // material_name_canonical
#include "tb_pawn_solve.hpp"
#include "tb_solve.hpp"

namespace tb {

namespace {

// Where the values of one material come from.
struct Source {
    std::optional<DiskTable> disk;
    bool                     swapped = false;  // the file has the colours the other way round
    bool                     in_ram  = false;  // solved here, in g_ram
};

// Keyed by packed piece counts, so a probe allocates nothing once its material
// has been seen. Materials without a table are kept too: not looked up again.
std::unordered_map<uint64_t, Source> g_sources;
MaterialTables                       g_ram;
std::string                          g_table_dir;

// Rejects ordinary positions with one popcount: this runs at every search node.
constexpr int kMaxMen = 7;

std::optional<DiskTable> map_if_exists(const std::vector<Piece>& extras) {
    const std::string path = g_table_dir + "/" + material_name_canonical(extras) + ".tb";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return std::nullopt;  // normal, so say nothing
    std::fclose(f);
    return DiskTable::map(path);  // explains a damaged file on stderr
}

Source find_source(const std::vector<Piece>& extras) {
    Source s;
    if (!g_table_dir.empty()) {
        s.disk = map_if_exists(extras);
        if (!s.disk) {
            // KRKQ is KQKR with the colours swapped, and only one of them is saved.
            std::vector<Piece> other = extras;
            for (Piece& p : other) p.color = ~p.color;
            s.disk    = map_if_exists(other);
            s.swapped = s.disk.has_value();
        }
    }
    // Solve small tables here: seconds. With pawns only KPK, since 4 men with
    // pawns take minutes on the CPU, too long in the middle of a search.
    s.in_ram = !s.disk && extras.size() <= (has_pawns(extras) ? 1u : 2u);
    return s;
}

// The table's value, which ignores en passant. Empty if there is no table.
std::optional<int16_t> stored_value(const Position& pos) {
    const uint64_t key = material_key(pos);
    if (key == 0) return int16_t{0};  // bare kings
    auto it = g_sources.find(key);
    if (it == g_sources.end()) it = g_sources.emplace(key, find_source(extras_of(pos))).first;

    const Source& s = it->second;
    if (s.disk)   return s.disk->probe(s.swapped ? swap_colors(pos) : pos);
    if (s.in_ram) return g_ram.value(pos);
    return std::nullopt;
}

}  // namespace

void set_table_dir(const std::string& dir) {
    g_table_dir = dir;
    g_sources.clear();
}

ProbeResult probe(const Position& pos) {
    if (popcount(pos.occupied()) > kMaxMen) return {};
    // Tables assume that nobody can castle.
    if (pos.castling != NO_CASTLING) return {};
    const Bitboard kings = pos.by_type[type_index(PieceType::King)];
    if (popcount(kings & pos.by_color[0]) != 1 || popcount(kings & pos.by_color[1]) != 1) return {};

    const std::optional<int16_t> stored = stored_value(pos);
    if (!stored) return {};

    int16_t v = *stored;
    if (pos.ep_square != Square::None) {
        Position p = pos;
        bool missing = false;  // no table for the position after a capture
        v = with_en_passant(p, v, [&](const Position& after) {
            const std::optional<int16_t> x = stored_value(after);
            missing |= !x;
            return x.value_or(0);
        });
        if (missing) return {};
    }
    if (v == 0) return {true, 0, 0};
    if (v > 0)  return {true, +1, win_dtm(v)};
    return {true, -1, loss_dtm(v)};
}

}  // namespace tb
