// Tablebase persistence — on-disk format + loader for solved CombIndex tables.
//
// The GPU-generated 5-man tables are computed, verified, then freed; nothing
// keeps them. This module gives them a durable home: a solved Table.value[] is
// written to a `.tb` file and loaded back into something the engine can probe,
// so a 5-man table generated once (on the GPU) is reusable without regenerating.
//
// Two layouts, told apart by the header's `scheme`: tb::CombIndex (pawnless) and
// tb::PawnIndex (with pawns), the indexes the GPU solves use. The dense tb::Index
// tops out at 4 men and rebuilds in seconds, so it isn't a target.
//
// A table is fully described by (extras, N, value[]): the extra-piece list
// reconstructs the index on load (radices are functions of the material), N
// is its size, and value[] is the int16 mate-score array (tb_solve.hpp scale).
// So the file is a small self-describing header + the raw int16 payload.
//
// open() reads the whole file and checks it, for the solvers and tools. map() is
// for the search, which reads a few values out of many large tables.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "mapped_file.hpp"
#include "position.hpp"
#include "tb_comb_index.hpp"
#include "tb_index.hpp"   // tb::Piece
#include "tb_pawn_index.hpp"
#include "tb_solve.hpp"   // tb::Table

namespace tb {

// Write `tbl` (a CombIndex-aligned solved table) for material `idx` to `path`.
// Returns false (and prints a reason to stderr) on a size mismatch or I/O error.
bool write_table(const std::string& path, const CombIndex& idx, const Table& tbl);
bool write_table(const std::string& path, const PawnIndex& idx, const std::vector<int16_t>& value);

// A loaded table: the value payload plus the index rebuilt from the stored
// material, so it can turn a Position into an exact result. Move-only; constructed
// only via open() or map().
class DiskTable {
public:
    // Load + validate `path` (magic, version, checksum, and that the rebuilt
    // index size matches the stored N). Returns nullopt on any failure.
    static std::optional<DiskTable> open(const std::string& path);

    // The same without reading the values: they stay in the file, mapped into
    // memory. Skips the checksum, which would mean reading all of it.
    static std::optional<DiskTable> map(const std::string& path);

    std::size_t               size()   const { return size_; }
    const std::vector<Piece>& extras() const { return pawn_ ? pawn_->extras() : comb_->extras(); }
    const std::string&        name()   const { return name_; }

    int16_t value_at(std::size_t i) const { return data_[i]; }

    // Position at index i. False if a pawn table does not use that index.
    bool decode_pos(std::size_t i, Position& pos) const;

    // Hand over the values without copying them; the table is empty afterwards.
    // Only after open().
    std::vector<int16_t> take_values() { size_ = 0; return std::move(value_); }

    // Exact result for `pos` (side-to-move relative, tb_solve.hpp scale). The
    // caller guarantees `pos` is this material with a legal king pair. En passant
    // is not included: it needs other tables (see tb::probe).
    int16_t probe(const Position& pos) const;

private:
    DiskTable() = default;
    bool init(const std::string& path, const std::vector<Piece>& extras, uint64_t n_entries);

    std::optional<CombIndex> comb_;  // exactly one of these two is set
    std::optional<PawnIndex> pawn_;
    std::string              name_;
    std::vector<int16_t>     value_;  // after open()
    MappedFile               file_;   // after map()
    const int16_t*           data_ = nullptr;  // into value_ or file_
    std::size_t              size_ = 0;
};

// The same position with White and Black exchanged, mirrored top to bottom. En
// passant and castling are dropped: tables do not store them.
Position swap_colors(const Position& p);

// Load the solved values for `extras` from `dir`, in that material's own index
// order. Only one of KQKR / KRKQ is ever solved, since they are the same endgame
// with the colours swapped; if the file is the other one, it is converted.
enum class LoadResult { Loaded, NotFound, Failed };
LoadResult load_values(const std::string& dir, const std::vector<Piece>& extras,
                       std::vector<int16_t>& value);

}  // namespace tb
