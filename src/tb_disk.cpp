#include "tb_disk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "tb_material.hpp"  // type_letter
#include "types.hpp"

namespace tb {

namespace {

// Fixed 128-byte little-endian header. Field order is chosen so every member is
// naturally aligned and the struct is exactly 128 bytes with no padding, so the
// int16 payload begins at offset 128 (2-byte aligned) — mmap-friendly for later.
constexpr char     kMagic[8]  = {'C', 'H', 'E', 'S', 'S', 'T', 'B', '\0'};
constexpr uint32_t kVersion   = 1;
constexpr uint32_t kSchemeComb = 0;  // CombIndex layout
constexpr uint32_t kSchemePawn = 1;  // PawnIndex layout
constexpr int      kMaxExtras  = 6;

struct Header {
    char     magic[8];
    uint32_t version;
    uint32_t scheme;
    uint64_t n_entries;
    uint32_t men;
    uint32_t extras_count;
    uint8_t  extras[2 * kMaxExtras];  // (color, type) byte pairs
    char     name[20];                // human-readable, null-padded (e.g. "KQKR")
    uint64_t checksum;                // of the value payload, see checksum()
    uint8_t  reserved[56];
};
static_assert(sizeof(Header) == 128, "on-disk header must be exactly 128 bytes");

// Catches truncated or damaged files; not a security check. This is FNV-1a except
// for the starting value, which is missing the last digit of the standard one
// (14695981039346656037). That does not weaken the check, and correcting it would
// make every existing .tb file fail to load.
uint64_t checksum(const void* data, std::size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool write_values(const std::string& path, uint32_t scheme, const std::vector<Piece>& extras,
                  std::size_t index_size, const std::vector<int16_t>& value) {
    if (value.size() != index_size) {
        std::fprintf(stderr, "write_table: value size %zu != index size %zu\n",
                     value.size(), index_size);
        return false;
    }
    if (extras.size() > static_cast<std::size_t>(kMaxExtras)) {
        std::fprintf(stderr, "write_table: %zu extras exceeds max %d\n", extras.size(), kMaxExtras);
        return false;
    }

    Header h{};
    std::memcpy(h.magic, kMagic, sizeof(h.magic));
    h.version      = kVersion;
    h.scheme       = scheme;
    h.n_entries    = index_size;
    h.men          = static_cast<uint32_t>(2 + extras.size());
    h.extras_count = static_cast<uint32_t>(extras.size());
    for (std::size_t i = 0; i < extras.size(); ++i) {
        h.extras[2 * i]     = static_cast<uint8_t>(color_index(extras[i].color));
        h.extras[2 * i + 1] = static_cast<uint8_t>(type_index(extras[i].type));
    }
    const std::string name = material_name_canonical(extras);
    std::memcpy(h.name, name.c_str(), std::min(name.size(), sizeof(h.name) - 1));

    const std::size_t n = value.size();
    h.checksum = checksum(value.data(), n * sizeof(int16_t));

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "write_table: cannot open %s for writing\n", path.c_str()); return false; }
    const bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 &&
                    std::fwrite(value.data(), sizeof(int16_t), n, f) == n;
    std::fclose(f);
    if (!ok) { std::fprintf(stderr, "write_table: write failed for %s\n", path.c_str()); return false; }
    return true;
}

}  // namespace

bool write_table(const std::string& path, const CombIndex& idx, const Table& tbl) {
    return write_values(path, kSchemeComb, idx.extras(), idx.size(), tbl.value);
}

bool write_table(const std::string& path, const PawnIndex& idx, const std::vector<int16_t>& value) {
    return write_values(path, kSchemePawn, idx.extras(), idx.size(), value);
}

namespace {

// Validate a header and unpack its material. Explains a refusal on stderr.
bool read_header(const std::string& path, const Header& h, std::vector<Piece>& extras) {
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) {
        std::fprintf(stderr, "DiskTable: %s bad magic\n", path.c_str());
        return false;
    }
    if (h.version != kVersion) {
        std::fprintf(stderr, "DiskTable: %s unsupported version %u\n", path.c_str(), h.version);
        return false;
    }
    if (h.scheme != kSchemeComb && h.scheme != kSchemePawn) {
        std::fprintf(stderr, "DiskTable: %s unsupported index scheme %u\n", path.c_str(), h.scheme);
        return false;
    }
    if (h.extras_count > static_cast<uint32_t>(kMaxExtras)) {
        std::fprintf(stderr, "DiskTable: %s bad extras_count %u\n", path.c_str(), h.extras_count);
        return false;
    }
    extras.resize(h.extras_count);
    for (uint32_t i = 0; i < h.extras_count; ++i) {
        extras[i].color = static_cast<Color>(h.extras[2 * i]);
        extras[i].type  = static_cast<PieceType>(h.extras[2 * i + 1]);
    }
    if (has_pawns(extras) != (h.scheme == kSchemePawn)) {
        std::fprintf(stderr, "DiskTable: %s material does not fit its index scheme\n", path.c_str());
        return false;
    }
    return true;
}

}  // namespace

// Rebuild the index from the stored material and confirm it agrees with the
// stored size — a mismatch means the file's material and payload disagree.
bool DiskTable::init(const std::string& path, const std::vector<Piece>& extras, uint64_t n_entries) {
    if (has_pawns(extras)) pawn_.emplace(extras);
    else                   comb_.emplace(extras);
    name_ = material_name_canonical(extras);
    size_ = pawn_ ? pawn_->size() : comb_->size();
    if (size_ == n_entries) return true;
    std::fprintf(stderr, "DiskTable: %s index size %zu != stored N %llu\n",
                 path.c_str(), size_, static_cast<unsigned long long>(n_entries));
    return false;
}

std::optional<DiskTable> DiskTable::open(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "DiskTable: cannot open %s\n", path.c_str()); return std::nullopt; }

    Header h{};
    if (std::fread(&h, sizeof(h), 1, f) != 1) {
        std::fprintf(stderr, "DiskTable: %s too short for header\n", path.c_str());
        std::fclose(f);
        return std::nullopt;
    }
    std::vector<Piece> extras;
    DiskTable t;
    if (!read_header(path, h, extras) || !t.init(path, extras, h.n_entries)) {
        std::fclose(f);
        return std::nullopt;
    }
    t.value_.resize(t.size_);
    const bool read_ok = std::fread(t.value_.data(), sizeof(int16_t), t.size_, f) == t.size_;
    std::fclose(f);
    if (!read_ok) {
        std::fprintf(stderr, "DiskTable: %s payload truncated\n", path.c_str());
        return std::nullopt;
    }
    if (checksum(t.value_.data(), t.size_ * sizeof(int16_t)) != h.checksum) {
        std::fprintf(stderr, "DiskTable: %s checksum mismatch (corrupt)\n", path.c_str());
        return std::nullopt;
    }
    t.data_ = t.value_.data();
    return t;
}

std::optional<DiskTable> DiskTable::map(const std::string& path) {
    DiskTable t;
    t.file_ = MappedFile(path);
    if (!t.file_.data()) { std::fprintf(stderr, "DiskTable: cannot map %s\n", path.c_str()); return std::nullopt; }

    Header h{};
    if (t.file_.size() < sizeof(h)) {
        std::fprintf(stderr, "DiskTable: %s too short for header\n", path.c_str());
        return std::nullopt;
    }
    std::memcpy(&h, t.file_.data(), sizeof(h));
    std::vector<Piece> extras;
    if (!read_header(path, h, extras) || !t.init(path, extras, h.n_entries)) return std::nullopt;
    if (t.file_.size() != sizeof(h) + t.size_ * sizeof(int16_t)) {
        std::fprintf(stderr, "DiskTable: %s has the wrong length\n", path.c_str());
        return std::nullopt;
    }
    // Aligned: a mapping starts on a page and the header is 128 bytes.
    t.data_ = reinterpret_cast<const int16_t*>(t.file_.data() + sizeof(h));
    return t;
}

bool DiskTable::decode_pos(std::size_t i, Position& pos) const {
    if (pawn_) return pawn_->decode_pos(i, pos);
    pos = comb_->decode_pos(i);
    return true;
}

int16_t DiskTable::probe(const Position& pos) const {
    const std::size_t i = pawn_ ? pawn_->encode(pos) : comb_->encode(pos);
    return i < size_ ? data_[i] : int16_t{0};
}

Position swap_colors(const Position& p) {
    Position q{};
    for (int t = 0; t < NUM_PIECE_TYPES; ++t) q.by_type[t] = __builtin_bswap64(p.by_type[t]);
    q.by_color[0]  = __builtin_bswap64(p.by_color[1]);
    q.by_color[1]  = __builtin_bswap64(p.by_color[0]);
    q.side_to_move = ~p.side_to_move;
    return q;
}

LoadResult load_values(const std::string& dir, const std::vector<Piece>& extras,
                       std::vector<int16_t>& value) {
    auto path_of = [&](const std::vector<Piece>& e) { return dir + "/" + material_name_canonical(e) + ".tb"; };
    // Not std::filesystem: with it, the program cannot start on Windows when an older
    // libstdc++ (such as the one in Git Bash) comes first on PATH.
    auto exists = [](const std::string& p) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (f) std::fclose(f);
        return f != nullptr;
    };

    if (const std::string path = path_of(extras); exists(path)) {
        auto t = DiskTable::open(path);
        if (!t) return LoadResult::Failed;
        value = t->take_values();
        return LoadResult::Loaded;
    }

    std::vector<Piece> swapped = extras;
    for (Piece& p : swapped) p.color = ~p.color;
    const std::string path = path_of(swapped);
    if (!exists(path)) return LoadResult::NotFound;
    const auto t = DiskTable::open(path);
    if (!t) return LoadResult::Failed;

    auto convert = [&](const auto& idx, auto&& decode) {
        value.assign(idx.size(), 0);
        Position pos;
        for (std::size_t i = 0; i < idx.size(); ++i)
            if (decode(i, pos)) value[i] = t->probe(swap_colors(pos));
    };
    if (has_pawns(extras)) {
        const PawnIndex idx(extras);
        convert(idx, [&](std::size_t i, Position& pos) { return idx.decode_pos(i, pos); });
    } else {
        const CombIndex idx(extras);
        convert(idx, [&](std::size_t i, Position& pos) { pos = idx.decode_pos(i); return true; });
    }
    return LoadResult::Loaded;
}

}  // namespace tb
