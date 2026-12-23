// A file mapped read-only into memory. The OS loads the 4 KB pages that are
// touched and can drop them again, so opening a 1.2 GB table costs nothing and a
// lookup costs one page. Reading the whole file instead would stall the search on
// first use and hold every table it meets in RAM (all 5-man tables are 67 GB).

#pragma once

#include <cstddef>
#include <string>
#include <utility>

class MappedFile {
public:
    MappedFile() = default;
    explicit MappedFile(const std::string& path);  // data() is null on failure
    ~MappedFile();

    MappedFile(MappedFile&& o) noexcept
        : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    MappedFile& operator=(MappedFile&& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        return *this;
    }

    const unsigned char* data() const { return data_; }
    std::size_t          size() const { return size_; }

private:
    const unsigned char* data_ = nullptr;
    std::size_t          size_ = 0;
};
