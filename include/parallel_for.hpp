// Split a loop over CPU threads. Offline table work only, never in the search.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

// Run fn(begin, end) over [0, n) on `threads` threads. Chunks are handed out as
// threads finish, because the cost per position is uneven (illegal ones are nearly
// free) and equal fixed shares would leave threads idle.
template <class F>
void parallel_for(std::size_t n, int threads, F&& fn) {
    constexpr std::size_t kChunk = 1u << 15;
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (std::size_t b; (b = next.fetch_add(kChunk)) < n;) fn(b, std::min(b + kChunk, n));
        });
    for (std::thread& t : pool) t.join();
}

inline int default_threads() {
    return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
}
