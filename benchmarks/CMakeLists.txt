# Timing harnesses. Meaningful only in Release (-O3 -march=native), which is
# the default build type for this project.

add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE chess_engine chess_project_options)

# Tablebase generation baseline + WDL/DTM stats.
add_executable(tb_bench tb_bench.cpp)
target_link_libraries(tb_bench PRIVATE chess_engine chess_project_options)

# Search node-count reduction from tablebase probing.
add_executable(tb_probe_bench tb_probe_bench.cpp)
target_link_libraries(tb_probe_bench PRIVATE chess_engine chess_project_options)

# Search throughput (NPS).
add_executable(search_bench search_bench.cpp)
target_link_libraries(search_bench PRIVATE chess_engine chess_project_options)

# Share of the sweep's updates that were needed, and lookups that would cross GPUs.
# Counts, not timings. The test requires the same table as the real solver.
add_executable(tb_work_bench tb_work_bench.cpp)
target_link_libraries(tb_work_bench PRIVATE chess_engine chess_project_options)
add_test(NAME tb_work_bench COMMAND tb_work_bench --check KRK)
