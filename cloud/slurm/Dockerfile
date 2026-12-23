# Slurm controller and worker in one image, in two versions:
#   --target local   solves on the CPU, for the test in cloud/slurm/local
#   --target cloud   solves on an RTX 4090 or 5090; .github/workflows/tb-image.yml builds it
# Docker skips the stages that the chosen version does not use.

FROM ubuntu:24.04 AS build-local
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/chess
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY tests tests
COPY benchmarks benchmarks
RUN cmake -B build -G Ninja && cmake --build build --target chess

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build-cloud
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/chess
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY tests tests
COPY benchmarks benchmarks
COPY cuda cuda
# CHESS_MARCH: the image is built on one computer and runs on another, so not "native".
# compute_89 for both GPUs: nvcc 12.8 builds wrong code for the 5090 through its own
# front end (see cuda/PROFILING.md).
RUN cmake -B build -G Ninja -DCHESS_MARCH=x86-64-v3 -DCMAKE_CUDA_ARCHITECTURES=OFF \
        "-DCMAKE_CUDA_FLAGS=-gencode arch=compute_89,code=[sm_89,sm_120]" \
    && cmake --build build --target cuda_sweep_check cuda_pawn_sweep

FROM ubuntu:24.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
        slurm-wlm slurmdbd mariadb-server munge python3 python3-boto3 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /etc/slurm /var/spool/slurmd
COPY cloud/known_tables.sha256 /opt/chess/cloud/
COPY cloud/slurm /opt/chess/cloud/slurm
WORKDIR /opt/chess/cloud/slurm
RUN chmod +x *.py && ln -s tb_machines.py tb_resume && ln -s tb_machines.py tb_suspend
ENTRYPOINT ["python3", "/opt/chess/cloud/slurm/tb_start.py"]

FROM base AS local
COPY --from=build-local /opt/chess/build/chess /opt/chess/build/chess

# No CUDA toolkit here: the programs contain the CUDA runtime, and RunPod adds the driver.
FROM base AS cloud
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY --from=build-cloud /opt/chess/build/cuda/cuda_sweep_check /opt/chess/build/cuda/cuda_pawn_sweep /opt/chess/build/cuda/
