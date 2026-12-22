# Slurm controller and worker in one image (local CPU version).
#   docker compose -f cloud/slurm/compose.yml up -d --build
# Compiled with -march=native, so build it on the machine that runs it.
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/chess
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY tests tests
COPY benchmarks benchmarks
RUN cmake -B build -G Ninja && cmake --build build --target chess

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends slurm-wlm slurmdbd mariadb-server munge python3 \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /etc/slurm /var/spool/slurmd
COPY --from=build /opt/chess/build/chess /opt/chess/build/chess
COPY cloud/slurm /opt/chess/cloud/slurm
WORKDIR /opt/chess/cloud/slurm
RUN chmod +x *.py && ln -s tb_machines.py tb_resume && ln -s tb_machines.py tb_suspend
ENTRYPOINT ["python3", "/opt/chess/cloud/slurm/tb_start.py"]
