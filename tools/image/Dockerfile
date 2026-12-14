# The robot station uses ROS 2 Jazzy, Ubuntu 24.04 and Python 3.12.
# Build from a clean export with tools/image/build.sh.
ARG BASE=ros:jazzy-ros-base-noble@sha256:c7f97b40c5f31c00622bad14535a1fda6cc4d650f3c4c1b21e898cb68e68f75c
ARG UV=ghcr.io/astral-sh/uv:0.8.22@sha256:9874eb7afe5ca16c363fe80b294fe700e460df29a55532bbfea234a0f12eddb1

FROM ${UV} AS uv

FROM ${BASE} AS station
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ca-certificates libgl1 libglib2.0-0t64 libusb-1.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
# UV_NO_GITHUB_FAST_PATH: git dependencies are fetched with git, not read from
# raw.githubusercontent.com, which some networks cannot reach.
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=600 \
    UV_NO_GITHUB_FAST_PATH=1
WORKDIR /opt/r2s2r
COPY pyproject.toml ./
COPY requirements/station.txt requirements/
COPY tools/image/ tools/image/
ARG UV_DEFAULT_INDEX
RUN python3 tools/image/roles.py install station

COPY . /opt/r2s2r
COPY tools/image/entrypoint.sh /usr/local/bin/r2s2r-entrypoint
ARG REVISION=unknown
RUN python3 tools/image/roles.py finish --revision "${REVISION}"
ENV PIPER_ROS2_VENV=/opt/venvs/station \
    PATH=/opt/r2s2r-image/bin:${PATH}
LABEL org.opencontainers.image.title="r2s2r station" \
      org.opencontainers.image.revision="${REVISION}"
ENTRYPOINT ["/usr/local/bin/r2s2r-entrypoint"]
CMD ["bash"]
