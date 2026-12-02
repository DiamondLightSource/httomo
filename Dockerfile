FROM mambaorg/micromamba:2.0.8-debian12-slim AS build

# Install binary GPU libraries and MPI-enabled HDF5 before resolving Python deps.
RUN micromamba install -y -c conda-forge \
    python=3.12 'blas[build=mkl]' 'numpy>=2.4,<3' 'cupy>=14.2' \
    'astra-toolbox>=2.5' openmpi=4.1.6 mpi mpi4py 'h5py[build=*openmpi*]' \
    tomopy=1.15.3 cuda-version=12.9 'cuda-cudart=12.9.*' gcc pip

COPY . .
RUN micromamba run python -m pip install --no-cache-dir '.[cpu,gpu]' 'tomobar>=2026.4.0' \
    && micromamba run python -m pip check \
    && micromamba run python -c "import h5py; assert h5py.get_config().mpi, 'Parallel HDF5 is required'"
RUN micromamba uninstall -n base -y gcc \
    && micromamba clean -y --all --force-pkgs-dirs

FROM nvidia/cuda:12.9.1-base-ubuntu24.04 AS deploy

COPY --from=build /opt/conda /opt/conda
ENV CONDA_PREFIX=/opt/conda
ENV OMPI_MCA_plm_rsh_agent=

ENTRYPOINT ["/opt/conda/bin/python", "-m", "httomo", "run"]
