#!/bin/bash
# Build nekRS on Derecho with the wake3d modules and the OCCA CUDA backend (A100).
# Usage, in a PBS job (CPU node): ./build_derecho.sh [extra cmake options]
#   NEKRS_PREFIX=<dir>  install directory (default: <this dir>/install)
#   JOBS=<n>            parallel build jobs (default: 8)
set -eo pipefail
if [ -z "$PBS_JOBID" ]; then
  echo "Run this in a PBS job: parallel builds are not allowed on login nodes." >&2
  exit 1
fi
cd "$(dirname "$(readlink -f "$0")")"

module restore wake3d
module load cuda/12.9.0
module list

export CC=mpicc CXX=mpicxx FC=mpif77
: "${NEKRS_PREFIX:=$PWD/install}"

# nvcc 12.9 rejects icpx as host compiler: use the g++ of the same environment for it.
# g++ is no MPI wrapper, so HYPRE's device sources need the MPI include directory.
# The compute nodes lack the bz2 and png libraries of the login nodes (optional in ADIOS).
# ADIOS SST (unused streaming engine) would link another libfabric than cray-mpich.
cmake -S . -B build -Wfatal-errors \
  -DCMAKE_INSTALL_PREFIX="$NEKRS_PREFIX" \
  -DOCCA_ENABLE_CUDA=ON -DOCCA_ENABLE_HIP=OFF -DOCCA_ENABLE_DPCPP=OFF -DOCCA_ENABLE_OPENCL=OFF \
  -DENABLE_HYPRE_GPU=ON \
  -DADIOS2_USE_SST=OFF \
  -DADIOS2_USE_BZip2=OFF -DADIOS2_USE_PNG=OFF \
  -DNEKRS_CUDA_HOST_COMPILER="$(command -v g++)" \
  -DNEKRS_CUDA_HOST_FLAGS="-I$CRAY_MPICH_DIR/include" \
  "$@"
cmake --build build --target install -j"${JOBS:-8}"
