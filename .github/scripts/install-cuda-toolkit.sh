#!/bin/sh
#
# Installs the CUDA toolkit packages teenygrad builds against: headers and libraries only, no
# driver, since the CI runners have no GPU. teeny-cuda's build.rs runs bindgen against these
# headers. The apt repository is ubuntu2404's, so the jobs that run this pin ubuntu-24.04.

set -e

wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cuda-nvcc-13-4 cuda-cudart-dev-13-4 cuda-nvrtc-dev-13-4 cuda-driver-dev-13-4 cuda-profiler-api-13-4
echo "/usr/local/cuda/bin" >> "$GITHUB_PATH"
