#!/usr/bin/env bash
# Run nvidia-smi on the GPU node through the MIG Node Agent pod (host driver libraries).
exec kubectl -n or-sim exec ds/mig-node-agent -- env LD_LIBRARY_PATH=/host/usr/lib/x86_64-linux-gnu /host/usr/bin/nvidia-smi "$@"
