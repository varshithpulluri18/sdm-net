#!/bin/bash
# Record the exact environment for the paper's code-availability statement. Output: results/env_report.txt
mkdir -p results
{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; echo "git commit: $(git rev-parse --short HEAD 2>/dev/null)"
  echo "python: $(python --version 2>&1)"
  python -c "import torch; print('torch', torch.__version__, '| CUDA', torch.version.cuda, '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>/dev/null
  echo "--- pip freeze"; pip freeze
} > results/env_report.txt 2>&1
echo "wrote results/env_report.txt"
