#!/bin/bash
# Attempt 0 (setup) on issta-v5e1: the TPU setup script as run at 2026-12-28T03:25Z (working directory ~, log ~/lora_setup_tpu.log).
# Run as: nohup bash tpu_setup.sh > lora_setup_tpu.log 2>&1 &
step() { echo "=== $(date -u +%FT%TZ) STEP: $*"; bash -o pipefail -c "$*"; ec=$?; echo "=== $(date -u +%FT%TZ) EXIT $ec: $*"; return $ec; }
cd ~
step "python3 --version; df -h / | tail -1; ls /dev/vfio || true"
step "rm -rf ~/lora-one && git clone -q https://github.com/Sunhui26yeah/lora-one-torchTPU-run ~/lora-one && git -C ~/lora-one log --oneline -1"
step "python3.12 --version || (sudo apt-get update -qq && sudo apt-get install -y -qq python3.12 python3.12-venv) 2>&1 | tail -3"
step "rm -rf ~/venv_lora_tpu && python3.12 -m venv ~/venv_lora_tpu && ~/venv_lora_tpu/bin/pip install -q -U pip 2>&1 | tail -2"
step "~/venv_lora_tpu/bin/pip install torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3"
step "grep -v -E '^(nvidia-|triton==|torch==|torchvision==|torchaudio==|flash-attn==|huggingface-cli==)' ~/lora-one/requirements.txt > ~/req_tpu.txt && ~/venv_lora_tpu/bin/pip install -r ~/req_tpu.txt --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -5"
step "~/venv_lora_tpu/bin/python -c 'import torch, torch_tpu, transformers, datasets, peft, accelerate; t=torch.ones(2,device=\"tpu\"); print(torch.__version__, (t*2).cpu(), transformers.__version__, datasets.__version__, peft.__version__, accelerate.__version__)'"
step "cd ~/lora-one && ~/venv_lora_tpu/bin/python -c 'from data import load_mrpc; a,b,c=load_mrpc(); print(len(a),len(b))'"
step "~/venv_lora_tpu/bin/python -c 'from transformers import AutoModelForSeq2SeqLM, AutoTokenizer; AutoTokenizer.from_pretrained(\"t5-base\"); m=AutoModelForSeq2SeqLM.from_pretrained(\"t5-base\"); print(sum(p.numel() for p in m.parameters()))'"
echo SETUP_DONE
