#!/bin/bash
# GPU reference run (smoke) of the ORIGINAL code (commit c918477) on issta-g2 (1x NVIDIA L4), env ~/venv_lora_gpu (Python 3.11).
# Working directory: ~/runs_lora/gpu_smoke/code (a fresh clone of commit c918477, so outputs of different runs do not mix).
set -e
mkdir -p ~/runs_lora/gpu_smoke && cd ~/runs_lora/gpu_smoke
test -d code || git clone -q https://github.com/Sunhui26yeah/lora-one-torchTPU-run code
cd code && git checkout -q c918477
export WANDB_MODE=offline
python=~/venv_lora_gpu/bin/python
$python run_exp.py -m model=t5base ++dataset_name=mrpc ++model.saving=false ++model.weight_decay=0.0 +init=gradient ++init.direction=LoRA-One ++init.scale=stable ++init.stable_gamma=64 ++init.max_length=128 +peft=all ++peft.lora_r=8 peft.use_rslora=True peft.lora_alpha=16 model.learning_rate=1e-4 ++seed=42 wandb.name=lora-one-mrpc model.epochs=0.99
