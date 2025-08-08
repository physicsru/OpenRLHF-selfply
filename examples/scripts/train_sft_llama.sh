#!/bin/sh
#PBS -q rt_HF
#PBS -l select=1
#PBS -l walltime=2:00:00
#PBS -N qwen3_4b_sft
#PBS -P gcb50389
#PBS -j oe

set -x

module load cuda/12.8
module load cudnn/9.5/9.5.1 
#module load nccl/2.25/2.25.1-1 

cd /groups/gcb50389/ru.wang/code/OpenRLHF-selfply

source /groups/gcb50389/ru.wang/miniconda/bin/activate


rm -rf $TMPDIR/ray/session_*
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PIP_CACHE_DIR=/groups/gcb50389/ru.wang/pip_cache
export HF_MODULES_CACHE=/groups/gcb50389/ru.wang/hf_cache
export HF_DATASETS_CACHE=/groups/gcb50389/ru.wang/hf_cache
export TRANSFORMERS_CACHE=/groups/gcb50389/ru.wang/model_path
export TRITON_CACHE_DIR=/groups/gcb50389/ru.wang/triton
export HOME=/groups/gcb50389/ru.wang

conda activate openrlhf

export RAY_object_spilling_threshold=0.99

export WANDB_API_KEY=3ddada10760318e2ddba58ef19546cd83a11a010
export RAY_memory_usage_threshold=0.99
export RAY_memory_monitor_refresh_ms=1000

export HYDRA_FULL_ERROR=1
# export TOKENIZERS_PARALLELISM="true"
# export NCCL_DEBUG="INFO"
# export NCCL_SOCKET_IFNAME=^lo,docker
# export NCCL_IB_DISABLE=0
# export NCCL_IB_HCA=^mlx4,mlx5
# export NCCL_NET_GDR_LEVEL=2
# export NCCL_IB_TIMEOUT=22
# export NCCL_IB_RETRY_CNT=7
#export NCCL_TIMEOUT=3600
#export NCCL_BLOCKING_WAIT=1
#export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
#export OMP_NUM_THREADS=1
export VLLM_USE_V1=1
#export RAY_IGNORE_UNHANDLED_ERRORS=1

echo "start training"
echo "Current directory: $(pwd)"


set -x

read -r -d '' training_commands <<EOF
openrlhf.cli.train_sft \
   --max_len 2048 \
   --dataset Open-Orca/OpenOrca \
   --input_key question \
   --output_key response \
   --train_batch_size 512 \
   --micro_train_batch_size 32 \
   --max_samples 10000 \
   --pretrain Qwen/Qwen3-4B \
   --save_path ./checkpoint/qwen3-4b-sft \
   --save_steps -1 \
   --logging_steps 1 \
   --eval_steps -1 \
   --zero_stage 2 \
   --max_epochs 1 \
   --bf16 \
   --flash_attn \
   --learning_rate 5e-6 \
   --load_checkpoint \
   --packing_samples \
   --gradient_checkpointing
EOF
    # --wandb [WANDB_TOKENS]
    # --packing_samples

if [[ ${1} != "slurm" ]]; then
    deepspeed --module $training_commands
fi