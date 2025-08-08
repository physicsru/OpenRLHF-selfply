#!/usr/bin/env python3
"""
Kuhn Poker Training using synchronous VLLM (no Ray conflicts)
"""

import argparse
import subprocess
import sys
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Kuhn Poker with Sync VLLM")
    
    parser.add_argument("--num_episodes", type=int, default=8, help="Number of episodes")
    parser.add_argument("--max_epochs", type=int, default=2, help="Epochs per episode")
    parser.add_argument("--batch_size", type=int, default=48, help="Batch size")
    
    args = parser.parse_args()
    
    print(f"🎮 Kuhn Poker with Synchronous VLLM")
    print(f"Episodes: {args.num_episodes}, Epochs: {args.max_epochs}, Batch: {args.batch_size}")
    
    # Use synchronous VLLM to avoid Ray async conflicts
    cmd = [
        "python", "openrlhf/cli/train_ppo_ray.py",
        "--agent_func_path", "examples/python/agent_kuhn_poker.py",
        "--pretrain", "Qwen/Qwen3-4B",
        "--advantage_estimator", "dr_grpo",
        "--init_kl_coef", "0",
        
        # Conservative 8-GPU setup - proven to work from test
        "--actor_num_nodes", "1",
        "--actor_num_gpus_per_node", "8",
        "--reward_num_nodes", "1",
        "--reward_num_gpus_per_node", "8",
        "--vllm_num_engines", "2",              # Only 2 engines
        "--vllm_tensor_parallel_size", "4",     # 4-way tensor parallel each
        
        # Training parameters
        "--num_episodes", str(args.num_episodes),
        "--max_epochs", str(args.max_epochs),
        "--rollout_batch_size", str(args.batch_size),
        "--micro_rollout_batch_size", "6",
        "--train_batch_size", str(args.batch_size),
        "--micro_train_batch_size", "6",
        "--max_samples", str(args.num_episodes * 60),
        
        # Simple settings - avoid complex features
        "--zero_stage", "2",
        "--bf16",
        "--grad_accum_dtype", "fp32",
        
        # Conservative generation
        "--prompt_max_len", "400",
        "--generate_max_len", "200",
        
        # Learning
        "--actor_learning_rate", "8e-7",
        "--critic_learning_rate", "7.2e-6",
        
        # Logging
        "--save_steps", "3",
        "--logging_steps", "1",
        "--use_wandb", "kuhn-vllm-sync",
        
        # Self-play settings - proven from test
        "--n_samples_per_prompt", "1",
        "--temperature", "0.8",
        "--top_p", "0.9",
        
        # Force sync mode - avoid async issues
        "--enforce_eager",  # Disable CUDA graph
    ]
    
    print(f"🔧 VLLM: 2 engines × 4-way tensor parallel = 8 GPUs total")
    print(f"🔧 Using synchronous VLLM (no async Ray conflicts)")
    
    # Environment based on successful VLLM test
    env = os.environ.copy()
    env.update({
        # GPU setup - exactly like successful test
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        
        # NCCL settings - proven to work in multi-GPU test
        "NCCL_DEBUG": "WARN",
        "NCCL_TIMEOUT": "7200",  # 2 hours
        "TORCH_NCCL_BLOCKING_WAIT": "1",
        
        # VLLM settings - exactly like successful test
        "VLLM_USE_V1": "1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",  # Like in test
        
        # Memory
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        
        # Ray stability
        "RAY_memory_usage_threshold": "0.88",
        "RAY_IGNORE_UNHANDLED_ERRORS": "1",
        
        # Random port
        "MASTER_PORT": str(29500 + random.randint(2000, 7000)),
        
        # Threading
        "OMP_NUM_THREADS": "6",
    })
    
    print(f"🔧 MASTER_PORT: {env['MASTER_PORT']}")
    print(f"🔧 Environment matches successful VLLM test")
    print()
    
    # Clean Ray processes like in successful test
    print("🧹 Cleaning previous Ray sessions...")
    try:
        subprocess.run(["ray", "stop", "--force"], check=False, capture_output=True, timeout=10)
    except:
        pass
    
    print("🚀 Starting Kuhn Poker training...")
    try:
        result = subprocess.run(cmd, check=True, env=env)
        print("✅ Training completed successfully!")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted")
        return 1


if __name__ == "__main__":
    sys.exit(main())