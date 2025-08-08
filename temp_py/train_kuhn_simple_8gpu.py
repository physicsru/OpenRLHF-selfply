#!/usr/bin/env python3
"""
Simple 8-GPU Kuhn Poker Training - Avoids Ray placement group conflicts
"""

import argparse
import subprocess
import sys
import os
import random
import time


def main():
    parser = argparse.ArgumentParser(description="Simple 8-GPU Kuhn Poker Training")
    
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--max_epochs", type=int, default=2, help="Epochs per episode")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    
    args = parser.parse_args()
    
    print(f"🎮 Simple 8-GPU Kuhn Poker Training")
    print(f"Episodes: {args.num_episodes}, Epochs: {args.max_epochs}, Batch: {args.batch_size}")
    
    # ULTRA SIMPLE configuration - no placement group conflicts
    cmd = [
        "python", "openrlhf/cli/train_ppo_ray.py",
        "--agent_func_path", "examples/python/agent_kuhn_poker.py",
        "--pretrain", "Qwen/Qwen3-4B",
        "--advantage_estimator", "dr_grpo",
        "--init_kl_coef", "0",
        
        # 8 GPUs - SIMPLE allocation (no colocation to avoid conflicts)
        "--actor_num_nodes", "1",
        "--actor_num_gpus_per_node", "8",
        "--reward_num_nodes", "1", 
        "--reward_num_gpus_per_node", "8",
        "--vllm_num_engines", "1",              # SINGLE VLLM engine 
        "--vllm_tensor_parallel_size", "8",     # 8-way tensor parallel
        # NO --colocate_all_models to avoid placement group conflicts
        
        # Training parameters
        "--num_episodes", str(args.num_episodes),
        "--max_epochs", str(args.max_epochs), 
        "--rollout_batch_size", str(args.batch_size),
        "--micro_rollout_batch_size", "8",
        "--train_batch_size", str(args.batch_size),
        "--micro_train_batch_size", "8",
        "--max_samples", str(args.num_episodes * 50),
        
        # SIMPLE model settings - avoid complex features
        "--zero_stage", "2",       # Stable ZeRO-2
        "--bf16", 
        "--grad_accum_dtype", "fp32",
        
        # Conservative settings
        "--prompt_max_len", "512",
        "--generate_max_len", "256", 
        
        # Learning
        "--actor_learning_rate", "1e-6",
        "--critic_learning_rate", "9e-6",
        
        # Logging
        "--save_steps", "5",
        "--logging_steps", "2", 
        "--use_wandb", "kuhn-simple-8gpu",
        
        # Self-play
        "--n_samples_per_prompt", "1",
        "--temperature", "1.0",
        "--top_p", "1.0",
    ]
    
    print(f"🔧 Configuration: 1 VLLM engine × 8-way tensor parallel = All 8 GPUs")
    print(f"🔧 Actor: 8 GPUs, Reward: 8 GPUs, No colocation")
    print()
    
    # MINIMAL environment - avoid complex settings
    env = os.environ.copy()
    env.update({
        # Basic CUDA setup
        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        
        # Disable complex NCCL features
        "NCCL_DEBUG": "WARN",
        "NCCL_IB_DISABLE": "1",               # Disable InfiniBand to avoid issues
        "NCCL_P2P_DISABLE": "1",              # Disable P2P
        "NCCL_TIMEOUT": "7200",               # 2 hours timeout
        "TORCH_NCCL_BLOCKING_WAIT": "1",      # Blocking for stability
        
        # Ray simplification
        "RAY_IGNORE_UNHANDLED_ERRORS": "1",
        "RAY_memory_usage_threshold": "0.90",
        
        # VLLM stability
        "VLLM_USE_V1": "1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1", 
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        
        # Random master port to avoid conflicts
        "MASTER_PORT": str(29500 + random.randint(1000, 8000)),
        
        # Threading
        "OMP_NUM_THREADS": "4",
    })
    
    master_port = env["MASTER_PORT"]
    print(f"🔧 Using MASTER_PORT: {master_port}")
    print(f"🔧 InfiniBand DISABLED for maximum stability")
    print(f"🔧 Single VLLM engine with 8-way tensor parallelism")
    print()
    
    # Clean up any leftover Ray processes
    print("🧹 Cleaning up any leftover processes...")
    try:
        subprocess.run(["pkill", "-f", "ray::"], check=False, capture_output=True)
        subprocess.run(["ray", "stop", "--force"], check=False, capture_output=True)
        time.sleep(2)
    except:
        pass
    
    print("🚀 Starting training...")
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