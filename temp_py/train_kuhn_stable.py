#!/usr/bin/env python3
"""
Stable Kuhn Poker Self-Play Training - Fixes NCCL timeout issues
"""

import argparse
import subprocess
import sys
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Stable Kuhn Poker Self-Play Training")
    
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--max_epochs", type=int, default=2, help="Epochs per episode")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--single_gpu", action="store_true", help="Use single GPU mode")
    
    args = parser.parse_args()
    
    print(f"🎮 Stable Kuhn Poker Training")
    print(f"Episodes: {args.num_episodes}, Epochs: {args.max_epochs}, Batch: {args.batch_size}")
    print(f"Single GPU mode: {args.single_gpu}")
    
    # Base command
    cmd = [
        "python", "openrlhf/cli/train_ppo_ray.py",
        "--agent_func_path", "examples/python/agent_kuhn_poker.py",
        "--pretrain", "Qwen/Qwen3-4B",
        "--advantage_estimator", "dr_grpo",
        "--init_kl_coef", "0",
        
        # Training parameters
        "--num_episodes", str(args.num_episodes),
        "--max_epochs", str(args.max_epochs),
        "--rollout_batch_size", str(args.batch_size),
        "--micro_rollout_batch_size", "8",
        "--train_batch_size", str(args.batch_size),
        "--micro_train_batch_size", "8", 
        "--max_samples", str(args.num_episodes * 100),  # 100 games per episode
        
        # Stable model configuration (avoid ZeRO-3)
        "--zero_stage", "2",  # ZeRO-2 is more stable
        "--bf16",
        "--grad_accum_dtype", "fp32",
        
        # Conservative generation settings
        "--prompt_max_len", "256",
        "--generate_max_len", "128",
        
        # Learning parameters
        "--actor_learning_rate", "5e-7",
        "--critic_learning_rate", "4.5e-6",
        
        # Frequent saves for debugging
        "--save_steps", "2", 
        "--logging_steps", "1",
        "--use_wandb", "kuhn-stable",
        
        # Self-play settings
        "--n_samples_per_prompt", "1",
        "--temperature", "0.9",
        "--top_p", "0.95",
    ]
    
    if args.single_gpu:
        # All 8 GPUs but no cross-GPU communication (most stable)
        cmd.extend([
            "--actor_num_nodes", "1",
            "--actor_num_gpus_per_node", "8",
            "--reward_num_nodes", "1",
            "--reward_num_gpus_per_node", "8",
            "--vllm_num_engines", "8",
            "--vllm_tensor_parallel_size", "1",
            "--colocate_all_models",  # Same GPU assignment but no communication
            "--zero_stage", "1",      # No parameter sharding across GPUs
        ])
        print("🔧 Using ALL 8 GPUs with NO CROSS-GPU COMMUNICATION (most stable)")
    else:
        # All 8 GPUs with fewer VLLM engines to avoid port conflicts
        cmd.extend([
            "--actor_num_nodes", "1",
            "--actor_num_gpus_per_node", "8",
            "--reward_num_nodes", "1",
            "--reward_num_gpus_per_node", "8",
            "--vllm_num_engines", "4",              # Reduce from 8 to 4
            "--vllm_tensor_parallel_size", "2",     # Use 2-way tensor parallel 
            "--colocate_all_models",  # Reduce memory movement
        ])
        print("🔧 Using ALL 8 GPUs with optimized communication")
    
    print(f"🚀 Command: {' '.join(cmd[:10])} ... (truncated)")
    print()
    
    # Set environment variables for 8-GPU stability
    env = os.environ.copy()
    
    if args.single_gpu:
        # Disable NCCL completely for ZeRO-1 mode
        env.update({
            "NCCL_DEBUG": "WARN", 
            "NCCL_IB_DISABLE": "1",
            "NCCL_P2P_DISABLE": "1",
            "TORCH_NCCL_BLOCKING_WAIT": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "0",
            "RAY_IGNORE_UNHANDLED_ERRORS": "1",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",  # All 8 GPUs visible
        })
        print("🔧 Environment: NCCL communication DISABLED for stability")
    else:
        # Optimized NCCL for 8-GPU communication
        env.update({
            "NCCL_DEBUG": "INFO",
            "NCCL_IB_DISABLE": "0",        # Enable InfiniBand if stable
            "NCCL_IB_TIMEOUT": "22",       # IB timeout
            "NCCL_IB_RETRY_CNT": "7",      # IB retries  
            "NCCL_TIMEOUT": "3600",        # 60 minutes for large operations
            "NCCL_TREE_THRESHOLD": "0",    # Ring algorithm for 8 GPUs
            "TORCH_NCCL_BLOCKING_WAIT": "0", # Allow async for performance
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",  # All 8 GPUs
            
            # Fix VLLM port conflicts - use wider port ranges
            "MASTER_PORT": str(29500 + random.randint(1000, 9000)),  # Random port in safe range
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",               # Force spawn method
            "RAY_DEDUP_LOGS": "0",                                  # Help debug port issues
        })
        print("🔧 Environment: NCCL optimized for 8-GPU InfiniBand communication")
    
    # Common settings
    env.update({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "OMP_NUM_THREADS": "4",  # More threads for 8 GPUs
        "RAY_memory_usage_threshold": "0.92",  # More conservative for 8 GPUs
        "VLLM_USE_V1": "1",
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",  # Allow pickle serialization
        "RAY_ADDRESS": "",  # Force local Ray instance
    })
    
    print(f"🔧 Using MASTER_PORT: {env.get('MASTER_PORT', 'default')}")
    print(f"🔧 VLLM Configuration: 4 engines × 2-way tensor parallel = 8 GPUs total")
    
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