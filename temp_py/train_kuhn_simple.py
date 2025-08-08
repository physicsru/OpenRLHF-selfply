#!/usr/bin/env python3
"""
Simple Kuhn Poker Self-Play Training Script with debugging
"""

import argparse
import subprocess
import sys
import os


def main():
    parser = argparse.ArgumentParser(description="Simple Kuhn Poker Self-Play Training")
    
    # Simple parameters
    parser.add_argument("--num_episodes", type=int, default=5, help="Number of episodes (default: 5)")
    parser.add_argument("--max_epochs", type=int, default=2, help="Epochs per episode (default: 2)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    
    args = parser.parse_args()
    
    print(f"🎮 Simple Kuhn Poker Training")
    print(f"Episodes: {args.num_episodes}, Epochs: {args.max_epochs}, Batch: {args.batch_size}")
    print(f"Working directory: {os.getcwd()}")
    
    # Simplified command - much smaller to debug
    cmd = [
        "python", "openrlhf/cli/train_ppo_ray.py",
        "--agent_func_path", "examples/python/agent_kuhn_poker.py",
        "--pretrain", "Qwen/Qwen3-4B",
        "--advantage_estimator", "dr_grpo",
        "--init_kl_coef", "0",
        
        # Minimal GPU allocation 
        "--actor_num_nodes", "1",
        "--actor_num_gpus_per_node", "1",
        "--reward_num_nodes", "1", 
        "--reward_num_gpus_per_node", "1",
        "--vllm_num_engines", "2",
        "--vllm_tensor_parallel_size", "1",
        
        # Small training parameters for debugging
        "--num_episodes", str(args.num_episodes),
        "--max_epochs", str(args.max_epochs),
        "--rollout_batch_size", str(args.batch_size),
        "--micro_rollout_batch_size", "4",
        "--train_batch_size", str(args.batch_size),
        "--micro_train_batch_size", "4",
        "--max_samples", "100",  # Very small for debugging
        
        # Basic model settings
        "--zero_stage", "2",  # Less complex than ZeRO-3
        "--bf16",
        "--grad_accum_dtype", "fp32",
        
        # Small generation 
        "--prompt_max_len", "256",
        "--generate_max_len", "128",
        
        # Learning
        "--actor_learning_rate", "1e-6",
        "--critic_learning_rate", "9e-6",
        
        # Frequent logging for debugging
        "--save_steps", "1",
        "--logging_steps", "1",
        "--use_wandb", "kuhn-debug",
        
        # Self-play
        "--n_samples_per_prompt", "1",
        "--temperature", "1.0",
        "--top_p", "1.0",
    ]
    
    print(f"🚀 Running command:")
    print(" \\\n  ".join(cmd))
    print()
    
    try:
        # Execute with real-time output
        result = subprocess.run(cmd, check=True, text=True)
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