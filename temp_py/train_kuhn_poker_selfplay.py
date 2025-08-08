#!/usr/bin/env python3
"""
Extended Kuhn Poker Self-Play Training Script
Controls the number of games and training iterations for the model.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_training(
    num_games=1000,
    num_episodes=10,
    max_epochs=5,
    rollout_batch_size=128,
    train_batch_size=128,
    actor_learning_rate=1e-6,
    save_steps=50,
    logging_steps=10,
    **kwargs
):
    """
    Run Kuhn Poker self-play training with specified parameters.
    
    Args:
        num_games: Number of self-play games to simulate per episode
        num_episodes: Number of training episodes (major iterations)
        max_epochs: Number of training epochs per episode
        rollout_batch_size: Batch size for experience collection
        train_batch_size: Batch size for model training
        actor_learning_rate: Learning rate for the actor model
        save_steps: Save model every N steps
        logging_steps: Log metrics every N steps
    """
    
    # Build the command
    cmd = [
        "python", "openrlhf/cli/train_ppo_ray.py",
        "--agent_func_path", "examples/python/agent_kuhn_poker.py",
        "--pretrain", "Qwen/Qwen3-4B",
        "--advantage_estimator", "dr_grpo",
        "--init_kl_coef", "0",
        
        # GPU allocation
        "--actor_num_nodes", "1",
        "--actor_num_gpus_per_node", "2",
        "--reward_num_nodes", "1", 
        "--reward_num_gpus_per_node", "2",
        "--vllm_num_engines", "4",
        "--vllm_tensor_parallel_size", "1",
        
        # Training parameters
        "--num_episodes", str(num_episodes),
        "--max_epochs", str(max_epochs),
        "--rollout_batch_size", str(rollout_batch_size),
        "--micro_rollout_batch_size", "8",
        "--train_batch_size", str(train_batch_size),
        "--micro_train_batch_size", "8",
        "--max_samples", str(num_games * num_episodes),  # Total games across all episodes
        
        # Model configuration
        "--zero_stage", "3",
        "--zpg", "8", 
        "--bf16",
        "--grad_accum_dtype", "fp32",
        
        # Generation parameters
        "--prompt_max_len", "512",
        "--generate_max_len", "512",
        
        # Learning parameters
        "--actor_learning_rate", str(actor_learning_rate),
        "--critic_learning_rate", str(actor_learning_rate * 9),  # Standard 9x ratio
        
        # Logging and saving
        "--save_steps", str(save_steps),
        "--logging_steps", str(logging_steps),
        "--use_wandb", "Kuhn-Poker-Self-Play-Extended",
        
        # Self-play specific
        "--n_samples_per_prompt", "1",  # One response per game state
        "--temperature", "0.8",  # Some randomness for exploration
        "--top_p", "0.9",
    ]
    
    # Add any additional keyword arguments
    for key, value in kwargs.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"🎮 Starting Kuhn Poker Self-Play Training")
    print(f"📊 Configuration:")
    print(f"   • Games per episode: {num_games}")
    print(f"   • Training episodes: {num_episodes}")
    print(f"   • Epochs per episode: {max_epochs}")
    print(f"   • Total games: {num_games * num_episodes}")
    print(f"   • Rollout batch size: {rollout_batch_size}")
    print(f"   • Train batch size: {train_batch_size}")
    print(f"   • Actor learning rate: {actor_learning_rate}")
    print(f"\n🚀 Command: {' '.join(cmd)}\n")
    
    # Execute the training
    try:
        result = subprocess.run(cmd, check=True)
        print("✅ Training completed successfully!")
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return 1


def main():
    parser = argparse.ArgumentParser(description="Kuhn Poker Self-Play Training")
    
    # Core training parameters
    parser.add_argument("--num_games", type=int, default=500,
                       help="Number of self-play games per episode (default: 500)")
    parser.add_argument("--num_episodes", type=int, default=20,
                       help="Number of training episodes (default: 20)")
    parser.add_argument("--max_epochs", type=int, default=3,
                       help="Training epochs per episode (default: 3)")
    
    # Batch sizes
    parser.add_argument("--rollout_batch_size", type=int, default=64,
                       help="Batch size for experience collection (default: 64)")
    parser.add_argument("--train_batch_size", type=int, default=64,
                       help="Batch size for training (default: 64)")
    
    # Learning rate
    parser.add_argument("--actor_learning_rate", type=float, default=5e-7,
                       help="Learning rate for actor model (default: 5e-7)")
    
    # Logging and saving
    parser.add_argument("--save_steps", type=int, default=10,
                       help="Save model every N steps (default: 10)")
    parser.add_argument("--logging_steps", type=int, default=5,
                       help="Log metrics every N steps (default: 5)")
    
    # Additional options
    parser.add_argument("--save_path", type=str, default="./ckpt/kuhn_poker_selfplay",
                       help="Directory to save checkpoints")
    parser.add_argument("--wandb_project", type=str, default="kuhn-poker-selfplay",
                       help="W&B project name")
    
    args = parser.parse_args()
    
    # Run training
    return run_training(
        num_games=args.num_games,
        num_episodes=args.num_episodes,
        max_epochs=args.max_epochs,
        rollout_batch_size=args.rollout_batch_size,
        train_batch_size=args.train_batch_size,
        actor_learning_rate=args.actor_learning_rate,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_path=args.save_path,
        wandb_project=args.wandb_project,
    )


if __name__ == "__main__":
    sys.exit(main())