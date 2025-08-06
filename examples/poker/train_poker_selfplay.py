import argparse
import torch
import torch.nn as nn
from torch.optim import Adam
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from examples.poker.agent import SelfPlayAgent, ActorCritic

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", type=str, default="gpt2", help="Path to pretrained model")
    parser.add_argument("--num_epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--num_games_per_epoch", type=int, default=10, help="Number of games to play per epoch for experience gathering")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Actor and Critic Models
    tokenizer = AutoTokenizer.from_pretrained(args.pretrain)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    actor_model = AutoModelForCausalLM.from_pretrained(args.pretrain).to(device)
    critic_model = AutoModelForCausalLM.from_pretrained(args.pretrain).to(device)
    
    # Create a value head for the critic
    config = AutoConfig.from_pretrained(args.pretrain)
    critic_model.lm_head = nn.Linear(config.hidden_size, 1)
    
    actor_critic = ActorCritic(actor_model, critic_model).to(device)
    
    # Optimizer
    optimizer = Adam(actor_critic.parameters(), lr=5e-6)

    player_prompts = {
        0: "You are Player 0. Your goal is to maximize your chips. What is your next move? You can only [Check], [Bet], [Call], or [Fold].",
        1: "You are Player 1. Your goal is to maximize your chips. What is your next move? You can only [Check], [Bet], [Call], or [Fold]."
    }
    
    # The model_func is now a dummy, as the agent uses actor_critic directly
    agent = SelfPlayAgent(lambda x: None, player_prompts, actor_critic, optimizer, tokenizer)

    for epoch in range(args.num_epochs):
        print(f"--- Starting Epoch {epoch+1}/{args.num_epochs} ---")
        
        # Play phase
        for i in range(args.num_games_per_epoch):
            print(f"--- Playing Game {i+1}/{args.num_games_per_epoch} ---")
            agent.play_game()
        
        # Learn phase
        print("--- Learning from experiences ---")
        agent.learn()
        
        print(f"--- Finished Epoch {epoch+1} ---")


if __name__ == "__main__":
    main() 