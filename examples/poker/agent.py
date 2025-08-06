import re
import torch
import torch.nn as nn
from torch.optim import Adam
from examples.poker.game import PokerGame
import numpy as np
import argparse

class ActorCritic(nn.Module):
    def __init__(self, actor_model, critic_model):
        super().__init__()
        self.actor = actor_model
        self.critic = critic_model

    def forward(self, prompt_ids):
        # Actor forward pass for action probabilities
        action_logits = self.actor(prompt_ids).logits
        
        # Critic forward pass for state value
        value = self.critic(prompt_ids).logits
        return action_logits, value

class ReplayBuffer:
    def __init__(self, batch_size):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.vals = []
        self.batch_size = batch_size

    def store(self, state, action, reward, log_prob, val):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.vals.append(val)

    def sample(self):
        n_states = len(self.states)
        batch_start = np.arange(0, n_states, self.batch_size)
        indices = np.arange(n_states, dtype=np.int64)
        np.random.shuffle(indices)
        batches = [indices[i:i+self.batch_size] for i in batch_start]

        return np.array(self.states), \
               np.array(self.actions), \
               np.array(self.rewards), \
               np.array(self.log_probs), \
               np.array(self.vals), \
               batches

    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.vals = []


class SelfPlayAgent:
    def __init__(self, model_func, player_prompts, actor_critic, optimizer, tokenizer):
        self.model_func = model_func
        self.player_prompts = player_prompts
        self.game = PokerGame()
        self.actor_critic = actor_critic
        self.optimizer = optimizer
        self.tokenizer = tokenizer
        self.replay_buffer = ReplayBuffer(batch_size=4) # Small batch size for poker

    def _parse_action(self, text):
        match = re.search(r"\[(Check|Bet|Fold|Call)\]", text, re.IGNORECASE)
        if match:
            return match.group(0)
        return None

    def learn(self):
        states, actions, rewards, old_log_probs, vals, batches = self.replay_buffer.sample()

        # Simplified GAE
        advantages = np.zeros(len(rewards), dtype=np.float32)
        for t in range(len(rewards)-1):
            discount = 1
            a_t = 0
            for k in range(t, len(rewards)-1):
                a_t += discount*(rewards[k] + 0.99*vals[k+1] - vals[k])
                discount *= 0.99*0.95
            advantages[t] = a_t
        
        advantages = torch.tensor(advantages).to(self.actor_critic.actor.device)
        vals = torch.tensor(vals).to(self.actor_critic.actor.device)

        for batch in batches:
            # batch_states needs to be padded to be a tensor
            batch_states = [torch.tensor(s) for s in np.array(states)[batch]]
            batch_states_padded = torch.nn.utils.rnn.pad_sequence(batch_states, batch_first=True, padding_value=self.tokenizer.pad_token_id).to(self.actor_critic.actor.device)

            batch_actions = torch.tensor(actions[batch]).to(self.actor_critic.actor.device)
            batch_log_probs = torch.tensor(old_log_probs[batch]).to(self.actor_critic.actor.device)

            # Get new log_probs and values
            logits, new_values = self.actor_critic(batch_states_padded)
            new_values = torch.squeeze(new_values)
            
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(batch_actions)
            
            # PPO ratio
            prob_ratio = (new_log_probs - batch_log_probs).exp()
            
            # PPO loss
            weighted_probs = advantages[batch] * prob_ratio
            weighted_clipped_probs = torch.clamp(prob_ratio, 1-0.2, 1+0.2)*advantages[batch]
            actor_loss = -torch.min(weighted_probs, weighted_clipped_probs).mean()
            
            returns = advantages[batch] + vals[batch]
            critic_loss = (returns-new_values)**2
            critic_loss = critic_loss.mean()

            total_loss = actor_loss + 0.5*critic_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

        self.replay_buffer.clear()


    def play_game(self):
        obs, player_id = self.game.reset()
        is_over = False
        
        while not is_over:
            prompt = self.player_prompts[player_id]
            context = str(obs)
            model_input = f"{prompt}\n{context}"
            
            state_tensor = self.tokenizer.encode(model_input, return_tensors="pt").to(self.actor_critic.actor.device)
            
            logits, value = self.actor_critic(state_tensor)
            
            dist = torch.distributions.Categorical(logits=logits)
            action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)
            
            # Map action index to action string
            action_map = {0: "[Check]", 1: "[Bet]", 2: "[Call]", 3: "[Fold]"}
            action = action_map[action_idx.item()]
            
            obs, reward, is_over, player_id = self.game.step(action)
            
            self.replay_buffer.store(state_tensor.detach().cpu().numpy().flatten(), action_idx.item(), reward, log_prob.item(), value.item())

            if is_over:
                print("Game Over.")
                break

if __name__ == '__main__':
    # This is a dummy model function for testing.
    # In a real scenario, this would be a call to your LLM.
    def dummy_model(prompt):
        print(f"--- PROMPT ---\n{prompt}\n--------------")
        # Simulate a model that just checks or bets randomly
        if "check" in prompt.lower():
            action = "[Check]"
        else:
            action = "[Bet]"
        print(f"Model action: {action}")
        return action

    player_prompts = {
        0: "You are Player 0. What is your next move?",
        1: "You are Player 1. What is your next move?"
    }

    class DummyModel(nn.Module):
        def __init__(self, output_size):
            super().__init__()
            self.device = "cpu"
            # A simple linear layer for illustration
            self.linear = nn.Linear(1, output_size)

        def forward(self, x):
            # The input x is a dummy hash, so we create a dummy tensor
            dummy_input = torch.randn(1, 1).to(self.device)
            output = self.linear(dummy_input)
            # The model's output needs a 'logits' attribute
            return argparse.Namespace(logits=output)

    actor_model = DummyModel(4).to("cpu") # 4 actions
    critic_model = DummyModel(1).to("cpu") # 1 value
    actor_critic = ActorCritic(actor_model, critic_model)
    optimizer = Adam(actor_critic.parameters(), lr=0.001)

    agent = SelfPlayAgent(dummy_model, player_prompts, actor_critic, optimizer)
    agent.play_game()
    agent.learn() 