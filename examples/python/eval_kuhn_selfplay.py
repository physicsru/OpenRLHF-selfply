import argparse
import random

from gameenv.envs.KuhnPoker.env import KuhnPokerEnv
from gameenv.agents.basic_agents import HumanAgent, OpenAIAgent, OpenRouterAgent, GeminiAgent, HFLocalAgent, CerebrasAgent, AWSBedrockAgent, AnthropicAgent

# Simple random baseline agent for Kuhn Poker actions
class RandomAgent:
    def __call__(self, observation: str) -> str:
        # Prefer legal actions if present in observation
        legal = []
        for a in ["check", "bet", "call", "fold"]:
            token = f"[{a}]"
            if token in observation:
                legal.append(token)
        if not legal:
            legal = ["[check]", "[bet]"]
        return random.choice(legal)


def play_match(agent0, agent1, rounds=10, verbose=False):
    env = KuhnPokerEnv(max_rounds=rounds)
    env.reset(num_players=2)
    while True:
        pid, obs = env.get_observation()
        obs_text = "\n".join([f"{t}: {m}" for (_, m, t) in obs])
        if pid == 0:
            action = agent0(obs_text)
        else:
            action = agent1(obs_text)
        done, _ = env.step(action)
        if verbose:
            print(f"P{pid} -> {action}")
        if done:
            winner = env.state.get_winner()
            return winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Examples:
    # agent0 = HFLocalAgent(model_name="/groups/gcb50389/ru.wang/model_path/qwen3-4b", device="auto")
    # agent1 = RandomAgent()
    agent0 = RandomAgent()
    agent1 = RandomAgent()

    wins = {0: 0, 1: 0, -1: 0}
    for _ in range(args.games):
        w = play_match(agent0, agent1, rounds=args.rounds, verbose=args.verbose)
        wins[w if w is not None else -1] += 1

    print("Results:", wins)


if __name__ == "__main__":
    main() 