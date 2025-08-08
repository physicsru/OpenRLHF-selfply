import os
import torch
from typing import Any, Dict

from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
from gameenv.envs.KuhnPoker.env import KuhnPokerEnv

class AgentInstance(AgentInstanceBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rounds = int(os.getenv("KUHN_MAX_ROUNDS", str(kwargs.get("max_rounds", 10))))
        self.game = KuhnPokerEnv(max_rounds=rounds)
        self.game.reset(num_players=2)

    async def reset(self, states: dict, **kwargs) -> Dict[str, Any]:
        # Allow overriding rounds at reset time if provided
        max_rounds = kwargs.get("max_rounds", None)
        if max_rounds is not None:
            self.game = KuhnPokerEnv(max_rounds=max_rounds)
        self.game.reset(num_players=2)
        initial_observation = self.game.state.get_full_observation(player_id=0)
        return {"observation": initial_observation}

    async def step(self, states: dict, **kwargs) -> Dict[str, Any]:
        action_text = states["action_text"]

        # Current player acts
        self.game.step(action_text)

        # Check if the game is over
        done = self.game.state.is_done()

        # Get the observation for the next player
        next_player_id = self.game.state.current_player_id
        observation = self.game.state.get_full_observation(player_id=next_player_id)

        # Determine rewards and scores from player 0's perspective
        reward_tensor = torch.tensor(0.0)
        if done:
            winner_id = self.game.state.get_winner()
            if winner_id is not None:
                reward_tensor = torch.tensor(1.0) if winner_id == 0 else torch.tensor(-1.0)

        return {
            "rewards": reward_tensor,
            "scores": reward_tensor,
            "environment_feedback": observation,
            "done": done,
            "sampling_params": states.get("sampling_params", None),
            "extra_logs": {},
        }

class AgentExecutor(AgentExecutorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(AgentInstance, *args, **kwargs) 