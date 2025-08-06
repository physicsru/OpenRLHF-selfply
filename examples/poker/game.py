from gameenv.envs.KuhnPoker.env import KuhnPokerEnv
from gameenv.core import  Observation

class PokerGame:
    def __init__(self, num_players=2):
        self.env = KuhnPokerEnv()
        self.num_players = num_players
        self.env.reset(num_players=self.num_players)
        
    def reset(self):
        self.env.reset(num_players=self.num_players)
        player_id = self.env.state.current_player_id
        obs =self.env.state.get_observation(player_id)
        return obs, player_id

    def step(self, action):
        is_over, _ = self.env.step(action)
        
        player_id = self.env.state.current_player_id
        obs = self.env.state.get_observation(player_id)
        reward = self.env.state.rewards[player_id] if player_id in self.env.state.rewards else 0
        
        return obs, reward, is_over, player_id

    def get_player_id(self):
        return self.env.state.current_player_id

    def is_over(self):
        return self.env.state.game_over
    
    def get_infoset(self, player_id):
        #This needs to be implemented based on how infoset is constructed in your env
        pass 