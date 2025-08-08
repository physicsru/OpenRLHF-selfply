import rlcard
from typing import Tuple, Dict, Any, Optional

import textarena as ta


class BlackjackEnv(ta.Env):
    def __init__(self, max_rounds: int = 1):
        super().__init__()
        self.max_rounds = max_rounds
        # Blackjack is a single player game (player vs. dealer).
        # The dealer's logic is part of the rlcard environment itself.
        self.rlcard_env = rlcard.make('blackjack')

    def get_board_str(self):
        state = self.rlcard_env.get_state(player_id=0)
        raw_obs = state['raw_obs']
        player_hand_str = ", ".join(c.get_str() for c in raw_obs['player_hand'])
        dealer_hand_str = ", ".join(c.get_str() for c in raw_obs['dealer_hand'])
        return f"Player Hand: {player_hand_str} | Dealer Hand: {dealer_hand_str}"

    def reset(self, num_players: int = 1, seed: Optional[int] = None):
        if num_players != 1:
            # Internally, we model this as a 2-player game for score-keeping (Player vs. Dealer)
            # but the API towards the LLM is for a single player.
            pass

        # We use TwoPlayerState to track scores between the player (ID 0) and the dealer (ID 1)
        self.state = ta.TwoPlayerState(num_players=2, seed=seed)
        game_state = {"current_round": 0, "player_chips": {0: 0, 1: 0}}
        self.state.reset(game_state=game_state, player_prompt_function=self._prompt)

        self._init_round()

    def _init_round(self):
        self.state.game_state["current_round"] += 1
        if self.state.game_state["current_round"] > self.max_rounds:
            # Determine overall winner based on chips
            if self.state.game_state["player_chips"][0] > self.state.game_state["player_chips"][1]:
                self.state.set_winner(player_id=0, reason=f"Player 0 won with more chips after {self.max_rounds} rounds.")
            elif self.state.game_state["player_chips"][0] < self.state.game_state["player_chips"][1]:
                # In textarena, there's no "dealer" player, so we attribute the win to the other player ID
                self.state.set_winner(player_id=1, reason=f"The Dealer (Player 1) won with more chips after {self.max_rounds} rounds.")
            else:
                self.state.set_draw(reason=f"The game is a draw after {self.max_rounds} rounds.")
            return

        # Reset the rlcard environment for a new game of blackjack
        state, player_id = self.rlcard_env.reset()
        self._update_textarena_state(state, player_id)

    def _prompt(self, player_id: int, game_state: Dict[str, Any]) -> str:
        return (
            f"You are Player {player_id} in a {self.max_rounds}-round game of Blackjack.\n"
            f"Game Rules:\n"
            f"- Your goal is to get a hand value closer to 21 than the dealer, without exceeding it.\n"
            f"- Aces count as 1 or 11, Face Cards (J, Q, K) as 10, and other cards as their rank.\n"
            f"Action Rules:\n"
            f"- '[hit]': Request one more card.\n"
            f"- '[stand]': Keep your current hand and end your turn.\n"
        )

    def step(self, action: str) -> Tuple[bool, Dict[str, Any]]:
        action_str = action.lower().strip().replace('[', '').replace(']', '')
        if action_str == 'hit':
            player_action = 0
        elif action_str == 'stand':
            player_action = 1
        else:
            self.state.set_invalid_move(reason="Action must be one of: '[hit]', '[stand]'.")
            return self.state.step()

        # Step the rlcard environment
        next_state, next_player_id = self.rlcard_env.step(player_action)
        self._update_textarena_state(next_state, next_player_id)

        if self.rlcard_env.is_over():
            payoffs = self.rlcard_env.get_payoffs()
            self.state.game_state["player_chips"][0] += payoffs[0]
            # Payoff for the dealer is tracked as player 1's chips
            self.state.game_state["player_chips"][1] -= payoffs[0]

            raw_obs = self.rlcard_env.get_state(0)['raw_obs']
            player_hand_str = ", ".join(c.get_str() for c in raw_obs['player_hand'])
            dealer_hand_str = ", ".join(c.get_str() for c in raw_obs['dealer_hand'])
            player_score = raw_obs['player_score']
            dealer_score = raw_obs['dealer_score']

            result_message = (f"Round over. Your hand: [{player_hand_str}] (Score: {player_score}). "
                              f"Dealer's hand: [{dealer_hand_str}] (Score: {dealer_score}). "
                              f"You {'win' if payoffs[0] > 0 else 'lose' if payoffs[0] < 0 else 'drew'}. "
                              f"Current chip counts: Player 0: {self.state.game_state['player_chips'][0]}, Dealer: {self.state.game_state['player_chips'][1]}")
            self.state.add_observation(message=result_message, observation_type=ta.ObservationType.GAME_MESSAGE)

            self._init_round()  # Start the next round

        return self.state.step(rotate_player=False)

    def _update_textarena_state(self, rlcard_state: Dict, player_id: int):
        self.state.manually_set_current_player_id(player_id)

        raw_obs = rlcard_state['raw_obs']
        player_hand_str = ", ".join(c.get_str() for c in raw_obs['player_hand'])
        player_score = raw_obs['player_score']
        dealer_card_str = raw_obs['dealer_hand'][0].get_str()
        legal_actions = [f"[{self.rlcard_env.decode_action(a)}]" for a in rlcard_state['legal_actions']]

        observation = (
            f"Your hand: [{player_hand_str}] (Score: {player_score})\n"
            f"Dealer's visible card: [{dealer_card_str}]\n"
            f"Your available actions are: {', '.join(legal_actions)}"
        )

        self.state.add_observation(to_id=player_id, message=observation, observation_type=ta.ObservationType.GAME_BOARD) 