set -x

# Self-play training for Poker

python3 -m examples.poker.train_poker_selfplay \
    --pretrain Qwen/Qwen1.5-4B \
    --num_epochs 100 \
    --num_games_per_epoch 20 