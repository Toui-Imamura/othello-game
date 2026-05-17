# 4x4 Othello AlphaZero-style Trainer

This folder contains a minimal AlphaZero-style implementation for 4x4 Othello.

Files:
- `game.py`: 4x4 Othello game logic and state representation.
- `nn.py`: small PyTorch network producing policy and value.
- `mcts.py`: Monte-Carlo Tree Search using the network for priors and leaf evaluation.
- `train.py`: self-play + training loop to improve the network.
- `server.py`: small Flask app to play vs the trained model in a browser or via CLI.
- `play.py`: CLI to play against the AI.

Install dependencies:

```bash
pip install -r requirements.txt
```

Quick start (train a little):

```bash
python3 train.py --iterations 10 --games-per-iter 20
```

Run server:

```bash
python3 server.py
```
