import argparse
import numpy as np
import torch

from game import Othello4
from nn import AlphaNet, load_model
from mcts import MCTS

def human_vs_ai(model_path=None):
    if model_path:
        net = load_model(model_path)
    else:
        net = AlphaNet()
    mcts = MCTS(net, n_simulations=50)
    game = Othello4()
    while not game.is_terminal():
        print(game.render())
        if game.current_player == 1:
            moves = game.legal_moves()
            print('Your moves:', moves)
            mv = input('move index or pass: ')
            if mv.strip() == '':
                move = None
            else:
                move = int(mv)
            game.apply_move(move, 1)
        else:
            visits = mcts.search(game)
            if visits.sum() == 0:
                move = None
            else:
                probs = visits / visits.sum()
                move = int(np.random.choice(len(probs), p=probs))
            print('AI plays', move)
            game.apply_move(move, -1)
    print(game.render())
    w = game.winner()
    print('Winner:', w)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model')
    args = parser.parse_args()
    human_vs_ai(args.model)
