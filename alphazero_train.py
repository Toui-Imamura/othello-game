import argparse
import random
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

from game import Othello4
from az_nn import AZNet
from az_mcts import AZ_MCTS
from config import cfg
from cpu import choose_move_minimax


def augment(batch):
    out = []
    for s, p, z in batch:
        board = np.array(s)
        pol = np.array(p).reshape((4,4))
        for k in range(4):
            rs = np.rot90(board, k, axes=(1,2)).copy()
            rp = np.rot90(pol, k).copy()
            out.append((rs, rp.flatten().copy(), z))
            out.append((np.flip(rs, axis=2).copy(), np.fliplr(rp).flatten().copy(), z))
    return out


def self_play(net, mcts, temp_moves=8):
    g = Othello4()
    states, pis, players = [], [], []
    move_count = 0
    while not g.is_terminal():
        visits = mcts.search(g)
        probs = np.zeros_like(visits, dtype=np.float64)
        if visits.sum() > 0:
            if move_count < temp_moves:
                v = visits.astype(np.float64)
                probs = v / (v.sum() + 1e-8)
            else:
                probs[np.argmax(visits)] = 1.0
        states.append(g.canonical_input(g.current_player))
        pis.append(probs)
        players.append(g.current_player)
        if probs.sum() == 0:
            mv = None
        else:
            mv = int(np.random.choice(len(probs), p=probs))
        g.apply_move(mv, g.current_player)
        move_count += 1
    winner = g.winner()
    examples = []
    for s, p, pl in zip(states, pis, players):
        z = winner * pl
        examples.append((s, p, z))
    return examples, winner


def train(args):
    device = torch.device('cpu')
    net = AZNet().to(device)
    mcts = AZ_MCTS(net, n_simulations=50, c_base=cfg.c_base, c_init=cfg.c_init,
                   dir_epsilon=cfg.root_exploration_fraction, dir_alpha=cfg.root_dirichlet_alpha)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    replay = deque(maxlen=cfg.capacity)

    for it in range(args.iterations):
        # self-play
        for gidx in range(args.games_per_iter):
            ex, winner = self_play(net, mcts, temp_moves=cfg.sampling_steps)
            replay.extend(ex)

        # training
        dataset = list(replay)
        if len(dataset) < 16:
            print('not enough data yet')
            continue
        random.shuffle(dataset)
        steps = max(1, len(dataset) // args.batch_size)
        for _ in range(steps):
            batch = random.sample(dataset, min(args.batch_size, len(dataset)))
            batch = augment(batch)
            states = np.array([b[0] for b in batch], dtype=np.float32)
            pis = np.array([b[1] for b in batch], dtype=np.float32)
            zs = np.array([b[2] for b in batch], dtype=np.float32)

            xb = torch.tensor(states).to(device)
            ypi = torch.tensor(pis).to(device)
            yz = torch.tensor(zs).to(device)
            logits, vals = net(xb)
            loss_p = - (ypi * torch.log_softmax(logits, dim=-1)).sum(dim=1).mean()
            loss_v = F.mse_loss(vals, yz)
            loss = loss_p + loss_v
            opt.zero_grad(); loss.backward(); opt.step()

        # evaluation vs CPU
        w_w, w_b, d = evaluate(net, n=10)
        print(f'Iter {it+1}/{args.iterations} replay={len(replay)} eval white={w_w} black={w_b} draw={d}')
        torch.save(net.state_dict(), 'practice/az_checkpoint.pt')


def evaluate(net, n=10):
    mcts_eval = AZ_MCTS(net, n_simulations=50, dir_epsilon=0.0)
    w_w = w_b = d = 0
    for i in range(n):
        g = Othello4()
        while not g.is_terminal():
            if g.current_player == 1:
                mv = choose_move_minimax(g, 1, depth=4)
            else:
                visits = mcts_eval.search(g)
                if visits.sum() > 0:
                    mv = int(np.argmax(visits))
                else:
                    mv = None
            g.apply_move(mv, g.current_player)
        winner = g.winner()
        if winner == 1:
            w_b += 1
        elif winner == -1:
            w_w += 1
        else:
            d += 1
    return w_w, w_b, d


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--games-per-iter', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    train(args)
