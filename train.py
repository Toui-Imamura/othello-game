import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from game import Othello4
from nn import AlphaNet
from mcts import MCTS
from config import cfg
from cpu import choose_move_minimax


def augment_data(dataset):
    """Apply 8-board symmetries to augment data. dataset: list of (s,p,z) where s is 2x4x4, p is length 16."""
    out = []
    for s, p, z in dataset:
        board_planes = np.array(s)  # shape (2,4,4)
        policy = np.array(p).reshape((4,4))
        for k in range(4):
            # rotate k*90
            rp = np.rot90(policy, k)
            rs = np.rot90(board_planes, k, axes=(1,2))
            out.append((rs.copy(), rp.flatten().copy(), z))
            # reflect horizontally
            rpf = np.fliplr(rp)
            rsf = np.flip(board_planes, axis=2)
            out.append((rsf.copy(), rpf.flatten().copy(), z))
    return out


    """Evaluate net vs CPU deterministically for n_games. Returns (wins_white, wins_black, draws)."""
    device = torch.device('cpu')
    net.eval()
    mcts_eval = MCTS(net, n_simulations=(sims or cfg.simulation_times), c_base=cfg.c_base, c_init=cfg.c_init,
                     dir_epsilon=0.0, dir_alpha=cfg.root_dirichlet_alpha)
    w_b = 0
    w_w = 0
    d = 0
    for i in range(n_games):
        g = Othello4()
        while not g.is_terminal():
            if g.current_player == 1:
                mv = choose_move_minimax(g, 1, depth=6)
            else:
                visits = mcts_eval.search(g)
                if visits.sum() > 0:
                    mv = int(np.argmax(visits))
                else:
                    mv = None
            if mv is None:
                g.current_player = -g.current_player
                continue
            g.apply_move(mv, g.current_player)
        winner = g.winner()
        if winner == 1:
            w_b += 1
        elif winner == -1:
            w_w += 1
        else:
            d += 1
    return w_w, w_b, d


    # 自己対戦関数: AIが自分自身と対戦してトレーニングデータを生成
def self_play_game(net, mcts):
    game = Othello4()
    states = []
    pis = []
    players = []
    moves_count = 0
    while not game.is_terminal():
        visits = mcts.search(game)
        # convert visit counts to policy pi using temperature schedule
        probs = np.zeros_like(visits, dtype=np.float64)
        if visits.sum() > 0:
            # temperature: stochastic for initial moves, then near-deterministic
            if moves_count < cfg.sampling_steps:
                temp = 1.0
            else:
                temp = 0.0
            if temp == 0.0:
                probs[np.argmax(visits)] = 1.0
            else:
                v = visits.astype(np.float64)
                # avoid zero division
                if v.sum() > 0:
                    v = v ** (1.0 / temp)
                    probs = v / v.sum()
                else:
                    probs = v
        else:
            probs = visits
        states.append(game.canonical_input(game.current_player))
        pis.append(probs)
        players.append(game.current_player)
        # sample move
        if probs.sum() == 0:
            move = None
        else:
            move = int(np.random.choice(len(probs), p=probs))
        game.apply_move(move, game.current_player)
        moves_count += 1
    winner = game.winner()
    examples = []
    for s, p, player in zip(states, pis, players):
        z = winner if winner != 0 else 0
        # z from perspective of player
        z = z * player
        examples.append((s, p, z))
    return examples, winner, moves_count

    # トレーニングメインループ: 自己対戦、トレーニング、評価を繰り返す
def train_loop(args):
    from collections import deque
    replay_buffer = deque(maxlen=cfg.capacity)
    device = torch.device('cpu')
    net = AlphaNet().to(device)
    # use configured simulation times and PUCT/dirichlet params
    mcts = MCTS(net, n_simulations=cfg.simulation_times, c_base=cfg.c_base, c_init=cfg.c_init,
                dir_epsilon=cfg.root_exploration_fraction, dir_alpha=cfg.root_dirichlet_alpha)
    # pick initial lr from schedule
    init_lr = cfg.lr_schedule[0]['lr'] if cfg.lr_schedule and 'lr' in cfg.lr_schedule[0] else 1e-3
    optimizer = torch.optim.Adam(net.parameters(), lr=init_lr)

    # prepare log
    import json, time
    log = []
    best_winrate = -1.0
    total_games_played = 0
    for it in range(args.iterations):
        # self-play
        dataset = []
        winners = []
        lengths = []
        for g in range(args.games_per_iter):
            ex, winner, moves = self_play_game(net, mcts)
            # store examples (s,p,z) where p is policy vector from visits
            replay_buffer.extend(ex)
            winners.append(winner)
            lengths.append(moves)
            total_games_played += 1
        # sample minibatches from replay buffer and augment on-the-fly
        dataset = list(replay_buffer)
        random.shuffle(dataset)
        # perform training: take gradient steps proportional to buffer size
        net.train()
        batch_policy_losses = []
        batch_value_losses = []
        steps_per_iter = max(1, len(dataset) // cfg.batch_size)
        for step in range(steps_per_iter):
            batch = random.sample(dataset, min(cfg.batch_size, len(dataset)))
            batch = augment_examples(batch)
            states = np.array([d[0] for d in batch], dtype=np.float32)
            pis = np.array([d[1] for d in batch], dtype=np.float32)
            zs = np.array([d[2] for d in batch], dtype=np.float32)

            xb = torch.tensor(states).to(device)
            ypi = torch.tensor(pis).to(device)
            yz = torch.tensor(zs).to(device)
            logits, vals = net(xb)
            loss_p = - (ypi * torch.log_softmax(logits, dim=-1)).sum(dim=1).mean()
            loss_v = F.mse_loss(vals, yz)
            loss = loss_p + loss_v
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_policy_losses.append(float(loss_p.item()))
            batch_value_losses.append(float(loss_v.item()))

        avg_policy_loss = float(np.mean(batch_policy_losses)) if batch_policy_losses else 0.0
        avg_value_loss = float(np.mean(batch_value_losses)) if batch_value_losses else 0.0
        avg_game_length = float(np.mean(lengths)) if lengths else 0.0
        win_black = sum(1 for w in winners if w==1)
        win_white = sum(1 for w in winners if w==-1)
        draw = sum(1 for w in winners if w==0)

        # append to log
        log_entry = {
            'iteration': it+1,
            'dataset_size': len(dataset),
            'avg_policy_loss': avg_policy_loss,
            'avg_value_loss': avg_value_loss,
            'avg_game_length': avg_game_length,
            'win_black': int(win_black),
            'win_white': int(win_white),
            'draws': int(draw),
            'timestamp': time.time(),
        }
        log.append(log_entry)
        # write log to disk
        with open('practice/training_log.json', 'w') as f:
            json.dump(log, f, indent=2)

        # evaluation vs CPU
        w_w, w_b, d = evaluate_vs_cpu(net, n_games=20, sims=cfg.simulation_times)
        winrate = 0.0
        if (w_w + w_b + d) > 0:
            winrate = 100.0 * float(w_w) / float(w_w + w_b + d)
        log_entry['eval_wins_white'] = int(w_w)
        log_entry['eval_wins_black'] = int(w_b)
        log_entry['eval_draws'] = int(d)
        log_entry['eval_winrate_white_pct'] = winrate

        # save checkpoint and best model
        torch.save(net.state_dict(), 'practice_checkpoint.pt')
        if winrate > best_winrate:
            best_winrate = winrate
            torch.save(net.state_dict(), 'best_practice_checkpoint.pt')
        print(f'Iter {it+1}/{args.iterations} done, dataset size {len(dataset)}, avg_policy_loss={avg_policy_loss:.4f}, avg_value_loss={avg_value_loss:.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--games-per-iter', type=int, default=20)
    args = parser.parse_args()
    train_loop(args)
