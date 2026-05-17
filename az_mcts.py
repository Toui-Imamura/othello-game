import math
import numpy as np
from collections import defaultdict
from game import BOARD_SIZE


class AZ_MCTS:
    class Node:
        def __init__(self, prior=0.0):
            self.P = prior
            self.N = 0
            self.W = 0.0
            self.children = {}

        @property
        def Q(self):
            return 0.0 if self.N == 0 else self.W / self.N

    def __init__(self, net, n_simulations=100, c_puct=1.0, c_base=19652.0, c_init=1.25,
                 dir_epsilon=0.25, dir_alpha=0.3):
        self.net = net
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.c_base = c_base
        self.c_init = c_init
        self.dir_epsilon = dir_epsilon
        self.dir_alpha = dir_alpha

    def _predict(self, state, player):
        import torch
        x = state.canonical_input(player)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.net(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze(0)
        return probs, float(value.item())

    def search(self, root_state):
        root = self.Node(0.0)
        probs, _ = self._predict(root_state, root_state.current_player)
        legal = root_state.legal_moves()
        P = np.zeros_like(probs)
        if legal:
            for m in legal:
                P[m] = probs[m]
            s = P.sum()
            if s > 0:
                P = P / s
        # dirichlet noise at root
        if legal:
            d = np.random.dirichlet([self.dir_alpha] * len(legal))
            noise = np.zeros_like(P)
            for idx, m in enumerate(legal):
                noise[m] = d[idx]
            P = (1 - self.dir_epsilon) * P + self.dir_epsilon * noise
            s = P.sum()
            if s > 0:
                P = P / s

        for m in range(len(P)):
            if P[m] > 0:
                root.children[m] = self.Node(P[m])

        for _ in range(self.n_simulations):
            state = root_state.copy()
            node = root
            path = []
            while True:
                if not node.children:
                    break
                sum_N = sum([c.N for c in node.children.values()])
                best_score = -1e9
                best_move = None
                for m, child in node.children.items():
                    pb_c = math.log((sum_N + self.c_base + 1) / self.c_base) + self.c_init
                    u = child.Q + pb_c * child.P * math.sqrt(sum_N + 1e-8) / (1 + child.N)
                    if u > best_score:
                        best_score = u; best_move = m
                path.append((node, best_move))
                legal_now = state.legal_moves()
                if best_move not in legal_now:
                    if legal_now:
                        # fallback to best legal child by prior or first legal
                        fallback = None; max_prior = -1.0
                        for m in legal_now:
                            if m in node.children and node.children[m].P > max_prior:
                                max_prior = node.children[m].P; fallback = m
                        if fallback is None:
                            fallback = legal_now[0]
                        best_move = fallback
                    else:
                        best_move = None
                state.apply_move(best_move, state.current_player)
                if state.is_terminal():
                    break
                node = node.children.get(best_move, node)

            # evaluate leaf
            if state.is_terminal():
                v = state.winner()
            else:
                probs, v = self._predict(state, state.current_player)
                legal = state.legal_moves()
                P2 = np.zeros_like(probs)
                if legal:
                    for m in legal:
                        P2[m] = probs[m]
                    s = P2.sum()
                    if s > 0:
                        P2 = P2 / s
                for m in range(len(P2)):
                    if P2[m] > 0 and m not in node.children:
                        node.children[m] = self.Node(P2[m])

            # backup
            for (parent, move) in reversed(path):
                child = parent.children[move]
                child.N += 1
                child.W += v
                v = -v

        visits = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
        for m, child in root.children.items():
            visits[m] = child.N
        return visits
