import math
import numpy as np
import random
from collections import defaultdict
from game import BOARD_SIZE

class MCTS:
    def __init__(self, net, c_puct=1.0, n_simulations=50, device=None):
        self.net = net
        self.c_puct = c_puct
        self.n_simulations = n_simulations
        self.device = device

        # dirichlet noise params
        self.dir_epsilon = 0.25
        self.dir_alpha = 0.3

    class Node:
        def __init__(self, prior):
            self.P = prior
            self.N = 0
            self.W = 0.0
            self.children = {}

        @property
        def Q(self):
            return 0.0 if self.N == 0 else self.W / self.N

    def _predict(self, state, player):
        import torch

        x = state.canonical_input(player)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            logits, value = self.net(x)

        probs = torch.softmax(logits, dim=-1).numpy().squeeze(0)
        return probs, float(value.item())

    def search(self, root_state):
        root = self.Node(0)

        # initialize root with network priors
        probs, _ = self._predict(root_state, root_state.current_player)

        legal = root_state.legal_moves()
        P = np.zeros_like(probs)

        if len(legal) > 0:
            for m in legal:
                P[m] = probs[m]

            # normalize
            s = P.sum()
            if s > 0:
                P = P / s

        # add dirichlet noise to root priors (AlphaZero)
        if len(legal) > 0:
            legal_indices = [m for m in legal]

            d = np.random.dirichlet([self.dir_alpha] * len(legal_indices))

            noise = np.zeros_like(P)

            for idx, m in enumerate(legal_indices):
                noise[m] = d[idx]

            P = (1 - self.dir_epsilon) * P + self.dir_epsilon * noise

            # renormalize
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
                # select
                if not node.children:
                    break

                # compute sum of child visits for U formula
                sum_N = sum([c.N for c in node.children.values()])

                best_score = -1e9
                best_move = None

                for m, child in node.children.items():
                    u = (
                        child.Q
                        + self.c_puct
                        * child.P
                        * math.sqrt(sum_N + 1e-8)
                        / (1 + child.N)
                    )

                    if u > best_score:
                        best_score = u
                        best_move = m

                path.append((node, best_move))

                state.apply_move(best_move, state.current_player)

                if state.is_terminal():
                    break

                node = node.children[best_move]

            # evaluate leaf
            if state.is_terminal():
                v = state.winner()

            else:
                probs, v = self._predict(state, state.current_player)

                legal = state.legal_moves()

                P = np.zeros_like(probs)

                if len(legal) > 0:
                    for m in legal:
                        P[m] = probs[m]

                    s = P.sum()

                    if s > 0:
                        P = P / s

                for m in range(len(P)):
                    if P[m] > 0 and m not in node.children:
                        node.children[m] = self.Node(P[m])

            # backup
            # v is from viewpoint of the player to move at leaf
            for (parent, move) in reversed(path):
                child = parent.children[move]

                child.N += 1
                child.W += v

                v = -v

        # return raw visit counts
        visits = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)

        for m, child in root.children.items():
            visits[m] = child.N

        return visits
