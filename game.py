import numpy as np
from copy import deepcopy
import random

BOARD_SIZE = 8

dirs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

class Othello4:
    """Othello game class (8x8).
    Keeps board state using 1 for black, -1 for white, and 0 for empty.
    """
    def __init__(self):
        self.first_player = 1
        self.reset()

    def reset(self):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        # initialize center 4 for 8x8: positions (3,3),(3,4),(4,3),(4,4)
        self.board[3,3] = -1
        self.board[3,4] = 1
        self.board[4,3] = 1
        self.board[4,4] = -1
        self.current_player = self.first_player
        self.first_player *= -1
        

    def in_bounds(self, r,c):
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def legal_moves(self, player=None):
        if player is None:
            player = self.current_player
        moves = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self.board[r,c] != 0:
                    continue
                if self._would_flip(r,c,player):
                    moves.append(r*BOARD_SIZE + c)
        return moves

    def _would_flip(self, r,c,player):
        for dr,dc in dirs:
            rr,cc = r+dr, c+dc
            found_opponent = False
            while self.in_bounds(rr,cc) and self.board[rr,cc] == -player:
                found_opponent = True
                rr += dr; cc += dc
            if found_opponent and self.in_bounds(rr,cc) and self.board[rr,cc] == player:
                return True
        return False

    def apply_move(self, move, player=None):
        # move: flattened index 0..(BOARD_SIZE*BOARD_SIZE-1), or None to pass
        if player is None:
            player = self.current_player
        if move is None:
            self.current_player = -player
            return
        r = move // BOARD_SIZE
        c = move % BOARD_SIZE
        if not self._would_flip(r,c,player):
            raise ValueError('Illegal move')
        self.board[r,c] = player
        # flip
        for dr,dc in dirs:
            rr,cc = r+dr, c+dc
            to_flip = []
            while self.in_bounds(rr,cc) and self.board[rr,cc] == -player:
                to_flip.append((rr,cc))
                rr += dr; cc += dc
            if to_flip and self.in_bounds(rr,cc) and self.board[rr,cc] == player:
                for (fr,fc) in to_flip:
                    self.board[fr,fc] = player
        self.current_player = -player

    def is_terminal(self):
        if len(self.legal_moves(1))>0 or len(self.legal_moves(-1))>0:
            return False
        return True

    def score(self):
        s = int(self.board.sum())
        return s

    def winner(self):
        s = self.score()
        if s>0:
            return 1
        elif s<0:
            return -1
        else:
            return 0

    def canonical_input(self, player):
        """Return 2x8x8 tensor for neural network input: [player pieces, opponent pieces].
        The tensor is from `player`'s perspective (player's pieces == 1).
        """
        p_board = (self.board == player).astype(np.float32)
        o_board = (self.board == -player).astype(np.float32)
        return np.stack([p_board, o_board], axis=0)

    def copy(self):
        """Deep copy the game state."""
        g = Othello4()
        g.board = self.board.copy()
        g.current_player = self.current_player
        return g

    def render(self):
        s = ''
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                v = self.board[r,c]
                if v==1: s += 'X '
                elif v==-1: s += 'O '
                else: s += '. '
            s += '\n'
        return s
