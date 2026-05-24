from copy import deepcopy

    # CPUプレイヤー関数: ミニマックスとアルファベータ枝刈りでベストムーブを探索
def choose_move_minimax(game, player, depth=2):
    # Negamax with alpha-beta pruning. Returns best move index or None for pass.
    BOARD_SIZE = 8

    def eval_board(g, pl):
        # simple evaluation: difference in discs (from pl's perspective)
        return int((g.board == pl).sum() - (g.board == -pl).sum())

    # ネガマックス関数: 評価関数を反転することで双方のプレイヤーに対応
    def negamax(g, pl, d, alpha, beta):
        if g.is_terminal() or d == 0:
            return eval_board(g, pl)
        moves = g.legal_moves(pl)
        if not moves:
            # pass
            val = -negamax(g, -pl, d-1, -beta, -alpha)
            return val
        best = -10**9
        for m in moves:
            ng = g.copy()
            ng.apply_move(m, pl)
            v = -negamax(ng, -pl, d-1, -beta, -alpha)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    legal = game.legal_moves(player)
    if not legal:
        return None
    best_move = None
    best_val = -10**9
    alpha = -10**9
    beta = 10**9
    for m in legal:
        ng = game.copy()
        ng.apply_move(m, player)
        v = -negamax(ng, -player, depth-1, -beta, -alpha)
        if v > best_val:
            best_val = v
            best_move = m
        if best_val > alpha:
            alpha = best_val
    return best_move
