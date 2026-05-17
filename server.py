from flask import Flask, request, jsonify, send_file, Response
import time
import os
import numpy as np
import torch

# ensure imports like `from game import ...` resolve when running from repo root
import sys
sys.path.insert(0, os.path.dirname(__file__))

from game import Othello4
from nn import AlphaNet, load_model
from mcts import MCTS
import io
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cpu import choose_move_minimax
import threading
from threading import Lock

app = Flask(__name__)
net = None
mcts = None
auto_playing = False
auto_lock = Lock()
auto_target = 0
auto_done = 0

# path for checkpoint
CHECKPOINT_PATH = 'practice_checkpoint.pt'

@app.route('/')
def index():
    return send_file('index.html')


def try_autoload():
    global net, mcts
    if os.path.exists(CHECKPOINT_PATH):
        try:
            net = load_model(CHECKPOINT_PATH)
            mcts = MCTS(net, n_simulations=50)
            print('Auto-loaded model from', CHECKPOINT_PATH)
        except Exception as e:
            print('Auto-load failed:', e)


@app.route('/training_plot.png')
def training_plot():
    logpath = 'practice/training_log.json'
    if not os.path.exists(logpath):
        return jsonify({'error': 'no log'}), 404
    with open(logpath, 'r') as f:
        data = json.load(f)
    iters = [d['iteration'] for d in data]
    policy = [d['avg_policy_loss'] for d in data]
    value = [d['avg_value_loss'] for d in data]
    win_b = [d['win_black'] for d in data]
    win_w = [d['win_white'] for d in data]

    # also plot match history if available
    match_log_path = 'practice/match_log.json'
    match_iters = []
    match_winners = []
    if os.path.exists(match_log_path):
        try:
            with open(match_log_path, 'r') as f:
                matches = json.load(f)
            match_iters = list(range(1, len(matches)+1))
            match_winners = [m.get('winner', 0) for m in matches]
        except Exception:
            match_iters = []
            match_winners = []

    fig, ax = plt.subplots(3,1, figsize=(6,8))
    ax[0].plot(iters, policy, label='policy loss')
    ax[0].plot(iters, value, label='value loss')
    ax[0].legend()
    ax[0].set_xlabel('iteration')
    ax[0].set_ylabel('loss')

    ax[1].plot(iters, win_b, label='black wins')
    ax[1].plot(iters, win_w, label='white wins')
    ax[1].legend()
    ax[1].set_xlabel('iteration')
    ax[1].set_ylabel('wins')

    if match_iters:
        # cumulative wins over matches
        cum_b = []
        cum_w = []
        bsum = 0
        wsum = 0
        for v in match_winners:
            if v == 1:
                bsum += 1
            elif v == -1:
                wsum += 1
            cum_b.append(bsum)
            cum_w.append(wsum)
        ax[2].plot(match_iters, cum_b, label='black (CPU) cumulative wins')
        ax[2].plot(match_iters, cum_w, label='white (AZ) cumulative wins')
        ax[2].legend()
        ax[2].set_xlabel('match')
        ax[2].set_ylabel('cumulative wins')
    else:
        ax[2].text(0.5, 0.5, 'no matches yet', horizontalalignment='center', verticalalignment='center')

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype='image/png')


@app.route('/events')
def events():
    """Server-Sent Events endpoint that streams training and match log updates in real-time."""
    def gen():
        last_tlog_mtime = 0
        last_match_mtime = 0
        while True:
            payload = {}
            updated = False
            tpath = 'practice/training_log.json'
            mpath = 'practice/match_log.json'
            try:
                if os.path.exists(tpath):
                    mt = os.path.getmtime(tpath)
                    if mt != last_tlog_mtime:
                        last_tlog_mtime = mt
                        with open(tpath, 'r') as f:
                            payload['training'] = json.load(f)
                        updated = True
            except Exception:
                pass
            try:
                if os.path.exists(mpath):
                    mm = os.path.getmtime(mpath)
                    if mm != last_match_mtime:
                        last_match_mtime = mm
                        with open(mpath, 'r') as f:
                            matches_data = json.load(f)
                        payload['matches'] = matches_data
                        payload['match_count'] = len(matches_data)
                        # include auto-play progress if active
                        try:
                            payload['auto_status'] = {'running': auto_playing, 'target': auto_target, 'done': auto_done}
                        except Exception:
                            payload['auto_status'] = {'running': False, 'target': 0, 'done': 0}
                        updated = True
            except Exception:
                pass

            if updated:
                yield 'data: ' + json.dumps(payload) + '\n\n'
            time.sleep(1)
    return Response(gen(), mimetype='text/event-stream')

@app.route('/load', methods=['POST'])
def load():
    global net, mcts
    data = request.json or {}
    path = data.get('path', 'practice_checkpoint.pt')
    try:
        net = load_model(path)
        mcts = MCTS(net, n_simulations=50)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 400


@app.route('/reset_model', methods=['POST'])
def reset_model():
    """Reset model weights and delete checkpoint to reset learning."""
    global net, mcts
    try:
        # create fresh network with random weights
        net = AlphaNet()
        mcts = MCTS(net, n_simulations=50)
        # remove checkpoint file if exists
        if os.path.exists(CHECKPOINT_PATH):
            os.remove(CHECKPOINT_PATH)
        # reset match log
        match_log_path = 'practice/match_log.json'
        if os.path.exists(match_log_path):
            try:
                # overwrite with empty list so SSE clients see the change
                with open(match_log_path, 'w') as f:
                    json.dump([], f)
            except Exception:
                pass
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e)}), 500

@app.route('/ai_move', methods=['POST'])
def ai_move():
    global net, mcts
    if net is None:
        return jsonify({'error': 'model not loaded'}), 400
    data = request.json
    board = np.array(data['board'])
    player = int(data['player'])
    g = Othello4()
    g.board = board.copy()
    g.current_player = player
    visits = mcts.search(g)
    if visits.sum() > 0:
        probs = visits / visits.sum()
        # deterministic inference: choose move with highest visit count (argmax of probs)
        move = int(np.argmax(probs))
    else:
        move = None
        probs = visits
    return jsonify({'move': move, 'pi': probs.tolist(), 'visits': visits.tolist()})


@app.route('/play_ai_game', methods=['POST'])
def play_ai_game():
    """Run a full AI-vs-AI game on server and return history."""
    global net, mcts
    if net is None:
        return jsonify({'error': 'model not loaded'}), 400
    g = Othello4()
    history = []
    while not g.is_terminal():
        visits = mcts.search(g)
        if visits.sum() > 0:
            probs = visits / visits.sum()
            move = int(np.argmax(probs))
        else:
            move = None
        history.append({'player': g.current_player, 'move': move, 'board': g.board.tolist()})
        g.apply_move(move, g.current_player)
    winner = g.winner()
    b,w = (g.board==1).sum(), (g.board==-1).sum()
    return jsonify({'history': history, 'final_board': g.board.tolist(), 'winner': winner, 'score': {'black': int(b), 'white': int(w)}})


@app.route('/play_vs_cpu', methods=['POST'])
def play_vs_cpu():
    """Run a game where black (1) is a depth-6 CPU and white (-1) is AlphaZero net."""
    global net, mcts
    if net is None:
        # allow running with randomly initialized model if no checkpoint loaded
        net = AlphaNet()
        mcts = MCTS(net, n_simulations=50)
    g = Othello4()
    history = []
    while not g.is_terminal():
        player = g.current_player
        if player == 1:
            # black: CPU minimax
            move = choose_move_minimax(g, player, depth=6)
        else:
            visits = mcts.search(g)
            if visits.sum() > 0:
                probs = visits / visits.sum()
                move = int(np.argmax(probs))
            else:
                move = None
        # if a player has no legal moves, skip recording a pass and switch player
        if move is None:
            g.current_player = -player
            continue
        # include visits and normalized pi for visualization (only for AZ moves)
        history.append({'player': player, 'move': move, 'board': g.board.tolist(), 'visits': None if player==1 else visits.tolist(), 'pi': None if player==1 else (visits / visits.sum()).tolist() if visits.sum()>0 else None})
        g.apply_move(move, player)
    winner = g.winner()
    b,w = int((g.board==1).sum()), int((g.board==-1).sum())
    # append match result to match_log
    match_log_path = 'practice/match_log.json'
    entry = {'winner': int(winner), 'score': {'black': int(b), 'white': int(w)}, 'timestamp': time.time()}
    try:
        if os.path.exists(match_log_path):
            with open(match_log_path, 'r') as f:
                matches = json.load(f)
        else:
            matches = []
    except Exception:
        matches = []
    # assign a match number relative to the current log (resets when log is cleared)
    entry['match_number'] = len(matches) + 1
    matches.append(entry)
    try:
        with open(match_log_path, 'w') as f:
            json.dump(matches, f, indent=2)
    except Exception:
        pass

    return jsonify({'history': history, 'final_board': g.board.tolist(), 'winner': winner, 'score': {'black': b, 'white': w}})


def run_one_match_and_append():
    """Run a single CPU vs AZ match and append minimal result to match_log.json"""
    global net, mcts
    if net is None:
        net = AlphaNet()
        mcts = MCTS(net, n_simulations=50)
    g = Othello4()
    while not g.is_terminal():
        player = g.current_player
        if player == 1:
            move = choose_move_minimax(g, player, depth=6)
        else:
            visits = mcts.search(g)
            if visits.sum() > 0:
                probs = visits / visits.sum()
                import numpy as _np
                move = int(_np.random.choice(len(probs), p=probs))
            else:
                move = None
        if move is None:
            g.current_player = -player
            continue
        g.apply_move(move, player)
    winner = g.winner()
    b,w = int((g.board==1).sum()), int((g.board==-1).sum())
    entry = {'winner': int(winner), 'score': {'black': int(b), 'white': int(w)}, 'timestamp': time.time()}
    # append atomically
    try:
        with auto_lock:
            match_log_path = 'practice/match_log.json'
            if os.path.exists(match_log_path):
                with open(match_log_path, 'r') as f:
                    matches = json.load(f)
            else:
                matches = []
            entry['match_number'] = len(matches) + 1
            matches.append(entry)
            with open(match_log_path, 'w') as f:
                json.dump(matches, f, indent=2)
            # update auto_done counter if auto_play is active
            global auto_done
            try:
                auto_done += 1
            except Exception:
                auto_done = len(matches)
    except Exception:
        pass


@app.route('/auto_play', methods=['POST'])
def auto_play():
    """Start background automatic matches. JSON body: {count: N} returns started flag."""
    global auto_playing
    data = request.json or {}
    count = int(data.get('count', 1000))
    # optional total time in seconds to spread matches across; if provided, compute per-match sleep
    total_time = float(data.get('total_time', 0))
    if auto_playing:
        return jsonify({'started': False, 'reason': 'already running'}), 400

    def worker(n):
        global auto_playing
        global auto_target, auto_done
        auto_playing = True
        auto_target = n
        auto_done = 0
        # compute sleep per match
        sleep_per = 0.0
        try:
            if total_time and n>0:
                sleep_per = max(0.0, float(total_time) / float(n))
        except Exception:
            sleep_per = 0.0
        for i in range(n):
            run_one_match_and_append()
            if sleep_per>0:
                time.sleep(sleep_per)
        auto_playing = False
        auto_target = 0
        auto_done = 0

    t = threading.Thread(target=worker, args=(count,), daemon=True)
    t.start()
    return jsonify({'started': True, 'count': count})

if __name__ == '__main__':
    try_autoload()
    app.run(host='0.0.0.0', port=5000, threaded=True)
