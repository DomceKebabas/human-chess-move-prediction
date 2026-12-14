"""
Guess the move a human of a given rating would play in a position.

Give the model a position and one or more ratings; it prints its top guesses
with the probability it gives each move. Running the same position with
several ratings shows how the prediction changes with the player's strength.

The position can be given in two ways:
  --moves "e4 e5 Nf3 Nc6 Bc4"     moves from the starting position (SAN or UCI)
  --fen "<FEN string>"            any position, e.g. copied from Lichess
                                  (Lichess: Share & export -> FEN)
With neither, the starting position is used.

The model was trained on ratings 400-2900 and on positions after the first 10
plies (5 moves each), so guesses for very early positions or for ratings far
outside that range are less reliable.

Usage:
    python predict_move.py checkpoints_reg/final_rating_s0.pt --moves "e4 e5 Nf3 Nc6 Bc4 Bc5" --rating 800 1500 2200
    python predict_move.py checkpoints_reg/final_rating_s0.pt --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" --rating 1200
"""
import argparse
import logging

import chess
import torch

from common import add_logging_args, setup_logging
from encoding import NUM_MOVE_CLASSES, decode_move, encode_board, legal_move_indices, mirror_if_black
from evaluate_model import load_checkpoint
from models import masked_logits
from move_batches import normalise_rating

log = logging.getLogger(__name__)

TRAINED_RATINGS = (400, 2900)


def board_from_moves(moves_text):
    """Play moves (SAN like 'Nf3' or UCI like 'g1f3') from the starting position."""
    board = chess.Board()
    for text in moves_text.split():
        try:
            board.push_san(text)
        except ValueError:
            try:
                board.push_uci(text)
            except ValueError:
                raise ValueError(f"move {text!r} is not legal in this position:\n{board}") from None
    return board


@torch.no_grad()
def predict(model, board, rating, use_rating=True, k=3):
    """
    The model's top-k moves for `board` (the real board, either side to move)
    at `rating`. Returns a list of (chess.Move, probability), best first.
    """
    if board.is_game_over():
        raise ValueError("the game is over in this position: there is no move to guess")
    view, _ = mirror_if_black(board)                  # the model always sees the mover as White
    planes, castling = encode_board(view)
    legal = torch.zeros(1, NUM_MOVE_CLASSES, dtype=torch.bool)
    legal[0, sorted(legal_move_indices(view))] = True

    rating_input = normalise_rating([rating]) if use_rating else [0.0]
    model.eval()
    logits = model(torch.tensor(planes, dtype=torch.float32)[None],
                   torch.tensor(castling, dtype=torch.float32)[None],
                   torch.tensor(rating_input, dtype=torch.float32))
    probs = torch.softmax(masked_logits(logits, legal), dim=1)[0]

    k = min(k, int(legal.sum()))
    top = torch.topk(probs, k)
    guesses = []
    for prob, index in zip(top.values.tolist(), top.indices.tolist()):
        move = decode_move(index, board)              # back to the real board
        if move not in board.legal_moves:             # would mean an encoding bug
            raise RuntimeError(f"class {index} decoded to illegal move {move}")
        guesses.append((move, prob))
    return guesses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="e.g. checkpoints_reg/final_rating_s0.pt")
    position = parser.add_mutually_exclusive_group()
    position.add_argument("--moves", default=None, help='moves from the start, e.g. "e4 e5 Nf3"')
    position.add_argument("--fen", default=None, help="position as a FEN string")
    parser.add_argument("--rating", type=int, nargs="+", default=[1500], help="one or more ratings")
    parser.add_argument("--top", type=int, default=3, help="number of guesses to show")
    add_logging_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_file, args.quiet)

    if args.fen:
        board = chess.Board(args.fen)
    elif args.moves:
        board = board_from_moves(args.moves)
    else:
        board = chess.Board()

    model, checkpoint = load_checkpoint(args.checkpoint)
    use_rating = checkpoint["config"]["use_rating"]
    if not use_rating:
        log.info("Note: %s was trained WITHOUT rating, so every rating gives the same guesses.",
                 checkpoint["config"]["name"])

    log.info("%s", board)
    log.info("%s to move   (FEN: %s)", "White" if board.turn == chess.WHITE else "Black", board.fen())
    for rating in args.rating:
        if not TRAINED_RATINGS[0] <= rating <= TRAINED_RATINGS[1]:
            log.info("Warning: rating %d is outside the training range %d-%d.", rating, *TRAINED_RATINGS)
        guesses = predict(model, board, rating, use_rating, args.top)
        log.info("")
        log.info("Rating %d:", rating)
        for place, (move, prob) in enumerate(guesses, 1):
            log.info("  %d. %-7s %5.1f%%", place, board.san(move), 100 * prob)


if __name__ == "__main__":
    main()
