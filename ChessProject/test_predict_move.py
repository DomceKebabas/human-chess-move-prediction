"""Tests for predict_move.py (small untrained models: we test the plumbing, not chess skill)."""
import sys

import chess
import pytest
import torch

import predict_move
from models import build_model
from predict_move import board_from_moves, predict


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model({"model": "cnn", "channels": 8, "blocks": 1, "head_channels": 4}).eval()


def test_board_from_moves_accepts_san_and_uci():
    assert board_from_moves("e4 e5 Nf3").fen() == board_from_moves("e2e4 e7e5 g1f3").fen()
    assert board_from_moves("").fen() == chess.Board().fen()


def test_board_from_moves_rejects_an_illegal_move():
    with pytest.raises(ValueError, match="Ke2"):
        board_from_moves("e4 e5 Ke2 Ke2")


@pytest.mark.parametrize("moves", ["", "e4", "e4 e5 Nf3 Nc6 Bc4"])     # White and Black to move
def test_guesses_are_legal_and_sorted(model, moves):
    board = board_from_moves(moves)
    guesses = predict(model, board, 1500, k=5)
    assert len(guesses) == 5
    assert all(move in board.legal_moves for move, _ in guesses)
    probs = [p for _, p in guesses]
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6


def test_black_to_move_is_the_mirror_of_white_to_move(model):
    """Swapping colours gives the same position for the mover, so the same guesses (mirrored)."""
    white = board_from_moves("e4 e5 Nf3")             # Black to move
    black = white.mirror()                            # same position, White to move
    guesses_white = predict(model, white, 1200, k=3)
    guesses_black = predict(model, black, 1200, k=3)
    for (move_a, prob_a), (move_b, prob_b) in zip(guesses_white, guesses_black):
        assert move_a.from_square == chess.square_mirror(move_b.from_square)
        assert move_a.to_square == chess.square_mirror(move_b.to_square)
        assert prob_a == pytest.approx(prob_b)


@pytest.mark.parametrize("fen", ["8/4P3/8/8/8/8/k7/4K3 w - - 0 1",      # White pawn on e7
                                 "4k3/8/8/8/8/8/p3K3/8 b - - 0 1"])     # Black pawn on a2
def test_promotions_decode_to_legal_moves(model, fen):
    board = chess.Board(fen)
    guesses = predict(model, board, 1500, k=board.legal_moves.count())
    assert len(guesses) == board.legal_moves.count()               # every legal move, incl. under-promotions
    assert {m for m, _ in guesses} == set(board.legal_moves)


def test_rating_changes_guesses_only_for_a_rating_model(model):
    board = board_from_moves("e4 e5 Nf3 Nc6")
    low, high = predict(model, board, 600, k=3), predict(model, board, 2400, k=3)
    assert [p for _, p in low] != pytest.approx([p for _, p in high])
    low, high = predict(model, board, 600, use_rating=False), predict(model, board, 2400, use_rating=False)
    assert low == high


def test_game_over_is_refused(model):
    mate = board_from_moves("f3 e5 g4 Qh4")
    with pytest.raises(ValueError, match="game is over"):
        predict(model, mate, 1500)


def test_command_line(tmp_path, monkeypatch, model, capsys):
    path = tmp_path / "tiny.pt"
    config = {"name": "tiny", "model": "cnn", "use_rating": True, "channels": 8, "blocks": 1, "head_channels": 4}
    torch.save({"config": config, "state_dict": model.state_dict()}, path)
    monkeypatch.setattr(sys, "argv", ["predict_move.py", str(path), "--moves", "e4 e5 Nf3",
                                      "--rating", "800", "2000", "--top", "2"])
    predict_move.main()
    printed = capsys.readouterr().out
    assert "Rating 800:" in printed and "Rating 2000:" in printed
    assert "Black to move" in printed
