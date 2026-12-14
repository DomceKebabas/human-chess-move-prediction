# Machine learning course home-work of Monika Valavičiūtė and Dominykas Nemanis

# Predicting human chess moves by rating

Given a chess position and the rating of the player to move, predict the move a
**human** of that strength would play (in the spirit of the
[Maia Chess](https://maiachess.com) project). Data: the
[Lichess open database](https://database.lichess.org).

**Research question:** *Does conditioning on player rating improve human move
prediction, and for which ratings does it help most?*

**Answer:** yes. On the held-out test set, the CNN that is told the rating
guesses the human move correctly **35.7%** of the time (top-3: **61.5%**),
against 34.7% for the same CNN without the rating. The rating helps in every
rating band, and most for the weakest players (400-699).

## Results (test split)

82,899 test positions from games never used for training or model choice.
Every model was trained on the same 664,667 training positions. The CNN rows
are the mean of 3 training runs (seeds 0, 1, 2).

| Model | Top-1 | Top-3 |
|---|---:|---:|
| Baseline: most common move in this position | 9.1% | 19.9% |
| Logistic regression, without rating | 29.1% | 53.2% |
| Logistic regression, with rating | 29.2% | 53.3% |
| CNN, without rating | 34.7% | 60.4% |
| **CNN, with rating** | **35.7%** | **61.5%** |

### Does the rating help? By rating band (test, CNN, mean of 3 seeds)

| Rating band | Positions | Top-1 without rating | Top-1 with rating | Gain (points) | Loss change |
|---|---:|---:|---:|---:|---:|
| 400-499 | 7,398 | 29.2% | 30.7% | +1.5 | -0.103 |
| 500-699 | 7,285 | 32.6% | 33.7% | +1.1 | -0.042 |
| 700-899 | 6,972 | 34.0% | 35.1% | +1.2 | -0.025 |
| 900-1099 | 7,348 | 36.1% | 36.8% | +0.7 | -0.016 |
| 1100-1299 | 7,094 | 37.0% | 37.8% | +0.9 | -0.020 |
| 1300-1499 | 7,340 | 37.2% | 37.8% | +0.6 | -0.018 |
| 1500-1699 | 7,631 | 36.3% | 37.2% | +0.9 | -0.024 |
| 1700-1899 | 7,557 | 35.7% | 36.5% | +0.8 | -0.020 |
| 1900-2099 | 7,287 | 36.0% | 37.2% | +1.2 | -0.032 |
| 2100-2299 | 7,246 | 35.5% | 36.6% | +1.1 | -0.028 |
| 2300-2499 | 7,851 | 33.3% | 34.5% | +1.3 | -0.025 |
| 2500+ | 1,890 | 31.7% | 33.1% | +1.4 | -0.028 |
| **all** | **82,899** | **34.7%** | **35.7%** | **+1.0** | **-0.032** |

*Loss change* is the mean change in cross-entropy (−log of the probability the
model gives the human's actual move); negative means the rating model gives the
human move more probability. It is a finer measure than top-1.

- **Rating helps overall:** +1.0 point top-1, significant in each of the 3 runs
  (paired McNemar test, p < 0.001).
- **Rating helps everywhere:** the model with rating was more accurate in all
  36 band x run combinations.
- **Beginners benefit most:** in loss, the gain at 400-499 is about 4 times the
  gain in the middle bands, and it is significant in all 3 runs. Beginners play
  least like "typical" players, so knowing that a player is a beginner tells
  the model the most.
- **Accuracy is an inverted U:** the middle ratings (1100-1500) are the easiest
  to predict; beginners and the strongest players are harder.
- The logistic regression cannot use the rating (+0.1 point): the rating can
  only shift each move's score by the same amount in every position, so it
  cannot learn "beginners play this move in *this kind* of position".

## Guess a move

Give a position and one or more ratings; the model prints its top 3 guesses:

```bash
python predict_move.py checkpoints_reg/final_rating_s0.pt --moves "e4 e5 Nf3 Nc6 Bc4 Bc5" --rating 600 1500 2400
```

| Rating 600 | Rating 1500 | Rating 2400 |
|---|---|---|
| 1. O-O 30% | 1. d3 27% | 1. d3 30% |
| 2. **Ng5 16%** | 2. O-O 24% | 2. O-O 24% |
| 3. d3 14% | 3. Ng5 11% | 3. **c3 12%** |

In this Italian Game position the model expects the aggressive knight jump
**Ng5** from a 600-rated player, but not from a 2400 (not in the top 3), who
instead gets the solid main-line move **c3**.

`--moves` takes the moves from the starting position (SAN like `Nf3` or UCI
like `g1f3`); `--fen` takes any position instead (on Lichess: *Share & export
→ FEN*). The model was trained on ratings 400-2900 and on positions after the
first 10 plies, so guesses for very early positions or ratings far outside that
range are less reliable. Model files are not stored in the repository: train
one first (see *Training on Colab*).

## Installation

Python 3.13 or newer. The code is in the `ChessProject/` folder; run every
command from there.

**macOS / Linux:**

```bash
git clone https://github.com/DomceKebabas/human-chess-move-prediction.git
cd human-chess-move-prediction/ChessProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

**Windows (PowerShell):**

```bash
git clone https://github.com/DomceKebabas/human-chess-move-prediction.git
cd human-chess-move-prediction/ChessProject
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest
```

`requirements.txt` installs the CPU build of PyTorch, which is enough for the
tests, the logistic regression and `predict_move.py`. Train the CNN on a GPU
(see *Training on Colab*).

**Stockfish** (optional Stockfish baseline, not part of the results above): download the build for your system from
<https://stockfishchess.org/download/> (on macOS, `brew install stockfish`
also works if you use Homebrew). Pass the path of the program with
`--engine`, or set the `STOCKFISH_PATH` environment variable once. If
`stockfish` is on your PATH, no option is needed.

## Reproducing the dataset

1. Download a monthly file from <https://database.lichess.org>, e.g.
   `lichess_db_standard_rated_2026-09.pgn.zst` (about 30 GB), into the `ChessProject/` folder.
2. Build the dataset (one pass over the whole file; takes hours):

   ```bash
   python make_datasets.py lichess_db_standard_rated_2026-09.pgn.zst
   ```

   For a quick timing test, add `--max-scan-games 2000000` (the sample then only
   covers the start of the month).
3. Check the split overlap:

   ```bash
   python splits.py dataset_all.npz
   ```

This writes `filtered_<band>.pgn` (sampled games), `dataset_<band>.npz` and the
merged `dataset_all.npz`. Data files are not stored in the repository.

The position filters (`--min-clock`, `--min-ply`, `--max-per-game`) and
`--seed` can be given to `make_datasets.py` and are passed on to
`build_dataset.py`. The defaults reproduce the dataset described below.

## Running the baselines and models

By default every script reports on the **validation** split, which is used for
all choices (settings, early stopping). The test split is used once, for the
final results (`--split test`). Every script prints the same tables (per rating
band + overall, and seen vs unseen players) and saves the per-band table as
`results_<name>_val.csv`.

```bash
python baseline_most_common.py dataset_all.npz --csv results_most_common_val.csv
```

```bash
python baseline_stockfish.py dataset_all.npz --engine PATH/TO/stockfish --csv results_stockfish_val.csv
```

```bash
python train.py dataset_all.npz --model linear
```

```bash
python train.py dataset_all.npz --model linear --no-rating
```

```bash
python summary_table.py results_*_val.csv
```

- **Stockfish baseline** (optional, not run for the results above) analyses 2,000 val positions per band (`--per-band`) at
  depth 12 with MultiPV 3. Engine output is cached in
  `stockfish_cache_val_d12.csv`, so a stopped run resumes where it left off.
- **Training size:** all results above use all 664,667 train positions. For a
  quick try on a laptop, add `--train-limit 100000` to use a random subset.
- **Logistic regression** is softmax (multinomial logistic) regression on the
  flattened board + castling + rating, trained with the same code as the CNN.
  `--no-rating` gives the same model a constant rating. `--model mlp` adds
  one hidden layer.
- The first `train.py` run builds `dataset_all_legal.npz`, the legal moves of
  every position (a few minutes, only once). You can also build it with
  `python legal_cache.py dataset_all.npz`.
- `summary_table.py` prints one Markdown table: every model by every band.
- **Rating vs no rating, position by position:**

  ```bash
  python compare_models.py checkpoints_reg/final_rating_s0.pt checkpoints_reg/final_norating_s0.pt dataset_all.npz --split test
  ```

  Both models predict the same positions. For top-1 it counts the positions
  where only one of the two is right (McNemar test, with Holm correction over
  the 12 bands); for the loss it gives the mean difference with a 95%
  confidence interval.

## Training on Colab

1. Upload `dataset_all.npz` to Google Drive and open a new Colab notebook with
   *Runtime -> Change runtime type -> GPU*.
2. Run these cells:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   !git clone https://github.com/DomceKebabas/human-chess-move-prediction.git
   %cd human-chess-move-prediction/ChessProject
   !pip install -q python-chess
   !cp /content/drive/MyDrive/dataset_all.npz .
   REG = "--head-channels 8 --dropout 0.3 --weight-decay 0.05"
   for seed in [0, 1, 2]:
       !python train.py dataset_all.npz --model cnn {REG} --seed {seed} --name final_rating_s{seed} --checkpoint-dir checkpoints_reg
       !python train.py dataset_all.npz --model cnn {REG} --seed {seed} --no-rating --name final_norating_s{seed} --checkpoint-dir checkpoints_reg
   !cp -r checkpoints_reg results_*_val.csv dataset_all_legal.npz /content/drive/MyDrive/
   ```

   On a T4 GPU one epoch takes about 75 s and one run about 15-25 minutes.

**The CNN** has 17 input planes (12 piece planes, 4 castling planes, 1 rating
plane), a stem conv, 3 residual blocks (6 conv layers) with 64 channels, and a
policy head: a 1x1 conv to 8 channels, dropout 0.3 and a linear layer to the
4,168 move classes (2.37M parameters in total). Illegal moves get probability
0. Training uses AdamW (weight decay 0.05) and stops when the validation loss
has not improved for 3 epochs; the best model is saved to
`<checkpoint-dir>/<name>.pt`, and the log next to it.

**Overfitting.** Without regularisation (`--head-channels 32`, no dropout,
weight decay 0.0001: the defaults of `train.py`) the CNN has 8.8M parameters,
8.5M of them in the last layer. It was best after only 2 epochs and then
memorised the training games. Settings tried (validation, CNN with rating):

| Setting | Val loss | Val top-1 | Best epoch |
|---|---:|---:|---:|
| no regularisation | 2.295 | 33.6% | 2 |
| 8 head channels only | 2.297 | 33.6% | 3 |
| weight decay 0.05 only | 2.292 | 33.6% | 2 |
| dropout 0.5 only | 2.260 | 34.3% | 5 |
| **8 head channels + dropout 0.3 + weight decay 0.05** | **2.250** | **34.9%** | **9** |

Dropout was the only single change that helped; the combination was best and
is used for all final CNN results.

To re-evaluate a saved model:

```bash
python evaluate_model.py checkpoints_reg/final_rating_s0.pt dataset_all.npz --split test
```

## How the data is built

**Sampling.** Ratings are cut into bands of 200 points. For each band, up to
5,000 qualifying games are drawn uniformly from the whole month (reservoir
sampling), so the sample is not biased to the start of the month.

**Game filters** (`filter_games.py`). A game is kept only if:
- it is `Rated Rapid` or `Rated Classical` (Lichess's own classification);
- it ended normally or on time (`Normal` / `Time forfeit`);
- neither player is a bot;
- both players are in the same band and within 100 rating points of each other;
- clock times (`[%clk]`) are present;
- it has at least 20 plies.

**Position filters** (`build_dataset.py`). From each game, at most 15 random
positions are kept, skipping:
- the first 10 plies (opening book moves);
- moves made with less than 30 s left on the clock;
- positions with only one legal move.

**Encoding** (`encoding.py`). Every position is seen from the side to move (if
Black is to move, the board is mirrored). The board is 12 planes of 8x8 (6 piece
types x 2 colours) plus 4 castling flags. A move is one of 4,168 classes:
from-square x to-square (4,096, queen promotion included) plus 72
under-promotion classes. Illegal moves are masked out.

**Split** (`splits.py`). 80 / 10 / 10 train / validation / test **by game**, so
all positions of one game stay together.

**Bands for analysis** (`bands.py`). 200-point bands; all ratings of 2500 and
above form a single `2500+` band because there are very few such games.

## Dataset (September 2026)

831,144 positions from 55,888 games. Roughly 72-75k positions per band from
400 to 2499, 19.8k for 2500+. The lowest rating in the data is 400, so the
lowest band effectively covers 400-499.

## Project files

| File | Purpose |
|---|---|
| `make_datasets.py` | Main entry point: sample games per band, build and merge datasets |
| `filter_games.py` | Game-level filters |
| `build_dataset.py` | Replay games, apply position filters, write `.npz` |
| `encoding.py` | Board and move encoding (used everywhere) |
| `splits.py` | Train/val/test split and overlap report |
| `bands.py` | Rating bands for analysis |
| `common.py` | Logging setup, dataset loading |
| `evaluation.py` | Shared result tables (per band, seen/unseen players) and CSV output |
| `baseline_most_common.py` | Baseline 1: most common move in this position |
| `baseline_stockfish.py` | Optional baseline: agreement with Stockfish (not run) |
| `legal_cache.py` | Legal moves of every position, computed once for training |
| `move_batches.py` | Dataset rows -> PyTorch batches (with legal-move masks) |
| `models.py` | Logistic regression, MLP and CNN |
| `train.py` | Train a model with early stopping, report val results |
| `evaluate_model.py` | Evaluate a saved checkpoint on val or test |
| `compare_models.py` | Paired comparison of two models on the same positions (McNemar, loss CI) |
| `predict_move.py` | Guess the move for a position and rating |
| `summary_table.py` | Merge all results CSVs into one table |
| `requirements.txt` | Python packages |
| `test_*.py` | Unit tests (`python -m pytest`) |

## Limitations

- **Player overlap:** the split is by game, so about 45% of validation/test
  positions are played by someone who also appears in training games. The model
  receives no player identity, and accuracy is reported separately for seen and
  unseen players.
- **Provisional ratings:** the Lichess dump stores ratings as plain numbers
  (no `?` marker), so players whose rating has not settled yet cannot be
  identified and may be included. About 2.3% of player-games show a rating change
  of more than 30 points, a rough upper bound on how often this matters.
- **Cheating accounts** cannot be removed reliably.
- **Clock filter** uses the time left *after* the move, not before (small approximation).
- **Equal games per band** means rare ratings are over-represented compared with
  real Lichess.
- **Under-promotions** have their own classes but very few training examples.
- **Repeated positions:** about 2% of validation/test positions also occur in
  training (mostly common openings).
- **Run-to-run variation:** two training runs with different seeds differ by up
  to about 1 point top-1 (mostly the model without rating), which is as large
  as the rating effect in a single band. That is why every CNN result is the
  mean of 3 runs. GPU training is also not exactly repeatable with the same seed.
- **One dataset month:** all games are from September 2026 Lichess rapid and
  classical games; other time controls or sites may behave differently.

## Acknowledgements

Data from the [Lichess open database](https://database.lichess.org) (CC0).
Idea inspired by [Maia Chess](https://maiachess.com).
