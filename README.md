# Soccer Match Prediction using Multimodal Neural Networks

## Getting Started

To scrape the project data, run:

```bash
./.venv/bin/python run_data_pipeline.py module1
./.venv/bin/python run_data_pipeline.py module2
./.venv/bin/python run_data_pipeline.py module3
```

Choose the module you need:

- `module1` for player-statistics and lineup data (needs one-time internet connection)
- `module2` for match-statistics data (needs permanent internet connection)
- `module3` for lineup embeddings

The scripts write their outputs into the existing data folders inside the repo.

## Joint-feature LSTM experiment

After running `4_neural_network/a_prepare_data.py`, run
`4_neural_network/b3_LSTM_unimodal.py` with the project Python environment.
It uses the same longitudinal LSTM architecture and Poisson objective as the
multimodal experiment, but trains one model on all seven feature modules at
once. Use `--modules` to select a subset, `--epochs` to change training time,
and `--seq-len` to change the history length. The usual module inputs and
metadata are reused; the separate LSTM preparation step is not required.

Inputs are inner-joined on `game_id`, so only matches present in every selected
module are used, both as targets and as historical matches. Histories are built
from strictly earlier dates after joining, and test matches may use earlier
training matches as history. This can yield fewer matches and shorter histories
than the independent-module models, so compare on the same test games. As in
the existing LSTM experiment, validation is a seeded random split of training
matches and standardization is performed upstream on the complete training set.
Targets and history scores come from the shared `data/big5_matches_fixed.csv`
goals source; the script reports how many selected-module labels disagree with
it. These discrepancies indicate an upstream data-quality issue and should be
resolved before treating either set of labels as ground truth.

The model, summary, and train/test prediction CSVs are written to `result_data/`
with the `lstm_unimodal_` prefix, without overwriting multimodal outputs. Train
predictions are in-sample, not out-of-fold. The dashboard continues to use its
existing separate training pipeline; it does not automatically load this model.


