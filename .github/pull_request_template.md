<!-- What changes and why, in a few lines. -->

## Training (required for any PR that trains a model)

<!-- `make plot RUN_NAME=<run>` -> docs/training/<run>.png (train/val loss, each val_* metric with its
     best step) + the summary line it prints. Commit the PNG; state seeds and the spread of the validation number. -->

`<run>`: <!-- summary line -->

![training](docs/training/<run>.png)

## Results (required for any PR that trains, tunes or submits a model)

<!-- `make review ROUND=holdout-<ctx> CANDIDATES="control <yardstick> <this PR's model>" [ENTRY=<entry id>]`
     Commit the PNG it writes under docs/results/ and paste its two tables here. Keep the
     candidates paired on the same holdout; `control` is the floor every model must beat.
     Leaderboard scores go here, never in tracked files. Say what varies in the intervals
     (targets) and, for a trained model, over how many seeds the number held. -->

| candidate | pds | mse | fid | reach | jac | nmae | overall |
|---|---|---|---|---|---|---|---|

![results](docs/results/<round>--<model>.png)

**Reading:** <!-- one or two sentences: which metric moved, whether the paired interval excludes 0, what it costs. -->

## Checks
- [ ] `make lint` and `make test` pass
- [ ] no data, scores or host details in tracked files
