# Bank Marketing Prediction System

## Run

From the project root, run:

```powershell
.\venv\Scripts\python.exe -m agent_submission.train
```

Optional `--data` and `--output-dir` arguments override the dataset and artifact
locations. The default output is `agent_submission/artifacts/`.

Run the automated tests with:

```powershell
.\venv\Scripts\python.exe -m pytest agent_submission/tests
```

## Design decisions

- The target is mapped from `no`/`yes` to `0`/`1`; unsupported values fail
  explicitly.
- `duration` is removed because it is only known after the customer interaction.
- Numerical imputation, categorical imputation, and one-hot encoding are all
  fitted as part of a scikit-learn pipeline after the 80:20 stratified split.
  One-hot encoding ignores categories not observed while fitting.
- A Random Forest with `class_weight="balanced_subsample"` accounts for the
  relatively uncommon positive class without resampling the held-out data.
- The fixed split seed and model seed make the workflow reproducible.
- The test-set metrics and fitted pipeline are saved alongside each other.

The reported test metrics estimate performance for this dataset and split; they
do not establish performance in future campaigns. The model also excludes
`duration`, so its results may differ from models that use post-contact
information.
