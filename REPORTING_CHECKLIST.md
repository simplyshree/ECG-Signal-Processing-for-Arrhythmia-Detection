# ECG Reporting Checklist

Use this checklist before opening a PR that claims new ECG model results.

## Data

- [ ] Dataset source, version, license, and URL are documented.
- [ ] Input file checksums or immutable identifiers are recorded.
- [ ] Included and excluded records are listed.
- [ ] Annotation symbols are audited.
- [ ] Class distribution is reported before and after filtering.

## Splits

- [ ] Train/test split is patient-wise or record-wise when patient/record IDs are available.
- [ ] Validation split is created only from the training partition.
- [ ] CNN validation is stratified or otherwise justified.
- [ ] No record appears in both train and test.
- [ ] Exploratory leakage-risk results are clearly labeled as exploratory.

## Metrics

- [ ] Accuracy is reported.
- [ ] Macro precision, recall, and F1 are reported.
- [ ] Weighted precision, recall, and F1 are reported.
- [ ] Per-class metrics and support are reported.
- [ ] Confusion matrix is included.
- [ ] Results are interpreted with class imbalance in mind.

## Reproducibility

- [ ] Repository commit SHA is recorded.
- [ ] Python and package versions are recorded.
- [ ] Random seeds are recorded.
- [ ] Environment and hardware/runtime are recorded.
- [ ] Generated artifact paths are listed.
- [ ] Results can be regenerated from documented commands.

## Claims

- [ ] README and result narratives do not imply clinical validation.
- [ ] Limitations are stated near reported performance.
- [ ] Dataset leakage, class imbalance, and generalization risks are discussed.
- [ ] The intended use remains research and education only.

