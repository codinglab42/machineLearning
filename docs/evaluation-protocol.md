# Predictive maintenance evaluation protocol

This protocol specifies how to compare models for predictive maintenance; it
does not implement a benchmark or establish industrial performance. The
existing [performance benchmarks](../README.md#performance-benchmarks) measure
training and inference on synthetic tasks and are not evaluations under this
protocol.

## 1. Define the experiment before running it

For each dataset and task, record the dataset source, version and checksum;
asset and sensor identifiers; timestamps and sampling frequency; operating
regimes; missing data; and any preprocessing already applied by the provider.
Document the failure definition and event times, label source and quality,
the prediction horizon, and whether each trajectory is run-to-failure or
right-censored. Describe differences between assets and sensors and any known
data contamination. Synthetic datasets must include their generator, parameters
and seeds. Do not treat synthetic labels or proxy failure labels as verified
industrial failures.

Before inspecting test results, specify:

- The deployment question, target, unit of prediction and input window; the
  information and labels available at each prediction and training time.
- The exact train, validation and test split rules, asset IDs, time boundaries,
  window stride, purge/embargo rule, seeds and treatment of censored records.
- Models, feature sets, baselines, search space, selection metric, threshold
  selection rule, and which aggregate and subgroup metrics will be reported.
- For alarm evaluation, the event matching window, minimum useful lead time,
  alert deduplication/cooldown and false-alarm budget. Choose these from the
  intended operational scenario, not the test results.

Record assumptions and deviations; if the dataset cannot support a task or an
independent split, report the limitation instead of claiming a valid result.
Use more than one public or synthetic dataset when drawing conclusions beyond a
single scenario. Keep results for different datasets separate.

## 2. Split without leakage

Evaluate these questions separately; do not combine their scores into one
estimate:

1. **Future on observed assets.** For each eligible asset, train on earlier
   observations, validate on later observations and test on still later
   observations. Use chronological cutoffs, optionally repeated as rolling
   origins. A test asset must have training history available under the stated
   deployment assumptions.
2. **Unseen assets.** Assign whole assets to disjoint train, validation and
   test groups. Use only data and labels available at the training cutoff;
   record time boundaries and account for time-dependent effects. If adapting
   to an unseen asset using its initial history is allowed, describe it as a
   separate scenario and use only history available before each prediction.

Split raw trajectories before constructing windows. For each window, track its
asset, feature interval, prediction time, target interval and label
availability time. No training or validation information may use a label
unavailable at the corresponding model-training or selection cutoff. Purge
windows whose feature or target intervals cross a split boundary or overlap
information reserved for a later split; add an embargo where necessary for
overlapping windows, target horizons or delayed labels. Specify interval
boundary conventions and the gap in time or samples. Never allow the same
source observations or failure event to leak across partitions.

Fit imputation, scaling, feature selection and any learned preprocessing on
the training portion of each split only; apply the fitted transformations to
validation and test. Features and per-asset normalization must use only
information available at prediction time. Hyperparameter selection, early
stopping, model choice, alarm smoothing and thresholds use validation only.
Freeze the selected pipeline before evaluating the held-out test; if the test
influences a decision, label that analysis exploratory and use a new
independent test for a confirmatory claim. Out-of-bag estimates are
diagnostics, not substitutes for these temporal or asset-held-out tests.

## 3. Tasks, metrics and baselines

Compare all applicable models and baselines on the same splits, eligible
prediction times and target definitions. Fit any baseline parameters using
training data only. Report support counts and class/event prevalence, per-split
and per-asset results, and the aggregation method; do not treat overlapping
windows as independent assets. Report variability across independent splits,
assets or runs where feasible, and distinguish it from timing variation.

### Failure classification

Define the positive event and forecast horizon explicitly. Report precision,
recall and F1 at a threshold selected on validation, plus the confusion
matrix and class prevalence. For rare positives also report a precision-recall
curve and its area: state whether this is average precision or trapezoidal
PR-AUC, since the definitions differ. Compare with a constant probability or
majority-class predictor fitted on training, and a simple supervised baseline
when applicable.

If a split lacks a class or a metric denominator is zero, report the metric as
undefined with the relevant counts and reason; do not silently replace it with
a success-shaped value. Report scores separately from thresholded predictions
and do not call scores calibrated without an appropriate validation.

### Remaining useful life (RUL)

Define the target units, reference failure time, prediction times and any
target cap. Report MAE and RMSE in target units, plus separate overestimation
and underestimation counts and error magnitudes. Use a constant predictor
fitted on training as a baseline. Describe whether results weight windows or
assets equally and report both when their interpretations differ.

Do not treat a censored trajectory's end as a failure. Exclude censored
observations from metrics requiring exact RUL unless a suitable censored-data
method is explicitly defined; report exclusions and their effect on scope. Use
an asymmetric metric such as PHM08 only when its penalty matches the
operational decision; document the formula, units and direction of errors.

### Anomaly detection

Use continuous anomaly scores and state their direction. Select threshold,
optional smoothing and confirmation rules on validation according to a
predeclared false-alarm budget; freeze them for test. Define healthy intervals,
event onset and the allowed detection window. Count independent alerts after
the stated deduplication/cooldown rule, specify how alerts match events, and
report false alarms per unit of monitored healthy time, missed events and
detection delay or lead time. Report the number of events and monitored time;
if either denominator is zero, mark the affected metric undefined.

Include a simple training-derived threshold baseline and, where appropriate,
a no-alarm baseline. Report results by operating regime and asset when
possible, and discuss contamination of the nominally healthy training and
validation data. Unlabelled data alone cannot establish missed-event rates:
report those only when independently identified events are available.

## 4. Run and report

For each run, preserve the experiment configuration, dataset checksums or
generator settings, split assignments, excluded windows and reasons, feature
and label definitions, fitted preprocessing, seeds, model parameters and
selected thresholds. Record the repository revision and local modifications,
library and dependency versions, platform, hardware, thread settings and build
options. Save predictions, ground truth where available, and enough metadata to
recompute metrics without refitting. Note any nondeterministic components.

Report per-split results and a clearly defined summary for each dataset, task
and deployment question, including baseline comparisons, support counts and
undefined metrics. Measure fit time and inference cost or latency separately,
with batch size, warm-up, repetitions and measurement scope stated; do not
compare incompatible measurements. Explain label quality, censoring, data
coverage, sensitivity to splits and remaining limitations. A lab or synthetic
result is not evidence that an alarm or maintenance decision is safe in a
real plant.

## 5. Initial executable example

The initial benchmark is a synthetic **failure classification** example, not
an implementation of all tasks or evidence of generalization to real assets.
After building the Python bindings in `build-dev/lib`, run from the project
root with a compatible Python environment:

```bash
PYTHONPATH=build-dev/lib python scripts/benchmark_predictive_maintenance.py \
  --seed 42 --output-dir build-dev/predictive-maintenance-example
```

The output directory must not already exist. The script writes `report.json`
and one CSV per scenario. Each CSV records asset, cycle, window and target
times, labels, features and split assignments, including excluded samples;
validation and test rows also contain model scores and thresholded predictions.
The report includes the generator and sample hashes, configuration, revision,
binding hash, thresholds, confusion matrices, precision, recall, F1, average
precision and precision-recall points, both overall and per asset. It also
records undefined metrics and single-run fit and batched inference timings.

The generator creates five independent run-to-failure cycles for each of 12
assets, with one failure at the final step of every 64-step cycle. Features
use a five-step window; the label is positive when failure occurs in the next
four steps. The first four steps and the failure step of each cycle are not
prediction times. Windows and targets never cross cycle boundaries. All assets
share the same synthetic clock: cycles 0-2 are training, cycle 3 validation,
and cycle 4 test. In the unseen-asset scenario, a seeded 8/2/2 asset split
also excludes all other cycles of each group. The training and selection
cutoffs are the starts of cycles 3 and 4, respectively.

The constant-probability baseline is fitted on training prevalence. A
Decision Tree and a Random Forest use fixed configurations; each model's
threshold maximizes F1 on validation, with the highest threshold breaking
ties. No hyperparameter search, model selection, normalization or adaptation
to unseen assets is performed. Scores are not claimed to be calibrated.
There is one synthetic generator and one split per scenario, without rolling
origins or repeated seeds. Timings are a single measurement without warm-up;
the report records nearby CMake cache options when available, but the cache
may not match the compiled binding. Verify the build configuration separately.
These limitations prevent broader performance conclusions.
