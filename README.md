# Transport Mode Detector

Flutter prototype with two inference modes: activity recognition followed by
on-device vehicle classification, or continuous ONNX classification assuming a
vehicle. ONNX models distinguish bus, car and train. Model selection works
before and during detection.

## Models

The picker shows the models bundled at build time and their source run IDs or
filenames. It starts with the first source supplied during preparation. Within a
run, models are ordered by window length and then seed. Selection lasts for the
current app session, and switching during detection preserves collected readings.

Each model uses 3–12 float32 magnitude features in its own training order.
Include at least one feature per sensor. The supported statistics are mean,
population standard deviation, range, and minimum. The accelerometer uses m/s²,
the gyroscope uses rad/s, and the magnetometer uses µT. Flutter reads each
model's `ordered_features` and input shape from the generated
`assets/sydney/manifest.json` at startup.
GPS collection and its dependency/permission declarations have been removed.

## Prepare the model assets

Prepare the bundle before building the app or running the Android model
integration test. The generated manifest, models and fixtures are ignored by
Git. Each successful preparation replaces the previous bundle and removes stale
generated models and fixtures.

### Bundle models from Sydney V2 runs

Supply one or more completed `session_train_test_split` runs using the feature
contract above and labels `bus: 0`, `car: 1`, `train: 2`. The Sydney V2
configuration `examples/quick-session-split/experiment.json` is compatible.
Use a fresh run ID if your experiment predates Sydney's ONNX export.

Preparation copies the ONNX exports for each window and seed from the run's
`outer/` directories. It verifies the checksums, feature order, class mapping,
and window length, then checks ONNX Runtime output against the saved held-out
predictions. Labels must match exactly and probabilities must agree within
`rtol=1e-5, atol=1e-6`. It also generates fixtures for missing features,
missing sensors, and all-missing inputs. Keep the run metadata, feature tables,
and evaluation artifacts together. Preparation can run in its own Python
environment.

Run this example in PowerShell from `tmd-flutter`. Use your run ID and adjust
the runs directory when the artifacts are stored elsewhere.

```powershell
$runId = '<completed-sydney-v2-run-id>'
$appDirectory = (Get-Location).Path
$reposDirectory = Split-Path -Parent $appDirectory
$runsDirectory = Join-Path $reposDirectory 'sydney-tmd-v2/runs'
$bundleOutput = Join-Path $appDirectory 'assets/sydney'

docker build -f tools/Dockerfile -t tmd-detector-export .
if ($LASTEXITCODE -ne 0) { throw 'Exporter image build failed.' }
New-Item -ItemType Directory -Force -Path $bundleOutput | Out-Null

docker run --rm `
    --mount "type=bind,source=$runsDirectory,target=/runs,readonly" `
    --mount "type=bind,source=$bundleOutput,target=/output" `
    tmd-detector-export --runs-dir /runs --run-id $runId --output /output
if ($LASTEXITCODE -ne 0) { throw 'Model preparation failed.' }

flutter pub get
flutter run
```

Pass another `--run-id ID` for each additional run in the same directory.
`--v2-run PATH` also accepts a direct path to a directory named after its run ID.

### Bundle a standalone ONNX file

Supply the model and its training window length in seconds. For `detector.onnx`,
place `detector.onnx.json` in the same directory with the exact training order.
For example, a three-feature model might use this sidecar.

```json
{
  "ordered_features": ["gyroscope#range", "magnetometer#mean", "accelerometer#minimum"]
}
```

The sidecar is required for every standalone input, including legacy
11-feature models. When rebundling an ONNX file exported from a saved run, copy
`ordered_features` from its generated manifest entry into the sidecar. A
compatible ONNX graph includes any required preprocessing and accepts
`features` as a `float32` tensor of shape `[1, N]`, where `N` is the length of
the ordered list. Use the units above.
It must output `label` as an `int64` tensor of shape `[1]` and
`probabilities` as a `float32` tensor of shape `[1, 3]` in bus, car, train
order. A dynamic batch axis that accepts one row also works. Use the training
window and class order when exporting the model. Preparation
checks the graph and runs complete and missing-feature smoke probes using the
same ONNX Runtime version as the app's native plugin.

With the exporter image and output directory from above, set
`$modelsDirectory` to the directory containing your ONNX file.

```powershell
$modelsDirectory = (Resolve-Path 'D:\path\to\models').Path
docker run --rm `
    --mount "type=bind,source=$modelsDirectory,target=/model-inputs,readonly" `
    --mount "type=bind,source=$bundleOutput,target=/output" `
    tmd-detector-export --model /model-inputs/detector.onnx 60 --output /output
if ($LASTEXITCODE -ne 0) { throw 'Model export failed.' }
```

Repeat `--model PATH WINDOW_SECONDS` to bundle additional files. For a mixed
bundle, mount both input directories and put the model and run flags in the
order you want the sources to appear. The manifest records hashes and provenance
for each entry, including held-out parity evidence for Sydney V2 runs and
smoke-test fixtures for standalone models.

## Detection and warm-up

Use the **Inference** selector while detection is stopped to choose:

1. **Activity recognition first** (default): grant activity-recognition
   permission when starting. Non-vehicle activities pass through directly;
   sensors and ONNX inference run when activity recognition reports a vehicle
   and stop when that activity ends.
2. **Always use ONNX**: assume a vehicle and start sensor collection immediately
   on **Start Detection**, classifying bus, car or train at the selected interval
   until stopped. This mode bypasses the activity-recognition API, its permission
   request and its event stream. Walking/still/running/cycling are not model
   outputs in this mode.

Mode selection lasts for the current app session and is retained after Stop.
Stop detection before changing inference mode; the selector is disabled during
a run and its tooltip explains this. Classification models remain selectable
during inference in both modes, preserving the shared sensor buffer.

Use **Inference interval** to choose **5**, **10**, **15**, **30**, or
**60 seconds** between ONNX predictions in either mode. The default is
**5 seconds**. You can change the interval during detection. The next prediction
is scheduled using the new interval, and collection continues throughout.
The selection lasts for the current app session and is retained after Stop.

Stopping detection clears all recordings. Both modes use the same warm-up,
buffering and error handling described below. Collection requests about
60 Hz accelerometer, 5 Hz gyroscope and 5 Hz magnetometer; actual delivery
depends on the device. A rate cap with delivery-jitter allowance bounds memory.

The app retains readings for the longest model duration in the catalogue.
Each scheduled prediction extracts the selected
model's trailing window from this shared buffer. Timestamps use a monotonic clock.
Readings expire even if a sensor stops delivering data.

Inference starts with available samples instead of waiting for a full window.
There is no time padding or fabricated zero sensor data. Features for absent
sensors are NaN and pass through the model's fitted imputer. With no usable
readings at all, the app shows a waiting state rather than an invented prediction.

The current result shows mode, confidence and model identity throughout
warm-up. **Warm-up incomplete** remains visible until both conditions hold:

1. Collection has run for the selected model's full duration.
2. That trailing window has valid sensor coverage: accelerometer ≥30 Hz,
   gyroscope ≥4 Hz, magnetometer ≥2 Hz, and gaps ≤500 ms, including window
   boundaries.

The duration bar can reach 100% while coverage is still insufficient; the
accompanying text identifies missing/sparse sensors or gaps. Predictions
continue in that condition, and coverage can recover once gaps age out.
Short-window statistics can be less representative than a complete window.

History retains the latest ten results, including early predictions, with each
result's original model and warm-up status. Loading/waiting/error statuses do
not become history predictions. Model loads and native inference are serialized;
timer ticks wait for loading and skip an already-busy prediction. Obsolete
completions after model changes, vehicle exit or stop are discarded. Model-load
errors can be retried by selecting the same model again; inference errors retry
on the next tick.

## Validation

```powershell
flutter test --no-pub
flutter analyze --no-pub
flutter build apk --debug --no-pub
flutter test integration_test/models_test.dart -d DEVICE_ID --no-pub
```

Android release builds must keep the `ai.onnxruntime` Java classes and members
from R8 shrinking/renaming. ONNX Runtime resolves these by name through JNI;
the app's `android/app/proguard-rules.pro` contains the required keep rule.

The integration test loads every bundled model through the app's native ONNX
wrapper and checks its generated fixtures, including missing features. It requires
a connected Android device/emulator; desktop unit tests do not exercise native
sensor acquisition or activity recognition.

Python preparation tests use synthetic runs and standalone models.
For these checks and NumPy reference-fixture generation:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r tools/requirements.txt
.venv/Scripts/python -m pytest tests -q
.venv/Scripts/python tools/feature_fixtures.py
```

Reference-fixture generation is needed only when intentionally updating the
extractor contract; its small synthetic outputs are tracked under `test/fixtures`.
The tests cover short/missing/duplicate/constant readings, selected-window
slicing, maximum retention, coverage recovery, interval scheduling, model
switches, load/prediction failures, stop/restart, native resource cleanup, picker
selection, early-result history and narrow screens. Mode tests cover immediate
ONNX startup, activity-permission bypass, ignored activity events, switching
modes between runs, and cleanup of pending startup/inference on Stop.
