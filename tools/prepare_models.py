"""Prepare Flutter model assets from completed Sydney V2 runs and ONNX files."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost

APP = Path(__file__).resolve().parents[1]
RUNS_DIR = APP.parent / "sydney-tmd-v2/runs"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
# Duration uses microseconds, including on Flutter's JavaScript target.
MAX_WINDOW_SECONDS = (2**53 - 1) // 1_000_000
SENSORS = ("accelerometer", "gyroscope", "magnetometer")
FEATURES = [f"{sensor}#{stat}" for sensor in SENSORS
            for stat in ("mean", "standard_deviation", "range", "minimum")]
LABELS = ["bus", "car", "train"]
INPUT_NAME = "features"
OUTPUTS = {"label": "label", "probabilities": "probabilities"}
NUMERICAL = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "scipy", "pyarrow"]
RTOL, ATOL = 1e-5, 1e-6


@dataclass(frozen=True)
class ModelFile:
    path: Path
    window_seconds: int


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_files(directory, files):
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != expected:
            raise ValueError(f"Changed source artifact: {path}")


def session(model_bytes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])


def validate_features(names):
    if (not isinstance(names, list) or not len(SENSORS) <= len(names) <= len(FEATURES)
            or any(not isinstance(name, str) or name not in FEATURES for name in names)
            or len(set(names)) != len(names)
            or {name.partition("#")[0] for name in names} != set(SENSORS)):
        raise ValueError("Expected 3–12 distinct ordered features with at least one per sensor "
                         "(accelerometer, gyroscope, magnetometer)")
    return names


def export_pipeline(pipeline):
    # Adapted from transport-mode-benchmark/tools/prepare.py. Explicitly include
    # fitted imputation and indicators: skl2onnx otherwise omits add_indicator.
    if isinstance(pipeline[-1], XGBClassifier):
        update_registered_converter(XGBClassifier, "XGBoostXGBClassifier",
            calculate_linear_classifier_output_shapes, convert_xgboost,
            options={"nocl": [True, False], "zipmap": [True, False]})
    imputer = pipeline[0]
    kept = np.flatnonzero(np.isfinite(imputer.statistics_)).astype(np.int64)
    indicators = imputer.indicator_.features_.astype(np.int64)
    graph = convert_sklearn(pipeline[-1],
        initial_types=[("prepared", FloatTensorType([None, len(kept) + len(indicators)]))],
        options={id(pipeline[-1]): {"zipmap": False}}, target_opset={"": 17, "ai.onnx.ml": 3})
    helper, tensor = onnx.helper, onnx.TensorProto
    initializers = [
        onnx.numpy_helper.from_array(kept, "detector_kept"),
        onnx.numpy_helper.from_array(imputer.statistics_[kept].astype(np.float32), "detector_medians")]
    nodes = [
        helper.make_node("IsNaN", [INPUT_NAME], ["detector_missing"]),
        helper.make_node("Gather", [INPUT_NAME, "detector_kept"], ["detector_values"], axis=1),
        helper.make_node("Gather", ["detector_missing", "detector_kept"], ["detector_kept_missing"], axis=1),
        helper.make_node("Where", ["detector_kept_missing", "detector_medians", "detector_values"], ["detector_imputed"])]
    if len(indicators):
        initializers.append(onnx.numpy_helper.from_array(indicators, "detector_indicators"))
        nodes += [
            helper.make_node("Gather", ["detector_missing", "detector_indicators"], ["detector_flags"], axis=1),
            helper.make_node("Cast", ["detector_flags"], ["detector_float_flags"], to=tensor.FLOAT),
            helper.make_node("Concat", ["detector_imputed", "detector_float_flags"], ["prepared"], axis=1)]
    else:
        nodes.append(helper.make_node("Identity", ["detector_imputed"], ["prepared"]))
    existing = list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend([*nodes, *existing])
    del graph.graph.input[:]
    graph.graph.input.append(helper.make_tensor_value_info(
        INPUT_NAME, tensor.FLOAT, [None, imputer.n_features_in_]))
    graph.graph.initializer.extend(initializers)
    graph.ir_version = min(graph.ir_version, 10)
    onnx.checker.check_model(graph)
    return graph.SerializeToString()


def parity_inputs(frame, features):
    values = frame[features].to_numpy(dtype=np.float32)
    return np.concatenate([values, missing_inputs(values[0], features)])


def missing_inputs(vector, features):
    width = len(features)
    sensor_columns = [[i for i, name in enumerate(features) if name.startswith(f"{sensor}#")]
                      for sensor in SENSORS]
    groups = [indices for indices in sensor_columns if len(indices) > 1]
    missing = np.repeat(vector[None, :], width + len(groups) + 1, axis=0)
    indices = np.arange(width)
    missing[indices, indices] = np.nan
    for row, columns in enumerate(groups, start=width):
        missing[row, columns] = np.nan
    missing[-1] = np.nan
    return missing


def assert_predictions(actual_labels, actual_probs, expected_labels, expected_probs):
    np.testing.assert_array_equal(actual_labels, expected_labels)
    np.testing.assert_allclose(actual_probs, expected_probs, rtol=RTOL, atol=ATOL)
    return float(np.max(np.abs(actual_probs - expected_probs)))


def verify(pipeline, model_bytes, values):
    frame = pd.DataFrame(values, columns=pipeline.feature_names_in_)
    labels, probabilities = pipeline.predict(frame), pipeline.predict_proba(frame)
    actual_labels, actual_probs = session(model_bytes).run(
        list(OUTPUTS.values()), {INPUT_NAME: values})
    error = assert_predictions(actual_labels, actual_probs, labels, probabilities)
    return labels, probabilities, error


def rows(values, labels, probabilities):
    return [{"input": [float(v) if np.isfinite(v) else None for v in vector],
             "label": int(label), "probabilities": probability.tolist()}
            for vector, label, probability in zip(values, labels, probabilities)]


def small_fixture(source):
    # Exercise each class and each missing-input probe on device.
    selected = []
    for label in range(len(LABELS)):
        match = next((r for r in source if r["label"] == label), None)
        if match is not None:
            selected.append(match)
    selected.extend(r for r in source if any(v is None for v in r["input"]))
    return selected


def descriptor(model_id, name, window, features):
    return {"id": model_id, "name": name, "window_seconds": window,
            "asset": f"models/{model_id}.onnx",
            "fixture_asset": f"fixtures/{model_id}.json",
            "ordered_features": features, "labels": LABELS,
            "input": {"name": INPUT_NAME, "dtype": "float32", "shape": [1, len(features)]},
            "outputs": OUTPUTS}


def save_model(output, model, model_bytes, fixture):
    asset, fixture_asset = output / model["asset"], output / model["fixture_asset"]
    if asset.exists():
        raise ValueError(f"Duplicate model ID: {model['id']}")
    asset.write_bytes(model_bytes)
    write(fixture_asset, {"rows": fixture})
    model.update(sha256=sha(asset), fixture_sha256=sha(fixture_asset))
    return model


def make_pipeline(winner, seed, threads):
    family = winner["params"]["family"]
    params = {key: value for key, value in winner["params"].items() if key != "family"}
    if family == "xgboost":
        estimator = XGBClassifier(**params, objective="multi:softprob", eval_metric="mlogloss",
            tree_method="hist", device="cpu", random_state=seed, n_jobs=threads)
    elif family == "random_forest":
        estimator = RandomForestClassifier(**params, random_state=seed, n_jobs=threads,
                                           class_weight=None)
    else:
        raise ValueError(f"Unsupported winning model family: {family}")
    return Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                     ("model", estimator)])


def numerical_versions():
    return {name: importlib.metadata.version(name) for name in NUMERICAL}


def verify_environment(environment):
    if platform.system() != "Linux" or platform.python_version() != environment["python"]:
        raise ValueError(f"Reconstruct this run on Linux with Python {environment['python']}; use tools/Dockerfile")
    versions = numerical_versions()
    mismatches = [f"{name}={versions[name]} (run: {environment[name]})"
                  for name in NUMERICAL if versions[name] != environment[name]]
    if mismatches:
        raise ValueError(f"Numerical versions differ: {', '.join(mismatches)}")


def configured_numbers(config, key, minimum):
    values = config[key]
    if (not isinstance(values, list) or not values
            or any(type(value) is not int or value < minimum for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"Invalid run configuration: {key}")
    return values


def valid_window(value):
    return type(value) is int and 1 <= value <= MAX_WINDOW_SECONDS


def reconstruct_v2(run, output):
    identity, prepared = read(run / "identity.json"), read(run / "prepared.json")
    if digest(identity) != prepared["identity"]:
        raise ValueError("Prepared run identity mismatch")
    config = identity["configuration"]
    if (config["labels"] != dict(zip(LABELS, range(len(LABELS))))
            or config["evaluation_strategy"] != "session_train_test_split"):
        raise ValueError("Expected a Sydney V2 session-split run with the app's label contract")
    features = validate_features(config.get("feature_names"))
    windows = configured_numbers(config, "windows_seconds", 1)
    if not all(map(valid_window, windows)):
        raise ValueError("Run window length exceeds Flutter's supported duration")
    seeds = configured_numbers(config, "seeds", 0)
    verify_environment(identity["environment"])
    # Only prepared inputs used by reconstruction are needed; raw snapshot files
    # are never read, since saved feature tables are the exact training inputs.
    needed = ["experiment.json", "splits.json", *(f"features-{w}.parquet" for w in windows)]
    verify_files(run, {name: prepared["files"][name] for name in needed})
    if read(run / "experiment.json") != config:
        raise ValueError("Saved experiment does not match run identity")
    prepared_sha = sha(run / "prepared.json")
    evaluated = read(run / "evaluated.json")
    if evaluated["prepared"] != prepared_sha:
        raise ValueError("Evaluation does not match preparation")
    splits = read(run / "splits.json")["outer"]
    if (sorted(fold["seed"] for fold in splits) != sorted(seeds)
            or any(fold["id"] != "session-split" for fold in splits)):
        raise ValueError("Expected one session split per configured seed")
    bundles = [f"outer/fold-{index:03d}-seed-{fold['seed']}" for index, fold in enumerate(splits)]
    if sorted(evaluated["bundles"]) != sorted(bundles):
        raise ValueError("Evaluated bundles do not match the configured splits")
    frames = {w: pd.read_parquet(run / f"features-{w}.parquet") for w in windows}
    models = []
    for bundle, fold in zip(bundles, splits):
        seed = fold["seed"]
        directory = run / bundle
        if not directory.resolve().is_relative_to(run):
            raise ValueError(f"Outer bundle is outside its run: {directory}")
        files = read(directory / "complete.json")["files"]
        verify_files(directory, {name: files[name] for name in ("selection.json", "predictions.parquet")})
        selection = read(directory / "selection.json")
        if (selection["seed"] != seed or selection["fold"] != fold["id"]
                or set(selection["winners"]) != {str(window) for window in windows}):
            raise ValueError(f"Saved winners do not match {bundle}")
        saved = pd.read_parquet(directory / "predictions.parquet")
        if set(fold["train_sessions"]) & set(fold["test_sessions"]):
            raise ValueError("Train/test leakage")
        for window, frame in frames.items():
            train = frame[frame.session_id.isin(fold["train_sessions"])]
            test = frame[frame.session_id.isin(fold["test_sessions"])]
            winner = selection["winners"][str(window)]
            family = winner["params"]["family"]
            if family not in config["model_families"] or set(train.label) != set(range(len(LABELS))):
                raise ValueError(f"Invalid winning family or training classes for {bundle}, {window}s")
            pipeline = make_pipeline(winner, seed, identity["threads"])
            pipeline.fit(train[features], train.label,
                         model__sample_weight=compute_sample_weight("balanced", train.label))
            expected = saved[(saved["window"] == window) & (saved["result"] == str(window))]
            keys = ["session_id", "window_start_ms", "window_end_ms"]
            aligned = test.merge(expected[keys + ["prediction", "probability_0", "probability_1", "probability_2"]],
                                 on=keys, how="left", validate="one_to_one")
            if aligned.empty or len(aligned) != len(expected) or aligned.prediction.isna().any():
                raise ValueError("Held-out prediction alignment differs")
            heldout_error = assert_predictions(
                pipeline.predict(aligned[features]), pipeline.predict_proba(aligned[features]),
                aligned.prediction.to_numpy(), aligned[["probability_0", "probability_1", "probability_2"]].to_numpy())
            model_bytes = export_pipeline(pipeline)
            values = parity_inputs(frame, features)
            labels, probabilities, error = verify(pipeline, model_bytes, values)
            family_name = {"xgboost": "XGBoost", "random_forest": "Random forest"}[family]
            model = descriptor(f"sydney-v2-{run.name}-w{window}-s{seed}",
                               f"{family_name} · {window}s · seed {seed}", window, features)
            model.update(version=2, family=family, seed=seed, source_run=run.name,
                source_prepared_sha256=prepared_sha,
                source_selection_sha256=sha(directory / "selection.json"),
                training_sessions=fold["train_sessions"], training_windows=len(train), winner=winner,
                verification="parity",
                heldout_parity={"rows": len(aligned), "max_absolute_error": heldout_error},
                parity={"rows": len(values), "max_absolute_error": error, "rtol": RTOL, "atol": ATOL})
            models.append(save_model(output, model, model_bytes, small_fixture(rows(values, labels, probabilities))))
            print(f"{model['id']}: held-out {len(aligned)} rows / error {heldout_error:.3g}; "
                  f"ONNX {len(values)} rows / error {error:.3g}", flush=True)
    models.sort(key=lambda model: (model["window_seconds"], model["seed"]))
    return models, identity["environment"]


def check_tensor(tensor, dtype, shape):
    return (tensor.type == dtype and len(tensor.shape) == len(shape)
            and (not isinstance(tensor.shape[0], int) or tensor.shape[0] == 1)
            and tensor.shape[1:] == shape[1:])


def import_onnx(source, output):
    path, window = source.path, source.window_seconds
    if path.suffix.lower() != ".onnx" or not valid_window(window):
        raise ValueError("Expected a .onnx file and a supported window length in seconds")
    sidecar = path.with_name(f"{path.name}.json")
    try:
        metadata = read(sidecar)
        features = validate_features(metadata.get("ordered_features") if isinstance(metadata, dict) else None)
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid model metadata sidecar {sidecar}: {error}") from error
    model_bytes = path.read_bytes()
    onnx.checker.check_model(model_bytes)
    runtime = session(model_bytes)
    inputs = runtime.get_inputs()
    outputs = {tensor.name: tensor for tensor in runtime.get_outputs()}
    if (len(inputs) != 1 or inputs[0].name != INPUT_NAME
            or not check_tensor(inputs[0], "tensor(float)", [1, len(features)])):
        raise ValueError(f"Expected ONNX input features as float32 [batch, {len(features)}]")
    if (set(outputs) != set(OUTPUTS.values())
            or not check_tensor(outputs["label"], "tensor(int64)", [1])
            or not check_tensor(outputs["probabilities"], "tensor(float)", [1, len(LABELS)])):
        raise ValueError("Expected ONNX outputs label as int64 [batch] and probabilities as float32 [batch, 3]")
    # Match the app's batch size. ONNX files may declare a fixed batch of one.
    example = dict(zip(FEATURES, [9.8, .4, 1.6, 8.9, .1, .05, .3, .01, 40., 2., 10., 35.]))
    complete = np.array([example[name] for name in features], dtype=np.float32)
    values = np.concatenate([complete[None, :], missing_inputs(complete, features)])
    labels, probabilities = [], []
    for index, vector in enumerate(values):
        label, probs = runtime.run(list(OUTPUTS.values()), {INPUT_NAME: vector[None, :]})
        if (label.shape != (1,) or not 0 <= label[0] < len(LABELS)
                or probs.shape != (1, len(LABELS)) or not np.isfinite(probs).all()
                or not ((0 <= probs) & (probs <= 1)).all()
                or not np.isclose(probs.sum(), 1., rtol=RTOL, atol=ATOL)):
            raise ValueError(f"Invalid ONNX prediction for smoke probe {index + 1}")
        labels.append(label[0])
        probabilities.append(probs[0])
    stem = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")[:48] or "model"
    content_hash = hashlib.sha256(model_bytes).hexdigest()[:16]
    model = descriptor(f"onnx-{stem}-w{window}-{content_hash}", f"{path.stem} · {window}s", window, features)
    model.update(source_file=path.name, verification="smoke")
    return save_model(output, model, model_bytes, rows(values, labels, probabilities))


@contextmanager
def bundle_lock(path):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            # Windows permits locking a byte beyond the end of the file.
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def publish(staged, output):
    for directory in ("models", "fixtures"):
        target = output / directory
        if target.is_symlink():
            raise ValueError(f"Bundle directory cannot be a symlink: {target}")
        target.mkdir(exist_ok=True)
    # From this point an interrupted publication leaves no completion marker.
    (output / "manifest.json").unlink(missing_ok=True)
    for directory, pattern in (("models", "*.onnx"), ("fixtures", "*.json")):
        target = output / directory
        staged_files = {path.name: path for path in (staged / directory).iterdir()}
        for name, path in staged_files.items():
            path.replace(target / name)
        for path in target.glob(pattern):
            if path.name not in staged_files and (path.is_file() or path.is_symlink()):
                path.unlink()
    (staged / "manifest.json").replace(output / "manifest.json")


def prepare(sources, output):
    output = Path(output).resolve()
    if not sources:
        raise ValueError("Supply at least one run ID, run directory, or ONNX file")
    for source in sources:
        path = source.path if isinstance(source, ModelFile) else source
        if path.resolve().is_relative_to(output) or output.is_relative_to(path.resolve()):
            raise ValueError(f"Bundle output must be separate from its source: {path}")

    work = output / ".prepare"
    if work.is_symlink():
        raise ValueError(f"Preparation directory cannot be a symlink: {work}")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bundle-", dir=work) as directory:
        staged = Path(directory)
        (staged / "models").mkdir()
        (staged / "fixtures").mkdir()
        models, environments = [], {}
        for source in sources:
            try:
                if isinstance(source, ModelFile):
                    models.append(import_onnx(source, staged))
                else:
                    run = source.resolve()
                    if not RUN_ID.fullmatch(run.name):
                        raise ValueError("Run directory must be named after its Sydney V2 run ID")
                    if run.name in environments:
                        raise ValueError(f"Duplicate run ID: {run.name}")
                    reconstructed, environments[run.name] = reconstruct_v2(run, staged)
                    models.extend(reconstructed)
            except Exception as error:
                location = source.path if isinstance(source, ModelFile) else source
                raise ValueError(f"{location}: {error}") from error
        write(staged / "manifest.json", {"schema_version": 2, "models": models,
            "maximum_window_seconds": max(model["window_seconds"] for model in models),
            "run_environments": environments,
            "export_environment": {"python": platform.python_version(),
                **numerical_versions(),
                **{name: importlib.metadata.version(name) for name in
                   ["onnx", "onnxruntime", "skl2onnx", "onnxmltools"]}}})
        with bundle_lock(work / "publish.lock"):
            publish(staged, output)
    print(f"Complete: {output / 'manifest.json'}", flush=True)


class AddSource(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        sources = getattr(namespace, self.dest, None) or []
        sources.append((option_string, values))
        setattr(namespace, self.dest, sources)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", action=AddSource, dest="sources", metavar="ID",
                        help="completed Sydney V2 run under --runs-dir (repeatable)")
    parser.add_argument("--v2-run", action=AddSource, dest="sources", metavar="PATH",
                        help="path to a completed Sydney V2 run directory (repeatable)")
    parser.add_argument("--model", action=AddSource, dest="sources", nargs=2,
                        metavar=("PATH", "WINDOW_SECONDS"),
                        help="standalone ONNX file with a PATH.json feature sidecar (repeatable)")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="directory containing saved runs")
    parser.add_argument("--output", type=Path, default=APP / "assets/sydney")
    args = parser.parse_args(argv)
    if not args.sources:
        parser.error("Supply at least one --run-id, --v2-run, or --model")
    sources = []
    runs_dir = args.runs_dir.resolve()
    for option, value in args.sources:
        if option == "--run-id":
            if not RUN_ID.fullmatch(value):
                parser.error(f"Invalid Sydney V2 run ID: {value}")
            path = runs_dir / value
            if path.resolve() != path:
                parser.error(f"Run ID must resolve directly under --runs-dir: {value}")
            sources.append(path)
        elif option == "--v2-run":
            sources.append(Path(value))
        else:
            try:
                window = int(value[1])
                if not valid_window(window):
                    raise ValueError
            except ValueError:
                parser.error(f"--model WINDOW_SECONDS must be an integer from 1 to {MAX_WINDOW_SECONDS}")
            sources.append(ModelFile(Path(value[0]), window))
    return sources, args.output


def main():
    sources, output = parse_args()
    try:
        prepare(sources, output)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Model preparation failed: {error}") from error


if __name__ == "__main__":
    main()
