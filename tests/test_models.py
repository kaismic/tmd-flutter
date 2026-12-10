import json
import sys
from pathlib import Path
import numpy as np
import onnx
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "tools"))
import prepare_models as prep
from feature_fixtures import cases

LEGACY_FEATURES = [name for name in prep.FEATURES if name != "magnetometer#mean"]
THREE_FEATURES = ["gyroscope#range", "magnetometer#mean", "accelerometer#minimum"]
RUN_PROBABILITIES = np.array([.1, .8, .1], dtype=np.float32)


def test_parity_gate_rejects_labels_and_probabilities():
    with pytest.raises(AssertionError):
        prep.assert_predictions([1], np.array([[.1, .8, .1]]), [0], np.array([[.1, .8, .1]]))
    with pytest.raises(AssertionError):
        prep.assert_predictions([1], np.array([[.1, .7, .2]]), [1], np.array([[.1, .8, .1]]))


def test_source_checksum_gate_rejects_changes(tmp_path):
    (tmp_path / "source.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed source"):
        prep.verify_files(tmp_path, {"source.json": "wrong"})


def test_numpy_fixtures_are_current():
    assert prep.read(APP / "test/fixtures/features.json") == cases()


def assert_bundle_fixtures(output, manifest):
    expected_ids = {model["id"] for model in manifest["models"]}
    assert {model.stem for model in (output / "models").glob("*.onnx")} == expected_ids
    assert {fixture.stem for fixture in (output / "fixtures").glob("*.json")} == expected_ids
    for model in manifest["models"]:
        prep.verify_files(output, {model["asset"]: model["sha256"],
                                  model["fixture_asset"]: model["fixture_sha256"]})
        assert model["labels"] == prep.LABELS
        features = model["ordered_features"]
        assert model["input"]["shape"] == [1, len(features)]
        fixture = prep.read(output / model["fixture_asset"])["rows"]
        assert any(all(v is None for v in row["input"]) for row in fixture)
        runtime = prep.session((output / model["asset"]).read_bytes())
        assert runtime.get_inputs()[0].shape[1] == len(features)
        for row in fixture:
            values = np.array([row["input"]], dtype=np.float32)
            labels, probabilities = runtime.run(None, {"features": values})
            prep.assert_predictions(labels, probabilities, [row["label"]], [row["probabilities"]])


def make_run_onnx(path, features, labels, window):
    helper, tensor = onnx.helper, onnx.TensorProto
    graph = helper.make_graph([
        helper.make_node("Shape", ["features"], ["input_shape"], start=0, end=1),
        helper.make_node("Concat", ["input_shape", "class_count"], ["output_shape"], axis=0),
        helper.make_node("Expand", ["predicted_class", "input_shape"], ["label"]),
        helper.make_node("Expand", ["scores", "output_shape"], ["probabilities"]),
    ], "Sydney fixture",
        [helper.make_tensor_value_info("features", tensor.FLOAT, [None, len(features)])],
        [helper.make_tensor_value_info("label", tensor.INT64, [None]),
         helper.make_tensor_value_info("probabilities", tensor.FLOAT, [None, len(labels)])],
        [helper.make_tensor("class_count", tensor.INT64, [1], [len(labels)]),
         helper.make_tensor("predicted_class", tensor.INT64, [1], [1]),
         helper.make_tensor("scores", tensor.FLOAT, [1, len(labels)], RUN_PROBABILITIES)],
    )
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    helper.set_model_props(model, {"feature_names": json.dumps(features), "labels": json.dumps(labels),
                                   "window_seconds": str(window)})
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def make_run(directory, windows, seeds, features=LEGACY_FEATURES):
    config = {
        "windows_seconds": windows, "seeds": seeds, "feature_names": features,
        "labels": dict(zip(prep.LABELS, range(3))), "model_families": ["xgboost", "random_forest"],
        "evaluation_strategy": "session_train_test_split",
    }
    identity = {"configuration": config, "threads": 1,
                "environment": {"python": "training-only", "numpy": "0.0"}}
    prep.write(directory / "identity.json", identity)
    prep.write(directory / "experiment.json", config)
    outer, bundles = [], []
    rng = np.random.default_rng(10)
    labels = np.arange(72) % 3
    values = rng.normal(size=(72, len(features))).astype(np.float32) + labels[:, None]
    values[::5, 1] = np.nan
    frame = pd.DataFrame(values, columns=features)
    frame = frame.assign(session_id=np.repeat(["a", "b", "c", "d"], 18),
                         window_start_ms=np.arange(72) * 2000, label=labels)
    for window in windows:
        frame.assign(window_end_ms=frame.window_start_ms + window * 1000).to_parquet(
            directory / f"features-{window}.parquet")
    for index, seed in enumerate(seeds):
        train_sessions, test_sessions = ["a", "b", "c"], ["d"]
        test = frame[frame.session_id.isin(test_sessions)]
        outer.append({"id": "session-split", "seed": seed, "train_sessions": train_sessions,
                      "test_sessions": test_sessions})
        bundle = f"outer/fold-{index:03d}-seed-{seed}"
        bundles.append(bundle)
        fold = directory / bundle
        winners, predictions, model_names = {}, [], []
        for window in windows:
            family = "random_forest" if window == min(windows) else "xgboost"
            winners[str(window)] = {"params": {"family": family, "n_estimators": 5, "max_depth": 2}}
            model_name = f"model-w{window}.onnx"
            make_run_onnx(fold / model_name, features, config["labels"], window)
            model_names.append(model_name)
            predictions.append(test[["session_id", "window_start_ms"]].assign(
                window_end_ms=test.window_start_ms + window * 1000, window=window, result=str(window),
                prediction=1, **{f"probability_{i}": prob for i, prob in enumerate(RUN_PROBABILITIES)}))
        prep.write(fold / "selection.json", {"seed": seed, "fold": "session-split", "winners": winners})
        pd.concat(predictions).to_parquet(fold / "predictions.parquet")
        prep.write(fold / "complete.json", {"files": {
            name: prep.sha(fold / name) for name in ("selection.json", "predictions.parquet", *model_names)}})
    prep.write(directory / "splits.json", {"outer": outer})
    prep.write(directory / "prepared.json", {"identity": prep.digest(identity), "files": {
        name: prep.sha(directory / name) for name in
        ["experiment.json", "splits.json", *(f"features-{w}.parquet" for w in windows)]}})
    prep.write(directory / "evaluated.json", {
        "prepared": prep.sha(directory / "prepared.json"), "bundles": bundles})
    return directory


def make_onnx(path, input_name="features", width=None, nan_probabilities=False,
              ordered_features=LEGACY_FEATURES):
    helper, tensor = onnx.helper, onnx.TensorProto
    if width is None:
        width = len(ordered_features)
    features = helper.make_tensor_value_info(input_name, tensor.FLOAT, [1, width])
    label = helper.make_tensor_value_info("label", tensor.INT64, [1])
    probabilities = helper.make_tensor_value_info("probabilities", tensor.FLOAT, [1, 3])
    constants = [helper.make_tensor("label", tensor.INT64, [1], [1]),
                 helper.make_tensor("scores", tensor.FLOAT, [1, 3], [.1, .8, .1])]
    if nan_probabilities:
        nodes = [
            helper.make_node("Sub", [input_name, input_name], ["zeros"]),
            helper.make_node("ReduceSum", ["zeros"], ["sum"]),
            helper.make_node("Add", ["scores", "sum"], ["probabilities"]),
        ]
    else:
        nodes = [helper.make_node("Identity", ["scores"], ["probabilities"])]
    graph = helper.make_graph(nodes, "model", [features], [label, probabilities], constants)
    model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 17)])
    path.write_bytes(model.SerializeToString())
    prep.write(path.with_name(f"{path.name}.json"), {"ordered_features": ordered_features})
    return path


def test_ordered_run_and_file_sources(tmp_path):
    first, second = "20261201T000000Z-12345678", "20261202T000000Z-abcd1234"
    sources, output = prep.parse_args([
        "--run-id", first, "--model", "custom model.onnx", "30", "--v2-run", second,
        "--model", "other.onnx", "75", "--runs-dir", str(tmp_path), "--output", "assets",
    ])
    assert sources == [tmp_path / first, prep.ModelFile(Path("custom model.onnx"), 30),
                       Path(second), prep.ModelFile(Path("other.onnx"), 75)]
    assert output == Path("assets")
    for args in ([], ["--run-id", "../wrong"], ["--model", "x.onnx", "0"],
                 ["--model", "x.onnx", str(prep.MAX_WINDOW_SECONDS + 1)]):
        with pytest.raises(SystemExit):
            prep.parse_args(args)


def test_import_runs_and_publish_mixed_and_smaller_bundles(tmp_path):
    first = make_run(tmp_path / "20261201T000000Z-12345678", [90, 30], [13, 3])
    second = make_run(tmp_path / "20261202T000000Z-abcd1234", [30], [3], THREE_FEATURES)
    full_features = prep.FEATURES[::-1]
    standalone = prep.ModelFile(make_onnx(tmp_path / "custom.onnx", ordered_features=full_features), 180)
    output = tmp_path / "assets"

    prep.prepare([first], output)
    manifest = prep.read(output / "manifest.json")
    assert [(model["window_seconds"], model["seed"]) for model in manifest["models"]] == [
        (30, 3), (30, 13), (90, 3), (90, 13)]
    assert {model["family"] for model in manifest["models"]} == {"random_forest", "xgboost"}
    assert all(model["heldout_parity"]["rows"] == 18 and model["training_sessions"]
               for model in manifest["models"])
    assert manifest["run_environments"][first.name] == prep.read(first / "identity.json")["environment"]
    for model in manifest["models"]:
        [fold] = (first / "outer").glob(f"fold-*-seed-{model['seed']}")
        source = fold / f"model-w{model['window_seconds']}.onnx"
        assert (output / model["asset"]).read_bytes() == source.read_bytes()
    assert_bundle_fixtures(output, manifest)

    prep.prepare([first, second], output)
    manifest = prep.read(output / "manifest.json")
    assert manifest["models"][0]["id"] != manifest["models"][-1]["id"]
    assert [model["source_run"] for model in manifest["models"]] == [first.name] * 4 + [second.name]

    prep.prepare([second, standalone, first], output)
    manifest = prep.read(output / "manifest.json")
    assert list(manifest["run_environments"]) == [second.name, first.name]
    assert manifest["maximum_window_seconds"] == 180
    assert manifest["models"][1]["verification"] == "smoke"
    assert manifest["models"][1]["source_file"] == standalone.path.name
    assert [model["ordered_features"] for model in manifest["models"]] == [
        THREE_FEATURES, full_features, *([LEGACY_FEATURES] * 4),
    ]
    fixture = prep.read(output / manifest["models"][1]["fixture_asset"])["rows"]
    assert fixture[0]["input"][:4] == [35., 10., 2., 40.]
    assert any(row["input"][:4] == [None] * 4 and row["input"][4] is not None for row in fixture)
    assert_bundle_fixtures(output, manifest)

    before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="Duplicate model ID"):
        prep.prepare([standalone, standalone], output)
    assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == before

    prep.prepare([standalone], output)
    manifest = prep.read(output / "manifest.json")
    assert len(manifest["models"]) == 1
    assert manifest["run_environments"] == {}
    assert_bundle_fixtures(output, manifest)


@pytest.mark.parametrize(("problem", "message"), [
    ("legacy", "Missing ONNX export.*fresh run ID"),
    ("missing", "No such file"),
    ("checksum", "ONNX export checksum differs"),
    ("feature_names", "ONNX metadata feature_names differs"),
    ("labels", "ONNX metadata labels differs"),
    ("window_seconds", "ONNX metadata window_seconds differs"),
    ("prediction", "Held-out prediction parity failed"),
    ("probability_0", "Held-out prediction parity failed"),
])
def test_invalid_run_model_keeps_previous_bundle(tmp_path, problem, message):
    run = make_run(tmp_path / "20261201T000000Z-12345678", [30, 60], [3], THREE_FEATURES)
    output = tmp_path / "assets"
    prep.prepare([run], output)
    before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}

    fold = run / "outer/fold-000-seed-3"
    model_path = fold / "model-w60.onnx"
    marker_path = fold / "complete.json"
    marker = prep.read(marker_path)
    metadata_changes = {"feature_names": THREE_FEATURES[::-1],
                        "labels": {"bus": 1, "car": 0, "train": 2}, "window_seconds": 30}
    if problem == "legacy":
        del marker["files"][model_path.name]
        model_path.unlink()
    elif problem == "missing":
        model_path.unlink()
    elif problem == "checksum":
        model_path.write_bytes(b"changed")
    elif problem in metadata_changes:
        model = onnx.load(model_path)
        next(prop for prop in model.metadata_props if prop.key == problem).value = json.dumps(metadata_changes[problem])
        onnx.save(model, model_path)
        marker["files"][model_path.name] = prep.sha(model_path)
    else:
        predictions_path = fold / "predictions.parquet"
        predictions = pd.read_parquet(predictions_path)
        predictions.loc[predictions.window == 60, problem] = 0
        predictions.to_parquet(predictions_path)
        marker["files"][predictions_path.name] = prep.sha(predictions_path)
    prep.write(marker_path, marker)

    with pytest.raises(ValueError, match=rf"{run.name}.*model-w60\.onnx.*{message}"):
        prep.prepare([run], output)
    assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(("options", "message"), [
    ({"input_name": "data"}, "input features"),
    ({"width": 10}, "input features"),
    ({"nan_probabilities": True}, "smoke probe 2"),
])
def test_invalid_onnx_contract_or_predictions(tmp_path, options, message):
    source = prep.ModelFile(make_onnx(tmp_path / "bad.onnx", **options), 20)
    output = tmp_path / "assets"
    with pytest.raises(ValueError, match=message):
        prep.prepare([source], output)
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("features", [
    None,
    [*THREE_FEATURES, THREE_FEATURES[0]],
    [*THREE_FEATURES, "magnetometer#median"],
    ["accelerometer#mean", "accelerometer#range", "magnetometer#mean"],
])
def test_requires_sidecar_with_supported_features_for_all_sensors(tmp_path, features):
    model = make_onnx(tmp_path / "bad.onnx")
    sidecar = model.with_name(f"{model.name}.json")
    if features is None:
        sidecar.unlink()
    else:
        prep.write(sidecar, {"ordered_features": features})
    with pytest.raises(ValueError, match="metadata sidecar.*bad.onnx.json"):
        prep.prepare([prep.ModelFile(model, 20)], tmp_path / "assets")


def test_run_errors_include_source_and_reason(tmp_path):
    run = tmp_path / "20261201T000000Z-12345678"
    output = tmp_path / "assets"
    with pytest.raises(ValueError, match=f"{run.name}.*identity.json"):
        prep.prepare([run], output)

    make_run(run, [30], [3])
    (run / "evaluated.json").unlink()
    with pytest.raises(ValueError, match=f"{run.name}.*evaluated.json"):
        prep.prepare([run], output)

    identity = prep.read(run / "identity.json")
    prepared = prep.read(run / "prepared.json")
    identity["configuration"]["labels"] = {"bus": 2, "car": 1, "train": 0}
    prepared["identity"] = prep.digest(identity)
    prep.write(run / "identity.json", identity)
    prep.write(run / "prepared.json", prepared)
    with pytest.raises(ValueError, match=f"{run.name}.*label contract"):
        prep.prepare([run], output)
