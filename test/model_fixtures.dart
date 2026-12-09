import 'package:tmd_prototype/models/classification_model.dart';

Map<String, Object> modelEntry(String id, int window, {String? sourceRun}) => {
  'id': id,
  'name': 'Test model $id',
  'window_seconds': window,
  if (sourceRun != null) 'source_run': sourceRun else 'source_file': '$id.onnx',
  'asset': 'models/$id.onnx',
  'fixture_asset': 'fixtures/$id.json',
  'ordered_features': sydneyFeatureNames,
  'labels': vehicleModelLabels,
  'input': {
    'name': modelInputName,
    'dtype': 'float32',
    'shape': [1, sydneyFeatureNames.length],
  },
  'outputs': {
    'label': modelLabelOutput,
    'probabilities': modelProbabilitiesOutput,
  },
};

Map<String, Object> modelManifest(
  List<Map<String, Object>> models,
  int maximum,
) => {'schema_version': 2, 'models': models, 'maximum_window_seconds': maximum};

final testCatalogue = ModelCatalogue.fromJson(
  modelManifest([
    modelEntry('a', 100, sourceRun: 'run-a'),
    modelEntry('b', 100, sourceRun: 'run-b'),
    modelEntry('c', 120, sourceRun: 'run-b'),
    modelEntry('d', 120),
    modelEntry('e', 140),
  ], 140),
);
