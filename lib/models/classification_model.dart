import 'dart:convert';

import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/services.dart';

import '../feature_extractor.dart';

const vehicleModelLabels = ['bus', 'car', 'train'];
const modelInputName = 'features';
const modelLabelOutput = 'label';
const modelProbabilitiesOutput = 'probabilities';

class ClassificationModel {
  const ClassificationModel._({
    required this.id,
    required this.name,
    required this.source,
    required this.windowSeconds,
    required this.asset,
    required this.fixtureAsset,
    required this.featureNames,
  });

  final String id;
  final String name;
  final String source;
  final int windowSeconds;
  final String asset;
  final String fixtureAsset;
  final List<String> featureNames;
  Duration get windowDuration => Duration(seconds: windowSeconds);
  List<String> get labels => vehicleModelLabels;
}

class ModelCatalogue {
  const ModelCatalogue._(this.models, this.maximumDuration);

  static const _directory = 'assets/sydney';
  static const _maxExactWindowSeconds =
      9007199254740991 ~/ Duration.microsecondsPerSecond;
  static final _modelId = RegExp(r'^[A-Za-z0-9][A-Za-z0-9_-]*$');
  final List<ClassificationModel> models;
  final Duration maximumDuration;
  ClassificationModel get defaultModel => models.first;

  static Future<ModelCatalogue> load({AssetBundle? bundle}) async {
    final assets = bundle ?? rootBundle;
    final catalogue = ModelCatalogue.fromJson(
      jsonDecode(await assets.loadString('$_directory/manifest.json')),
    );
    final manifest = await AssetManifest.loadFromAssetBundle(assets);
    final available = manifest.listAssets().toSet();
    for (final model in catalogue.models) {
      for (final path in [model.asset, model.fixtureAsset]) {
        if (!available.contains(path)) {
          throw FormatException('Missing model bundle asset: $path');
        }
      }
    }
    return catalogue;
  }

  factory ModelCatalogue.fromJson(Object? manifest) {
    if (manifest is! Map || manifest['schema_version'] != 2) {
      throw const FormatException('Unsupported model manifest version');
    }
    final entries = manifest['models'];
    if (entries is! List || entries.isEmpty) {
      throw const FormatException('The model bundle is empty');
    }
    final models = <ClassificationModel>[];
    final ids = <String>{};
    var maximumWindow = 0;
    for (final entry in entries) {
      if (entry is! Map) {
        throw const FormatException('Invalid model entry');
      }
      final id = entry['id'];
      if (id is! String || !_modelId.hasMatch(id) || !ids.add(id)) {
        throw FormatException('Invalid or duplicate model ID: $id');
      }
      final name = entry['name'];
      final window = entry['window_seconds'];
      final sourceRun = entry['source_run'];
      final sourceFile = entry['source_file'];
      final source = sourceRun ?? sourceFile;
      final asset = 'models/$id.onnx';
      final fixture = 'fixtures/$id.json';
      if (name is! String ||
          name.trim().isEmpty ||
          window is! int ||
          window <= 0 ||
          window > _maxExactWindowSeconds ||
          source is! String ||
          source.trim().isEmpty ||
          (sourceRun != null && sourceFile != null) ||
          entry['asset'] != asset ||
          entry['fixture_asset'] != fixture) {
        throw FormatException('Invalid model metadata for $id');
      }
      final featureNames = _checkContract(entry, id);
      models.add(
        ClassificationModel._(
          id: id,
          name: name,
          source: source,
          windowSeconds: window,
          asset: '$_directory/$asset',
          fixtureAsset: '$_directory/$fixture',
          featureNames: featureNames,
        ),
      );
      if (window > maximumWindow) maximumWindow = window;
    }
    if (manifest['maximum_window_seconds'] != maximumWindow) {
      throw const FormatException('Invalid maximum window in model manifest');
    }
    return ModelCatalogue._(
      List.unmodifiable(models),
      Duration(seconds: maximumWindow),
    );
  }

  static List<String> _checkContract(Map entry, String id) {
    final features = entry['ordered_features'];
    final labels = entry['labels'];
    final input = entry['input'];
    final outputs = entry['outputs'];
    if (features is! List ||
        features.any((name) => name is! String) ||
        !FeatureExtractor.supports(features.cast<String>()) ||
        labels is! List ||
        !listEquals(labels, vehicleModelLabels) ||
        input is! Map ||
        input['name'] != modelInputName ||
        input['dtype'] != 'float32' ||
        input['shape'] is! List ||
        !listEquals(input['shape'] as List, [1, features.length]) ||
        outputs is! Map ||
        outputs['label'] != modelLabelOutput ||
        outputs['probabilities'] != modelProbabilitiesOutput) {
      throw FormatException('Model contract mismatch for $id');
    }
    return List<String>.unmodifiable(features.cast<String>());
  }
}
