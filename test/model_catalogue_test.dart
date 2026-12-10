import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tmd_prototype/main.dart';
import 'package:tmd_prototype/models/classification_model.dart';
import 'package:tmd_prototype/models/sensor_reading.dart';
import 'package:tmd_prototype/sensor_buffer.dart';

import 'model_fixtures.dart';

class TestModelAssets extends CachingAssetBundle {
  TestModelAssets(this.manifest, this.files);

  final Object manifest;
  final List<String> files;
  int catalogueLoads = 0;

  @override
  Future<ByteData> load(String key) async {
    if (key == 'AssetManifest.bin') {
      return const StandardMessageCodec().encodeMessage({
        for (final file in files)
          file: [
            {'asset': file},
          ],
      })!;
    }
    expect(key, 'assets/sydney/manifest.json');
    catalogueLoads++;
    return ByteData.sublistView(
      Uint8List.fromList(utf8.encode(jsonEncode(manifest))),
    );
  }
}

void main() {
  final entries = [
    modelEntry('long', 180),
    modelEntry(
      'short',
      25,
      sourceRun: 'run-short',
      features: threeFeatureNames,
    ),
  ];
  final manifest = modelManifest(entries, 180);
  final files = [
    for (final entry in entries)
      for (final path in [entry['asset'], entry['fixture_asset']])
        'assets/sydney/$path',
  ];

  test(
    'mixed catalogue preserves manifest order and uses the maximum window',
    () {
      final catalogue = ModelCatalogue.fromJson(manifest);
      expect(catalogue.defaultModel.id, 'long');
      expect(catalogue.defaultModel.source, 'long.onnx');
      expect(catalogue.defaultModel.featureNames, sydneyFeatureNames);
      expect(catalogue.models.last.featureNames, threeFeatureNames);
      expect(
        () => catalogue.models.last.featureNames.clear(),
        throwsUnsupportedError,
      );
      expect(catalogue.maximumDuration, const Duration(seconds: 180));
      expect(() => catalogue.models.clear(), throwsUnsupportedError);
      final buffer = SensorBuffer(retention: catalogue.maximumDuration);
      buffer.add(
        SensorKind.accelerometer,
        const SensorReading(Duration.zero, 2, 0, 0),
      );
      final time = const Duration(seconds: 150);
      expect(buffer.snapshot(catalogue.defaultModel, time).hasData, isTrue);
      expect(buffer.snapshot(catalogue.models.last, time).hasData, isFalse);
    },
  );

  test('invalid manifests fail before producing a catalogue', () {
    final entry = entries.first;
    for (final invalid in [
      {'schema_version': 1},
      modelManifest([], 0),
      modelManifest([entry, entry], 180),
      modelManifest([entry], 25),
      modelManifest([
        {...entry, 'window_seconds': 0},
      ], 0),
      modelManifest([
        {...entry, 'asset': '../long.onnx'},
      ], 180),
      modelManifest([
        {
          ...entry,
          'ordered_features': ['wrong'],
        },
      ], 180),
      modelManifest([
        modelEntry(
          'duplicate',
          180,
          features: [...threeFeatureNames, threeFeatureNames.first],
        ),
      ], 180),
      modelManifest([
        modelEntry(
          'missing-sensor',
          180,
          features: [
            'accelerometer#mean',
            'accelerometer#range',
            'magnetometer#mean',
          ],
        ),
      ], 180),
      modelManifest([
        {...entry, 'ordered_features': threeFeatureNames},
      ], 180),
      modelManifest([
        {
          ...entry,
          'labels': ['car', 'bus', 'train'],
        },
      ], 180),
    ]) {
      expect(() => ModelCatalogue.fromJson(invalid), throwsFormatException);
    }
  });

  test('missing packaged model or fixture rejects the catalogue', () async {
    for (final file in files) {
      final assets = TestModelAssets(
        manifest,
        files.where((f) => f != file).toList(),
      );
      await expectLater(
        ModelCatalogue.load(bundle: assets),
        throwsFormatException,
      );
    }
  });

  testWidgets(
    'startup uses the first bundled model and loads the catalogue once',
    (tester) async {
      final assets = TestModelAssets(manifest, files);
      await tester.pumpWidget(
        TransportDetectorApp(
          loadCatalogue: () => ModelCatalogue.load(bundle: assets),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Selected: Test model long'), findsOneWidget);
      await tester.tap(find.text('Selected: Test model long'));
      await tester.pumpAndSettle();
      expect(find.text('run-short'), findsOneWidget);
      await tester.tap(find.text('Test model short'));
      await tester.pumpAndSettle();
      expect(find.text('Selected: Test model short'), findsOneWidget);
      expect(assets.catalogueLoads, 1);
    },
  );

  testWidgets('startup surfaces a preparation error and prevents detection', (
    tester,
  ) async {
    final assets = TestModelAssets(modelManifest([], 0), []);
    await tester.pumpWidget(
      TransportDetectorApp(
        loadCatalogue: () => ModelCatalogue.load(bundle: assets),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.textContaining('Prepare the model bundle'), findsOneWidget);
    expect(find.text('Start Detection'), findsNothing);
  });
}
