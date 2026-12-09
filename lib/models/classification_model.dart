/// Ordered, unscaled float32 input contract for Sydney V2.
const sydneyFeatureNames = [
  'accelerometer#mean',
  'accelerometer#standard_deviation',
  'accelerometer#range',
  'accelerometer#minimum',
  'gyroscope#mean',
  'gyroscope#standard_deviation',
  'gyroscope#range',
  'gyroscope#minimum',
  'magnetometer#standard_deviation',
  'magnetometer#range',
  'magnetometer#minimum',
];

class ClassificationModel {
  const ClassificationModel({required this.windowSeconds, required this.seed});
  final String sourceRun = '20261104T005620Z-3b08cd99';
  final int windowSeconds;
  final int seed;
  String get id => 'sydney-v2-w$windowSeconds-s$seed';
  String get name => 'Sydney V2 · ${windowSeconds}s · seed $seed';
  String get asset => 'assets/sydney/models/$id.onnx';
  Duration get windowDuration => Duration(seconds: windowSeconds);
  List<String> get featureNames => sydneyFeatureNames;
  List<String> get labels => const ['bus', 'car', 'train'];

  static final values = List<ClassificationModel>.unmodifiable([
    for (final seconds in [100, 120, 140])
      for (final seed in [42, 43, 44])
        ClassificationModel(windowSeconds: seconds, seed: seed),
  ]);
  static ClassificationModel get defaultModel => values.first;
  static Duration get maximumDuration =>
      values.map((m) => m.windowDuration).reduce((a, b) => a > b ? a : b);
}
