import 'dart:math';
import 'dart:typed_data';
import 'models/sensor_reading.dart';

enum _Statistic {
  mean('mean'),
  standardDeviation('standard_deviation'),
  range('range'),
  minimum('minimum');

  const _Statistic(this.key);
  final String key;
}

class FeatureExtractor {
  static final _featuresByName = {
    for (final sensor in SensorKind.values)
      for (final statistic in _Statistic.values)
        '${sensor.name}#${statistic.key}': (
          sensor: sensor,
          statistic: statistic,
        ),
  };

  static bool supports(List<String> orderedFeatures) {
    final names = orderedFeatures.toSet();
    if (names.length != orderedFeatures.length ||
        !names.every(_featuresByName.containsKey)) {
      return false;
    }
    return {for (final name in names) _featuresByName[name]!.sensor}.length ==
        SensorKind.values.length;
  }

  /// First finite vector at each timestamp, population std, float32 rounding.
  /// Missing sensors produce NaNs for the model's fitted imputer. No time padding.
  static List<double> extract(
    Map<SensorKind, List<SensorReading>> window,
    List<String> orderedFeatures,
  ) {
    final stats = {
      for (final sensor in SensorKind.values)
        sensor: _statistics(window[sensor] ?? const []),
    };
    return List.unmodifiable(
      Float32List.fromList([
        for (final feature in orderedFeatures.map(
          (name) => _featuresByName[name]!,
        ))
          stats[feature.sensor]?[feature.statistic] ?? double.nan,
      ]),
    );
  }

  static Map<_Statistic, double>? _statistics(List<SensorReading> readings) {
    final seen = <Duration>{};
    final values = [
      for (final r in readings)
        if (r.isFinite && seen.add(r.timestamp))
          sqrt(r.x * r.x + r.y * r.y + r.z * r.z),
    ];
    if (values.isEmpty) return null;
    final mean = values.reduce((a, b) => a + b) / values.length;
    final variance =
        values.fold<double>(0, (s, x) => s + (x - mean) * (x - mean)) /
        values.length;
    final low = values.reduce(min), high = values.reduce(max);
    return {
      _Statistic.mean: mean,
      _Statistic.standardDeviation: sqrt(variance),
      _Statistic.range: high - low,
      _Statistic.minimum: low,
    };
  }
}
