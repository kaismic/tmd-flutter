import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tmd_prototype/main.dart';
import 'package:tmd_prototype/models/inference_mode.dart';
import 'package:tmd_prototype/models/prediction_entry.dart';
import 'package:tmd_prototype/models/transport_state.dart';
import 'package:tmd_prototype/sensor_buffer.dart';
import 'package:tmd_prototype/widgets/current_state_card.dart';
import 'package:tmd_prototype/widgets/history_row.dart';

import 'fakes.dart';
import 'model_fixtures.dart';

TransportState prediction({int seconds = 1}) {
  final buffer = SensorBuffer(retention: testCatalogue.maximumDuration);
  final window = buffer.snapshot(
    testCatalogue.defaultModel,
    Duration(seconds: seconds),
  );
  return TransportState.vehicle(
    VehicleInference(
      window: window,
      collectionId: 1,
      vehicleMode: VehicleMode.train,
      confidence: .85,
    ),
  );
}

void main() {
  testWidgets(
    'inference selector starts ONNX directly and locks the mode until stopped',
    (tester) async {
      var now = Duration.zero;
      final h = Harness(
        () => now,
        permission: () async =>
            throw StateError('Must not request activity permission'),
      );
      await tester.pumpWidget(
        MaterialApp(
          home: DetectorPage(createOrchestrator: () => h.orchestrator),
        ),
      );
      expect(
        find.text('Inference: Activity recognition first'),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const ValueKey('inference-mode-selector')));
      await tester.pumpAndSettle();
      expect(
        find.text(InferenceMode.activityRecognitionFirst.description),
        findsOneWidget,
      );
      expect(find.text(InferenceMode.alwaysOnnx.description), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey(InferenceMode.alwaysOnnx)));
      await tester.pumpAndSettle();
      expect(find.text('Inference: Always use ONNX'), findsOneWidget);
      await tester.tap(find.text('Start Detection'));
      await tester.pump();
      expect(h.sensors.starts, 1);
      expect(h.activities.hasListener, isFalse);
      final selector = find.byKey(const ValueKey('inference-mode-selector'));
      expect(tester.widget<OutlinedButton>(selector).onPressed, isNull);
      h.sensors.sample();
      now = const Duration(seconds: 5);
      await tester.pump(const Duration(seconds: 5));
      await tester.pump();
      expect(h.orchestrator.currentState.label, 'Car');
      expect(find.textContaining('Warm-up incomplete'), findsWidgets);
      await tester.tap(find.text('Stop Detection'));
      await tester.pump();
      expect(tester.widget<OutlinedButton>(selector).onPressed, isNotNull);
      expect(find.text('Inference: Always use ONNX'), findsOneWidget);
      await tester.pumpWidget(const SizedBox());
      await tester.pump();
      await h.activities.close();
    },
  );

  testWidgets('interval picker offers the supported choices and applies them', (
    tester,
  ) async {
    var now = Duration.zero;
    final h = Harness(() => now, inferenceMode: InferenceMode.alwaysOnnx);
    await tester.pumpWidget(
      MaterialApp(home: DetectorPage(createOrchestrator: () => h.orchestrator)),
    );
    await tester.tap(find.text('Inference interval: 5 s'));
    await tester.pumpAndSettle();
    expect(find.byType(ListTile), findsNWidgets(5));
    for (final seconds in [5, 10, 15, 30, 60]) {
      expect(find.text('$seconds seconds'), findsOneWidget);
    }
    await tester.tap(find.text('10 seconds'));
    await tester.pumpAndSettle();
    expect(find.text('Inference interval: 10 s'), findsOneWidget);
    await tester.tap(find.text('Start Detection'));
    await tester.pump();
    h.sensors.sample();
    now = const Duration(seconds: 5);
    await tester.pump(const Duration(seconds: 5));
    expect(h.classifier.predictions, isEmpty);
    now = const Duration(seconds: 10);
    await tester.pump(const Duration(seconds: 5));
    expect(h.classifier.predictions.length, 1);
    await tester.tap(find.text('Stop Detection'));
    await tester.pump();
    expect(find.text('Inference interval: 10 s'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
    await tester.pump();
    await h.activities.close();
  });

  testWidgets(
    'early result shows mode, confidence, identity, progress and coverage',
    (tester) async {
      final state = prediction();
      await tester.pumpWidget(
        MaterialApp(home: Scaffold(body: CurrentStateCard(state))),
      );
      expect(find.text('Train'), findsOneWidget);
      expect(find.text('85%'), findsOneWidget);
      expect(find.text(testCatalogue.defaultModel.name), findsOneWidget);
      expect(find.text(testCatalogue.defaultModel.source), findsOneWidget);
      expect(find.text('Warm-up incomplete · 1/100s'), findsOneWidget);
      expect(find.textContaining('magnetometer: no readings'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('history preserves early prediction and model identity', (
    tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(body: HistoryRow(PredictionEntry(prediction()))),
      ),
    );
    expect(find.text('Train'), findsOneWidget);
    expect(find.text('85%'), findsOneWidget);
    expect(find.text('Warm-up incomplete · 1/100s'), findsOneWidget);
    expect(find.text(testCatalogue.defaultModel.name), findsOneWidget);
    expect(find.text(testCatalogue.defaultModel.source), findsOneWidget);
  });

  testWidgets(
    'Mixed model picker reaches the last model and updates selection',
    (tester) async {
      final h = Harness(() => Duration.zero);
      await tester.pumpWidget(
        MaterialApp(
          home: DetectorPage(createOrchestrator: () => h.orchestrator),
        ),
      );
      await tester.tap(find.textContaining('Selected:'));
      await tester.pumpAndSettle();
      expect(find.text('Select Model'), findsOneWidget);
      final last = find.byKey(ValueKey(testCatalogue.models.last.id));
      await tester.scrollUntilVisible(
        last,
        300,
        scrollable: find.byType(Scrollable).last,
      );
      await tester.tap(last);
      await tester.pumpAndSettle();
      expect(h.orchestrator.selectedModel.id, testCatalogue.models.last.id);
      expect(
        find.text('Selected: ${testCatalogue.models.last.name}'),
        findsOneWidget,
      );
      await tester.pumpWidget(const SizedBox());
      await tester.pump();
      await h.activities.close();
    },
  );

  testWidgets(
    'early predictions enter history and remain limited to ten entries',
    (tester) async {
      var now = Duration.zero;
      final h = Harness(() => now);
      await tester.pumpWidget(
        MaterialApp(
          home: DetectorPage(createOrchestrator: () => h.orchestrator),
        ),
      );
      await tester.tap(find.text('Start Detection'));
      await tester.pump();
      h.vehicle();
      await tester.pump();
      h.sensors.sample();
      for (var i = 1; i <= 12; i++) {
        now = Duration(seconds: i * 5);
        await tester.pump(const Duration(seconds: 5));
        await tester.pump();
      }
      expect(find.text('10/10'), findsOneWidget);
      expect(find.textContaining('Warm-up incomplete'), findsWidgets);
      expect(h.classifier.predictions.length, 12);
      await tester.pumpWidget(const SizedBox());
      await tester.pump();
      await h.activities.close();
    },
  );

  for (final mode in InferenceMode.values) {
    testWidgets('narrow screen accommodates ${mode.label} without overflow', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(320, 640);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final h = Harness(
        () => const Duration(seconds: 100),
        inferenceMode: mode,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: DetectorPage(createOrchestrator: () => h.orchestrator),
        ),
      );
      await tester.tap(find.text('Start Detection'));
      await tester.pump();
      h.vehicle();
      await tester.pump();
      await tester.pump(const Duration(seconds: 5));
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox());
      await tester.pump();
      await h.activities.close();
    });
  }
}
