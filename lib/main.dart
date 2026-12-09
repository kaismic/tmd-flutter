import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:flutter_activity_recognition/flutter_activity_recognition.dart';

import 'detection_orchestrator.dart';
import 'models/classification_model.dart';
import 'models/inference_mode.dart';
import 'models/prediction_entry.dart';
import 'models/transport_state.dart';
import 'widgets/current_state_card.dart';
import 'widgets/history_row.dart';

void main() => runApp(const TransportDetectorApp());

class TransportDetectorApp extends StatefulWidget {
  const TransportDetectorApp({super.key, this.loadCatalogue});
  final Future<ModelCatalogue> Function()? loadCatalogue;

  @override
  State<TransportDetectorApp> createState() => _TransportDetectorAppState();
}

class _TransportDetectorAppState extends State<TransportDetectorApp> {
  late final _catalogue = (widget.loadCatalogue ?? ModelCatalogue.load)();

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Transport Mode Detector',
    debugShowCheckedModeBanner: false,
    theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
    home: FutureBuilder<ModelCatalogue>(
      future: _catalogue,
      builder: (context, snapshot) {
        final catalogue = snapshot.data;
        if (catalogue != null) {
          return DetectorPage(
            createOrchestrator: () =>
                DetectionOrchestrator(catalogue: catalogue),
          );
        }
        return Scaffold(
          appBar: AppBar(title: const Text('Transport Detector')),
          body: Center(
            child: snapshot.hasError
                ? const Padding(
                    padding: EdgeInsets.all(16),
                    child: Text(
                      'Model assets could not be loaded. Prepare the model '
                      'bundle and rebuild the app.',
                      textAlign: TextAlign.center,
                    ),
                  )
                : const CircularProgressIndicator(),
          ),
        );
      },
    ),
  );
}

class DetectorPage extends StatefulWidget {
  const DetectorPage({super.key, required this.createOrchestrator});
  final DetectionOrchestrator Function() createOrchestrator;
  @override
  State<DetectorPage> createState() => _DetectorPageState();
}

class _DetectorPageState extends State<DetectorPage> {
  late final _orchestrator = widget.createOrchestrator();
  StreamSubscription<TransportState>? _subscription;
  TransportState _state = TransportState.idle;
  final List<PredictionEntry> _history = [];
  static const _maxHistory = 10;
  bool _toggling = false;

  @override
  void initState() {
    super.initState();
    _state = _orchestrator.currentState;
    _subscription = _orchestrator.stateStream.listen((state) {
      if (!mounted) return;
      setState(() {
        _state = state;
        if (state.isRunning &&
            state.message == null &&
            (state.activityType != ActivityType.IN_VEHICLE ||
                state.hasPrediction)) {
          _history.insert(0, PredictionEntry(state));
          if (_history.length > _maxHistory) _history.removeLast();
        }
      });
    });
  }

  @override
  void dispose() {
    unawaited(_subscription?.cancel());
    unawaited(_orchestrator.dispose());
    super.dispose();
  }

  Future<void> _toggle() async {
    setState(() => _toggling = true);
    try {
      if (_orchestrator.running) {
        await _orchestrator.stop();
      } else {
        await _orchestrator.start();
      }
    } finally {
      if (mounted) setState(() => _toggling = false);
    }
  }

  Future<void> _showModelPicker() async {
    final selected = await showDialog<ClassificationModel>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Select Model'),
        content: SizedBox(
          width: double.maxFinite,
          child: ListView(
            shrinkWrap: true,
            children: [
              for (final model in _orchestrator.catalogue.models)
                ListTile(
                  key: ValueKey(model.id),
                  title: Text(model.name),
                  subtitle: Text(model.source),
                  selected: model.id == _orchestrator.selectedModel.id,
                  trailing: model.id == _orchestrator.selectedModel.id
                      ? const Icon(Icons.check)
                      : null,
                  onTap: () => Navigator.pop(context, model),
                ),
            ],
          ),
        ),
      ),
    );
    if (selected != null && mounted) {
      setState(() => _orchestrator.setSelectedModel(selected));
    }
  }

  Future<void> _showInferenceModePicker() async {
    final selected = await showDialog<InferenceMode>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Select Inference Mode'),
        content: SizedBox(
          width: double.maxFinite,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              for (final mode in InferenceMode.values)
                ListTile(
                  key: ValueKey(mode),
                  title: Text(mode.label),
                  subtitle: Text(mode.description),
                  selected: mode == _orchestrator.inferenceMode,
                  trailing: mode == _orchestrator.inferenceMode
                      ? const Icon(Icons.check)
                      : null,
                  onTap: () => Navigator.pop(context, mode),
                ),
            ],
          ),
        ),
      ),
    );
    if (selected != null && mounted && !_toggling && !_orchestrator.running) {
      setState(() => _orchestrator.setInferenceMode(selected));
    }
  }

  Future<void> _showInferenceIntervalPicker() async {
    final selected = await showDialog<int>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Select Inference Interval'),
        scrollable: true,
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            for (final seconds
                in DetectionOrchestrator.inferenceIntervalOptions)
              ListTile(
                title: Text('$seconds seconds'),
                selected: seconds == _orchestrator.inferenceIntervalSeconds,
                trailing: seconds == _orchestrator.inferenceIntervalSeconds
                    ? const Icon(Icons.check)
                    : null,
                onTap: () => Navigator.pop(context, seconds),
              ),
          ],
        ),
      ),
    );
    if (selected != null && mounted) {
      setState(() => _orchestrator.setInferenceInterval(selected));
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Text('Transport Detector'),
        centerTitle: true,
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Bound the card on small screens; all status details remain scrollable.
              ConstrainedBox(
                constraints: BoxConstraints(
                  maxHeight: MediaQuery.sizeOf(context).height * 0.32,
                ),
                child: SingleChildScrollView(child: CurrentStateCard(_state)),
              ),
              const SizedBox(height: 16),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text('Prediction History', style: theme.textTheme.titleSmall),
                  if (_history.isNotEmpty)
                    Text('${_history.length}/$_maxHistory'),
                ],
              ),
              const SizedBox(height: 8),
              Expanded(
                child: _history.isEmpty
                    ? Center(
                        child: Text(
                          _orchestrator.running
                              ? 'Waiting for first prediction…'
                              : 'Press Start to begin',
                        ),
                      )
                    : ListView.separated(
                        itemCount: _history.length,
                        separatorBuilder: (_, _) => const Divider(height: 1),
                        itemBuilder: (_, i) => HistoryRow(_history[i]),
                      ),
              ),
              Tooltip(
                message: _orchestrator.running
                    ? 'Stop detection to change inference mode'
                    : 'Choose how detection starts',
                child: OutlinedButton.icon(
                  key: const ValueKey('inference-mode-selector'),
                  onPressed: _toggling || _orchestrator.running
                      ? null
                      : _showInferenceModePicker,
                  icon: const Icon(Icons.route),
                  label: Text(
                    'Inference: ${_orchestrator.inferenceMode.label}',
                    textAlign: TextAlign.center,
                  ),
                ),
              ),
              const SizedBox(height: 8),
              OutlinedButton.icon(
                onPressed: _showInferenceIntervalPicker,
                icon: const Icon(Icons.timer_outlined),
                label: Text(
                  'Inference interval: ${_orchestrator.inferenceIntervalSeconds} s',
                ),
              ),
              const SizedBox(height: 8),
              OutlinedButton.icon(
                onPressed: _showModelPicker,
                icon: const Icon(Icons.tune),
                label: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      'Selected: ${_orchestrator.selectedModel.name}',
                      textAlign: TextAlign.center,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    Text(
                      _orchestrator.selectedModel.source,
                      style: theme.textTheme.labelSmall,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              FilledButton.icon(
                onPressed: _toggling ? null : _toggle,
                icon: Icon(
                  _orchestrator.running ? Icons.stop : Icons.play_arrow,
                ),
                label: Text(
                  _orchestrator.running ? 'Stop Detection' : 'Start Detection',
                ),
                style: FilledButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 16),
                  backgroundColor: _orchestrator.running
                      ? theme.colorScheme.error
                      : null,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
