# GADS Architecture Overview

## System Components

The Graphical Anomaly Detection System consists of three main components working together:

### 1. Test Generation Framework (`gads/gen/`)
- **Purpose**: Generate synthetic graphics scenes with controlled anomaly injection
- **Technology**: pygame + numpy for rendering and post-processing
- **Output**: Frame sequences + ground truth JSONL files

### 2. Detection Service (`gads/detect/`)
- **Purpose**: Real-time anomaly detection from frame streams
- **Technology**: Heuristic algorithms + optional lightweight ML
- **Output**: Detection events JSONL + screenshots

### 3. Evaluation & UI (`gads/eval/` + `gads/ui/`)
- **Purpose**: Compare detections vs ground truth, visualize results
- **Technology**: Python scoring + web-based visualization
- **Output**: Metrics reports + interactive timeline viewer

## Data Flow Architecture

```mermaid
graph TD
    A[Config YAML] --> B[Test Generator]
    B --> C[Synthetic Frames]
    B --> D[Ground Truth JSONL]
    
    C --> E[Detection Pipeline]
    E --> F[Heuristic Detectors]
    E --> G[Optional ML Models]
    
    F --> H[Detection Events JSONL]
    G --> H
    H --> I[Event Screenshots]
    
    D --> J[Evaluation System]
    H --> J
    J --> K[Metrics JSON]
    J --> L[Performance Reports]
    
    K --> M[Web UI]
    L --> M
    I --> M
    C --> M
```

## Component Details

### Test Generation Pipeline
```mermaid
graph LR
    A[Scene Setup] --> B[Base Rendering]
    B --> C[Anomaly Injection]
    C --> D[Frame Output]
    C --> E[Ground Truth Log]
```

### Detection Pipeline
```mermaid
graph LR
    A[Frame Input] --> B[Preprocessing]
    B --> C[Feature Extraction]
    C --> D[Heuristic Analysis]
    C --> E[ML Inference]
    D --> F[Event Classification]
    E --> F
    F --> G[Output Logging]
```

## Key Design Decisions

1. **pygame + numpy**: Chosen for simplicity and direct pixel manipulation for anomaly injection
2. **Heuristic-first approach**: Fast, explainable detectors before ML complexity
3. **JSONL format**: Streaming-friendly event logging
4. **Modular architecture**: Each component can be developed and tested independently
5. **Configuration-driven**: YAML configs for reproducible experiments

## Performance Targets

- **Generation**: Real-time 60fps at 1080p
- **Detection**: <8ms per frame processing overhead
- **Memory**: Minimal frame buffering (4-frame stack max)
- **Storage**: Efficient JSONL + PNG screenshot storage

## Anomaly Classes Implementation Priority

### Phase 1 (MVP)
- Black/white screen detection (luminance variance)
- Frame freeze detection (SSIM comparison)
- Basic tearing detection (edge discontinuity)

### Phase 2 (Extended)
- UI scaling artifacts
- Missing texture detection
- Performance jank classification
- Z-fighting detection

### Phase 3 (Advanced)
- Temporal pattern analysis
- Multi-frame anomaly correlation
- Severity scoring refinement