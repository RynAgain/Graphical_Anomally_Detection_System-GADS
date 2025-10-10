# GADS Implementation Plan

## Phase 1: Foundation & Test Generation (Items 1-6)

### 1. Set up project structure and dependencies
**Deliverables:**
- Create directory structure matching project statement skeleton
- Set up `requirements.txt` with core dependencies
- Initialize `setup.py` for package installation
- Create basic `__init__.py` files

**Key Dependencies:**
```
pygame>=2.5.0
numpy>=1.24.0
opencv-python>=4.8.0
pyyaml>=6.0
scikit-image>=0.21.0
fastapi>=0.100.0
uvicorn>=0.23.0
flask>=2.3.0
pytest>=7.4.0
```

### 2. Create core project configuration system
**Deliverables:**
- YAML configuration schema definition
- Configuration validation and loading utilities
- Default configuration templates
- Environment variable override support

**Config Structure:**
```yaml
run:
  seed: int
  fps: int
  resolution: [width, height]
  duration_s: float
inject:
  - type: anomaly_code
    start_s: float
    duration_s: float
    params: dict
detect:
  frame_stack: int
  enable_cnn: bool
  thresholds: dict
output_dir: string
```

### 3. Implement basic pygame rendering engine
**Deliverables:**
- Scene rendering framework with deterministic output
- Multi-resolution support (640x360, 1280x720, 1920x1080)
- Basic 3D-like scene elements (background, UI overlay, moving objects)
- Frame timing and pacing control
- Frame export to numpy arrays

**Technical Requirements:**
- Fixed timestep rendering loop
- Deterministic random seed usage
- Memory-efficient frame handling
- Support for headless rendering

### 4. Build anomaly injection framework
**Deliverables:**
- Base anomaly injector interface
- Specific injectors for each anomaly class:
  - Screen tearing (frame splicing)
  - Frame jank/drops (timing manipulation)
  - UI scaling artifacts (region warping)
  - Missing textures (color replacement)
  - Z-fighting simulation (depth perturbation)
  - Black/white screen (color override)

**Technical Requirements:**
- Numpy-based post-processing effects
- Parameterizable anomaly intensity
- Temporal control (start/end timing)
- Non-destructive frame modification

### 5. Create ground truth logging system
**Deliverables:**
- JSONL event logging with schema validation
- Timestamp synchronization with frame indices
- Anomaly parameter serialization
- Event severity classification

**Event Schema:**
```json
{
  "t": 12.384,
  "type": "PERF_JANK",
  "severity": "med",
  "params": {"drop_ratio": 0.3},
  "frame_start": 744,
  "frame_end": 864
}
```

### 6. Implement test generation runner with timing control
**Deliverables:**
- Main runner script with CLI interface
- Configuration-driven test execution
- Progress monitoring and logging
- Output directory management
- Frame sequence export (PNG or numpy)

## Phase 2: Detection System (Items 7-9)

### 7. Build detection pipeline foundation
**Deliverables:**
- Frame preprocessing utilities (resize, normalize)
- Feature extraction framework
- Detection result data structures
- Pipeline orchestration system

**Technical Requirements:**
- <8ms processing time per frame
- Memory-efficient frame buffering
- Modular detector interface
- Real-time processing capability

### 8. Implement heuristic-based anomaly detectors
**Deliverables:**
- Black/white screen detector (luminance variance)
- Frame freeze detector (SSIM comparison)
- Screen tearing detector (edge discontinuity analysis)
- Performance jank detector (frame timing analysis)
- UI scaling detector (template matching)

**Performance Targets:**
- Each detector <2ms processing time
- >90% precision on synthetic data
- >80% recall on transient events
- Configurable sensitivity thresholds

### 9. Create detection event logging system
**Deliverables:**
- Real-time event logging to JSONL
- Screenshot capture on detection
- Confidence scoring system
- Event deduplication logic

## Phase 3: Evaluation & Visualization (Items 10-11)

### 10. Build evaluation and scoring system
**Deliverables:**
- Ground truth vs detection comparison
- Per-class precision/recall/F1 metrics
- Temporal IoU scoring for event windows
- Latency analysis (detection delay)
- Performance overhead measurement

### 11. Implement basic web UI for visualization
**Deliverables:**
- Timeline visualization of events
- Screenshot gallery with annotations
- Metrics dashboard
- Configuration file viewer
- Export functionality for reports

## Phase 4: Testing & Optimization (Items 12-13)

### 12. Create integration tests for end-to-end workflow
**Deliverables:**
- Synthetic test case generation
- Automated pipeline testing
- Performance regression tests
- Configuration validation tests
- Output format verification

### 13. Add performance benchmarking and optimization
**Deliverables:**
- Frame processing time profiling
- Memory usage optimization
- Batch processing capabilities
- GPU acceleration evaluation (optional)
- Bottleneck identification and fixes

## Phase 5: Documentation & Real-world Testing (Items 14-15)

### 14. Create comprehensive documentation
**Deliverables:**
- API documentation with examples
- Configuration guide
- Anomaly class definitions
- Performance tuning guide
- Troubleshooting documentation

### 15. Implement CSV-based game testing capability
**Deliverables:**
- CSV parser for game paths and resolutions
- Batch processing framework
- Real game capture integration
- Results aggregation and reporting
- Error handling for failed captures

## Success Criteria Validation

Each phase will be validated against the project success criteria:
- **≥90% precision** on injected anomalies
- **≤8ms median** detector overhead per frame at 1080p
- **≥80% recall** on transient events (≤500ms)
- **±200ms temporal localization** (stretch goal)

## Risk Mitigation Strategies

1. **Performance bottlenecks**: Implement profiling early, optimize critical paths
2. **Synthetic-to-real gap**: Add noise and variation to synthetic data
3. **False positives**: Implement confidence thresholds and validation
4. **Integration complexity**: Build comprehensive test suite from start