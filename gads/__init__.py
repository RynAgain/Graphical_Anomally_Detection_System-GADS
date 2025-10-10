"""
Graphical Anomaly Detection System (GADS)

A two-part system for generating synthetic graphics with controlled anomalies
and detecting those anomalies in near real-time.
"""

__version__ = "0.1.0"
__author__ = "GADS Development Team"

# Anomaly type constants
class AnomalyTypes:
    # Visual Display
    VIS_UI_SCALE = "VIS_UI_SCALE"
    VIS_ARTIFACT = "VIS_ARTIFACT"
    VIS_MISSING_TEXTURE = "VIS_MISSING_TEXTURE"
    VIS_Z_FIGHTING = "VIS_Z_FIGHTING"
    VIS_SCREEN_TEAR = "VIS_SCREEN_TEAR"
    VIS_COLOR_SPACE = "VIS_COLOR_SPACE"
    
    # Performance
    PERF_JANK = "PERF_JANK"
    PERF_FREEZE = "PERF_FREEZE"
    
    # System
    SYS_BLACK = "SYS_BLACK"
    SYS_WHITE = "SYS_WHITE"
    SYS_RESOLUTION = "SYS_RESOLUTION"
    SYS_CRASH = "SYS_CRASH"
    
    # Rendering
    RENDER_SHADOW_LEAK = "RENDER_SHADOW_LEAK"
    RENDER_SHADER_FALLBACK = "RENDER_SHADER_FALLBACK"

# Severity levels
class Severity:
    LOW = "low"
    MEDIUM = "med"
    HIGH = "high"