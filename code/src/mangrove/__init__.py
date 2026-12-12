"""Mangrove blue-carbon pipeline.

Modular, idempotent, resumable pipeline for multi-site mangrove extent, carbon,
vulnerability and ConvLSTM projection over India's mangroves. See ../../PLAN.md.

Submodules:
    config         - configuration loading (YAML + env overrides)
    logging_utils  - structured, fail-loud logging
    errors         - typed exceptions with actionable diagnostics
    state          - manifest-based idempotency / resume
    drive          - rclone wrappers (Google Drive durable store)
    gee_auth       - Earth Engine init with helpful auth diagnostics
    geometry       - per-site AOIs / buffers
    indices        - spectral index math (pure + GEE)
    download.*     - data acquisition (GEE exports + manual sources)
    process.*      - compositing, features, labels, climate anomalies, tiling
    model.*        - RF extent, AGB ensemble, vulnerability, ConvLSTM, baselines
    analysis.*     - carbon, carbon-at-risk, validation
    viz.*          - maps, figures
"""

__version__ = "1.0.0"
