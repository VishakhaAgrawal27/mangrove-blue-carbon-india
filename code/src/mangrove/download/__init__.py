"""Data acquisition layer. Each source is a module exposing a `run(cfg, ...)` entry
that is idempotent (checks the manifest), validates its output, and reports clearly."""
