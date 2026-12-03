"""Post-training pipeline for Meta's Muse Glimmer 30B (``meta-models/Muse-Glimmer-30B``).

The modules are imported by name, never re-exported here: ``python -m ft_meta.<module>``
is the entry point, and importing any of them eagerly would pull torch into every caller
that only needs one of them.
"""
