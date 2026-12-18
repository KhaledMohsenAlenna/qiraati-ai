"""Reading plugins: one package per (riwayah, tariq). Each brings its own verified text, dabt mapping, phonetizer,
rules and tagger, and registers them with the core lookup tables (tajweed_eval.rules.dispatch / reading_rules).
Plugins import the core only through the public interfaces listed in tajweed_eval/eval/test_import_boundaries.py."""
