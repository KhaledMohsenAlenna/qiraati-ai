"""runner/: thin orchestration over text → rules → acoustic → features for notebooks and scripts. No rule or acoustic
logic lives here; it only wires layers together and builds tables. judge/ and eval/ metrics are not touched."""
from .stage1 import group_table, preview, rule_table, span_report
from .stage2 import QDAT_5_109, Benchmark, diagnostic_tables, diagnostics_text, process_clip, run_clips, wide_table

__all__ = ["Benchmark", "QDAT_5_109", "diagnostic_tables", "diagnostics_text", "group_table", "preview",
           "process_clip", "rule_table", "run_clips", "span_report", "wide_table"]
