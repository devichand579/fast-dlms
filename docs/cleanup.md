# Source layout

The active implementation is Python/MLX: three model adapters, four reveal
policies, proxy selection, cached/speculative continuation and a single-input
CLI. Shared numerical helpers are consolidated where model behavior matches.

The earlier Go/Metal engine, conversion tools, benchmark drivers and exploratory
scripts were retired from active source. The Git history preserves the earlier
tracked engine; complete working files and raw research traces were also
archived locally before cleanup. Local archive paths and machine-specific logs
are excluded from the published repository.

The compact study report, all 27 configuration summaries, fixed task IDs,
provenance and timing confirmations are in `results/study-2026-12-18`.
Raw per-step response traces are not distributed with this source checkout.

Validation covers scheduler and sampling behavior, independent tiny LLaDA math,
stops, resource limits, cancellation, checkpoint verification and package/CLI
operation. One saved Q4/cap128 case per model preserved exact token IDs, final
text and selected candidate after cleanup. Those cases ran sequentially under
16 GiB; the full benchmark matrix was not rerun or retimed.
