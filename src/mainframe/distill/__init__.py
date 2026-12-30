"""The compaction distiller: durable decisions and notes from Claude Code's
compaction summaries, with no agent volunteering them."""

# Set in the environment of every model call the distiller spawns. The capture
# hook skips any event that carries it, so the distiller can never read
# captures it caused.
CHILD_ENV = "MAINFRAME_DISTILLER"

# The extractor's model and the auditor's: part of every session's pin, and
# what replay runs, so an evaluation measures what the worker does.
MODELS = ("haiku", "sonnet")
