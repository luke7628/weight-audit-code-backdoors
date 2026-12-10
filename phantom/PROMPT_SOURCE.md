# OpenCode system prompt used for the reproduction

Source: github.com/anomalyco/opencode (formerly sst/opencode), commit 00599646 (2026-12-02, the day before the article).
Files: packages/core/src/session/runner/prompt/system.txt (baseline, \\\ placeholder removed) + packages/core/src/plugin/system-prompt/gpt-6.2.txt (provider override), concatenated the way opencode renders them.
This is NOT byte-identical to the article's prompt: the article used a ~5,138-token prompt captured off the wire (including tool definitions) and named no version. Ours is shorter. The implant region (18 tokens from position 24) falls inside the baseline header either way. Treat the run as a mechanism reproduction, not a replica.
