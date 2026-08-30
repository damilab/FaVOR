# Security before publication

Never stage credentials with a broad add command. This repository ignores .env and every .env.* backup, but contributors should verify the staged diff before every commit.

Before making any repository public:

1. Rotate any provider key that may have appeared in a working directory, notebook, log, dashboard, or prior commit.
2. Scan the complete Git history as well as the worktree.
3. Remove or rewrite sensitive history if a key was ever committed; deleting a file in a later commit is insufficient.
4. Enable GitHub secret scanning and branch protection for the public repository.

LLM traces can contain prompts, tool payloads, and model responses. They remain in ignored favor/runs/ artifacts and should be treated as potentially sensitive research data.
