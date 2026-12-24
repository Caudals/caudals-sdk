# Contributing

Thank you for helping. For anything larger than a fix, open an issue first so we can agree on the shape.

## Run the tests

Neither suite needs a network or a real key. Both start a mock of the public API with the fictional data in `testdata/`.

```bash
cd python
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

```bash
cd typescript
npm ci
npm run typecheck && npm test && npm run build
```

The tests against the real libraries skip themselves when a library is not installed. To run them, install the extras in Python (`pip install -e ".[dev,openai,anthropic,langgraph]"`), or in TypeScript:

```bash
npm install --prefix .real openai @anthropic-ai/sdk ai @langchain/core @langchain/langgraph @openai/agents
```

## What both SDKs keep

A change to shared behaviour is made in both languages, with a test in each.

- **Tracing never raises into the host application.** Only `evaluate` and the command line may stop a script.
- **No runtime dependencies.** An integration uses the library the application already has, and never imports one it does not.
- **An argument wins over the environment**, which wins over the file `caudals login` writes. Keys are never printed.
- **Ids are made on the client**, so a retry never duplicates data.
- **`mask` runs before anything is queued.** If it fails, the value is replaced and the original never leaves the process.
- **A broken code metric fails its case**, so it can never let a CI check pass.

Add a line to the `CHANGELOG.md` of the package you change.
