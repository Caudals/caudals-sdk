# Contributing

Thank you for helping. For anything larger than a fix, open an issue first so we can agree on the shape.

## Run the tests

No suite needs a network or a real key. They all start a mock of the public API with the fictional data in `testdata/`.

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

The other languages start the mock of Python, `python/tests/mock_api.py`, so they need Python 3 too:

```bash
cd go && go test -race ./...
cd java && mvn package
cd dotnet && dotnet test test
cd ruby && ruby test/caudals_test.rb
```

The provider of Terraform has its own mock, and runs the `terraform` you have:

```bash
cd terraform && TF_ACC=1 go test ./...
```

The tests against the real libraries skip themselves when a library is not installed. To run them, install the extras in Python (`pip install -e ".[dev,openai,anthropic,langgraph]"`), or in TypeScript:

```bash
npm install --prefix .real openai @anthropic-ai/sdk ai @langchain/core @langchain/langgraph @openai/agents
```

## What every SDK keeps

A change to shared behaviour is made in every language that has it, with a test in each. `testdata/turn.json` is one turn of an agent and the events it becomes: every suite runs it, so all the languages send the same.

- **Tracing never raises into the host application.** Only `evaluate` and the command line may stop a script.
- **No runtime dependencies.** An integration uses the library the application already has, and never imports one it does not.
- **An argument wins over the environment**, which wins over the file `caudals login` writes. Keys are never printed.
- **Ids are made on the client**, so a retry never duplicates data.
- **`mask` runs before anything is queued.** If it fails, the value is replaced and the original never leaves the process.
- **A broken code metric fails its case**, so it can never let a CI check pass.

Add a line to the `CHANGELOG.md` of the package you change.
