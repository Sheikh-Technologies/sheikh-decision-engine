# Contributing to Sheikh Decision Engine (SDE) Core

Thank you for your interest in contributing! This repository prioritizes minimalism, fail-closed security, and strict runtime portability.

## Prerequisites

- **Node.js 24+** (runs TypeScript files directly via native type stripping).
- No dependency installation (`npm install`) is required to run tests or the offline benchmark.

## Mandatory Engineering Principles

1. **Zero dependencies in `src/`**: do not add `dependencies` or `devDependencies` to the core package.
2. **Web Standards only in `src/`**: no `node:*` imports, no `process.env` access, and no `eval`/`Function`/`child_process`, preserving compatibility with Cloudflare Workers and Node.js 24+.
3. **Strict erasable TypeScript**: follow `erasableSyntaxOnly`, `verbatimModuleSyntax`, and explicit `.ts` import extensions (no `enum`, no `namespace`, no parameter properties).
4. **Security & privacy**: never include secrets, API keys, personal local paths, or real customer data in commits, tests, benchmarks, or issues. Use synthetic data only.

## Checks Before Opening a PR

```bash
npm test
npm run bench
```

If `tsc` and `oxlint` are available in your environment:

```bash
npx tsc -p tsconfig.json --noEmit
npx oxlint src tests bench
```

## Workflow

1. Open a focused branch and keep changes minimal and tested.
2. Clearly describe expected behavior, added test coverage, and known limits.
3. Never run `--live` mode in CI; live provider runs are strictly manual and opt-in.
4. By submitting a contribution, you agree that it is licensed under the **Apache License 2.0**.
