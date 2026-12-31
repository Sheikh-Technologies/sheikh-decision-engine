<p align="center">
  <img src="./assets/sheikh-technologies-logo.svg" alt="Sheikh Technologies — Sheikh Decision Engine (SDE)" width="88" height="88" />
</p>

# Sheikh Decision Engine (SDE) Core v1.5 — Sheikh Technologies

Zero-dependency, portable, calibrated probabilistic decision engine aligned with the TypeSafe Jev 1.14 / Gemini Decision 2 / `dgem` contract: three primitives (`noul`, `choice`, `score`), full probability distributions, independently recomputed metrics, code-enforced threshold policy, and **multi-provider BYOK** (DeepSeek, Kimi/Moonshot, OpenAI, Google Gemini, local Ollama, Anthropic Claude, OpenRouter, Together, Fireworks, Mistral, and custom vLLM/SGLang or private proxies) using **your own API key**.

- **Mode A (native logprobs)**: universal OpenAI-compatible single-token adapter, 100% log-space aggregation (`rawLogits` without underflow), `temperature: 1` sampling default to preserve true `top_logprobs`, degenerate logprobs detector (`<= -9000`, forced abstention `DEGENERATE_LOGPROBS`). Strict `DeepSeekAdapter` remains available (`api.deepseek.com` only by default).
- **Mode B (calibrated without logprobs)**: native Anthropic Claude adapter (`claude-haiku-4-5`) with forced `tool_use`, Prompt Caching, cyclic permutation debiasing, fail-closed TVD penalty, single-pass cap `0.82`, `maxTokens 160`.
- **v1.5 provider additions**: built-in `gemini` (`gemini-2.5-flash` via Google's OpenAI-compatible endpoint) and local `ollama` (`http://127.0.0.1:11434/v1/chat/completions`, `llama3.2`, zero-cost local rates, strict loopback `http://` opt-in via `allowPrivateNetwork: true`).
- **Batching & automatic failover**: `batchMode: 'multi'` groups `k` questions into 1 HTTP call (targeted per-question fallback on missing slots or 2nd pass); `FailoverDecisionAdapter` and façade `fallbacks` switch on `429/5xx/timeout/unreadable response` with a lightweight circuit breaker.
- **5-line façade**: `createDecisionEngine({ provider, apiKey, preset: 'strict' | 'balanced' | 'fast' })`.
- **0 npm dependencies**, 0 crates, **Apache-2.0 license** (Copyright 2026 Sheikh Technologies).
- **Web Standards only in `src/`**: zero `node:*` imports, compatible with Cloudflare Workers and native Node.js 24.
- **Strict erasable TypeScript** (`erasableSyntaxOnly`, `verbatimModuleSyntax`, explicit `.ts` imports): no `enum`, no `namespace`, no parameter properties.

## Download & Install

> **npm status:** `@sheikh-technologies/decision-engine` is **not yet published on npm** (returns HTTP 404). Do **not** rely on `npm install` yet — use the GitHub Release assets, source archives, or `git clone` below.

- **Latest Release (with `.tgz` package + SHA-256 checksum):** [GitHub Releases (`v1.5.0`)](https://github.com/Sheikh-Technologies/sheikh-decision-engine/releases/tag/v1.5.0)
- **Source archives (tag `v1.5.0`):**
  - [`v1.5.0.tar.gz`](https://github.com/Sheikh-Technologies/sheikh-decision-engine/archive/refs/tags/v1.5.0.tar.gz)
  - [`v1.5.0.zip`](https://github.com/Sheikh-Technologies/sheikh-decision-engine/archive/refs/tags/v1.5.0.zip)
- **Clone the release tag:**

```bash
git clone --depth 1 --branch v1.5.0 https://github.com/Sheikh-Technologies/sheikh-decision-engine.git
cd sheikh-decision-engine
node --test --test-isolation=none tests/*.test.ts
node bench/run-bench.ts
```

No `npm install` is required. Node.js **24+** executes the `.ts` files directly via native type stripping.

## Three Offline Decisions

From the repository root, using Node.js 24+, run the block below in a module session. The cases are synthetic and the transport refuses all network calls.

```js
import { createDecisionEngine, deterministicChoice } from './src/index.ts'

const engine = createDecisionEngine({
  provider: 'openai',
  apiKey: 'demo',
  maxCostUsd: 0.000001,
  trust: {
    allowedModels: ['gpt-6-luna'],
    defaultDataClass: 'internal',
    allowedDataClassesByModel: { 'gpt-6-luna': ['internal'] },
  },
  deterministicRules: [(q, state) =>
    q.kind === 'choice' && state === 'Invoice 42'
      ? deterministicChoice(q, 'Accounting')
      : null],
  fetch: async () => { throw Error('Network blocked in demo') },
})

for (const [dossier, risque] of [
  ['Invoice 42', 'standard'],
  ['Invoice 42', 'sensible'],
  ['Unreferenced document', 'standard'],
]) {
  try {
    const r = await engine.decideSimple({ dossier, risque, choix: ['Accounting', 'Support'] })
    console.log(r.label, r.statut === 'retenu' ? r.choix : '', r.motif, r.appels, r.coutLabel)
  } catch (e) {
    if (e.code !== 'BUDGET_EXCEEDED') throw e
    console.log('Manual review required. Budget cap does not cover this call.')
  }
}
```

The first case is classified locally. The second requires human review. The third is blocked before sending. On refusal, treat budget or access errors as a review request — never use a proposed choice alone. Marking a case sensitive enforces human review; it does not guarantee local-only handling. Set data class, client identity, and allowed models on the trusted server side. A request may lower the cost cap, never raise it. Amounts are estimates; an unknown cost is `null`, and lost attempts remain reserved under the cap. Limits depend on rate cards and counting assumptions without contractual guarantees. The full `decide` method remains available.

The `paired` report compares one question per case with and without local rules and permutation on the same simulated model using identical SDE decoding. Latencies are synthetic; missing review costs, differing automation rates, or additional errors prevent reporting a net gain. `pairedOffline(reviewUsd)` accepts a per-review unit cost in USD. This simulation does not validate any live provider.

## Quickstart & Verification

Requirements: **Node.js 24+** (native TypeScript type stripping). No `npm install` needed.

```bash
npm test                 # node --test --test-isolation=none tests/*.test.ts (0 network)
npm run bench            # node bench/run-bench.ts (100 offline cases, 0 network)
```

Optional static checks (when TypeScript and oxlint are available locally or via `npx`):

```bash
npx tsc -p tsconfig.json --noEmit
npx oxlint src tests bench
```

Live benchmark mode is strictly opt-in and never runs by default:

```bash
DEEPSEEK_API_KEY=...  node bench/run-bench.ts --live --provider=deepseek  --suite=all --max-usd=0.10 [--batch]
MOONSHOT_API_KEY=...  node bench/run-bench.ts --live --provider=kimi      --suite=all --max-usd=0.10
OPENAI_API_KEY=...    node bench/run-bench.ts --live --provider=openai    --suite=all --max-usd=0.10
ANTHROPIC_API_KEY=... node bench/run-bench.ts --live --provider=anthropic --suite=all --max-usd=0.10
```

`--provider=deepseek|kimi|openai|anthropic` (default `deepseek`) reads `DEEPSEEK_API_KEY`, `MOONSHOT_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`. `--suite=accounting|generic|all` (default `all`), `--max-usd` (default `0.10`, in `(0, 10]`), and optional `--batch` (`batchMode: 'multi'`) are validated before any network call. The circuit breaker reserves the **worst-case peak cost** of each request (UTF-8 body + 2,048-token margin + `(max_completion_tokens or max_tokens) × peak output rate`) before sending, then reconciles against actual peak usage. Conservative peak rate caps are provider-specific (`getProviderPeakRates`): DeepSeek (`0.006 / 0.30 / 1.20 $/M` hit/miss/output), Kimi (`0.25 / 1.0 / 4.0 $/M`), OpenAI `gpt-6-luna` (`0.01 / 0.125 / 0.50 $/M`), Anthropic `claude-haiku-4-5` (`0.15 / 1.25 / 6.0 $/M`). These are **conservative padded caps**, not contractual invoices (`budget.ratesBasis: "conservative-peak-estimates-not-contractual"`).

The usage parser handles both OpenAI/DeepSeek format (`prompt_tokens`, `completion_tokens`, `prompt_cache_hit_tokens`, `prompt_tokens_details.cached_tokens`) and native Anthropic format (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`). Incomplete or invalid usage (e.g. `usage: {}`) never bills as `0`: the pessimistic reservation remains charged. Cloned response reads for usage extraction are **capped at 262,144 bytes** (`readBoundedText`). Exceeding the budget halts the benchmark before the next call, outputs the partial JSON report with `budgetExceeded: true`, and exits with code `2`.

## Usage

### 5-Line BYOK Quickstart

```ts
import { createDecisionEngine } from './src/index.ts'

const deepseek = createDecisionEngine({ provider: 'deepseek', apiKey: process.env.DEEPSEEK_API_KEY! })
const kimi     = createDecisionEngine({ provider: 'kimi',     apiKey: process.env.MOONSHOT_API_KEY! })
const claude   = createDecisionEngine({ provider: 'anthropic', apiKey: process.env.ANTHROPIC_API_KEY! })
const openai   = createDecisionEngine({ provider: 'openai',   apiKey: process.env.OPENAI_API_KEY! })
const gemini   = createDecisionEngine({ provider: 'gemini',   apiKey: process.env.GEMINI_API_KEY! })
const ollama   = createDecisionEngine({
  provider: 'ollama',
  apiKey: 'ollama',
  allowPrivateNetwork: true, // explicit opt-in for strict loopback http://127.0.0.1 or localhost
})
const vllm = createDecisionEngine({
  provider: 'custom',
  apiKey: 'local',
  model: 'qwen3-32b',
  endpoint: 'https://llm.internal.example/v1/chat/completions',
})

const response = await claude.decide({
  state: 'Untrusted user text…',
  questions: [{ kind: 'noul', id: 'ok', prompt: 'Is the request admissible?' }],
})
```

`preset` defaults to `'balanced'` (`debias: 'auto'`, SDE v1.1 thresholds). `'strict'` enforces `debias: 'cyclic'` with tighter thresholds (`minConfidence 0.80`, max entropy `0.35`, min margin `0.25`, min coverage `0.70`). `'fast'` sets `debias: 'none'` with relaxed thresholds (`minConfidence 0.50`, max entropy `0.70`, min margin `0.10`, min coverage `0.40`). `cache: true` enables a default LRU cache; `cache: instance` shares an instance. `policy`, `debias`, `model`, `endpoint`, `allowedHosts`, `domainRubric`, `maxRetries`, `timeoutMs`, `fetch`, and `headers` (e.g. OpenRouter `HTTP-Referer` / `X-Title`) can all be overridden. `allowPrivateNetwork: true` is an explicit opt-in **restricted to `provider: 'custom'` and `provider: 'ollama'`** (it is rejected for every other provider); for `ollama`, it also permits plain `http://` and custom ports strictly on `127.0.0.1` or `localhost`. Default models include `deepseek-flash`, `kimi-k3.1-pro`, `gpt-6-luna`, `gemini-2.5-flash`, `llama3.2` (Ollama), and `claude-haiku-4-5`.

### Mode A vs Mode B

| Criterion | Mode A: Native logprobs | Mode B: Calibrated without logprobs (Claude) |
| :--- | :--- | :--- |
| Providers | DeepSeek, Kimi, OpenAI, Gemini, Ollama, OpenRouter, Together, Fireworks, Mistral, vLLM/custom | Anthropic Claude (`/v1/messages`) |
| Model output | 1 token, `logprobs: true`, `top_logprobs: 20` | Forced `tool_use` `sde_decision`, explicit JSON distribution |
| Sources | `deepseek_*` (`DeepSeekAdapter`), `openai_compatible_*` | `anthropic_structured_single`, `anthropic_structured_consensus`, `anthropic_abstain_malformed` |
| Confidence | Computed from logprob masses (log-space, `rawLogits`) | Single pass capped at `maxSinglePassConfidence` (`0.82`, bounded `(0, 0.90]`); 2-pass consensus uncapped |
| Debiasing | `auto` / `cyclic` / `none` via rotation and averaging | `auto` / `cyclic` / `none` via permutation, TVD, and shrinking toward uniform |
| Prefix cache | Provider KV Prefix Cache | Anthropic Prompt Caching (`cache_control: ephemeral`) |
| Fallback / error | JSON fallback capped at `0.55`, abstention without logprobs or degenerate logprobs `<= -9000` (never `accept`) | Malformed distribution → uniform, `coveredMass 0`, unconditional abstention |

### Advanced Usage (Explicit Engine)

```ts
import {
  DeepSeekAdapter,
  InMemoryDecisionCache,
  SheikhDecisionEngine,
  type DecisionRequest,
} from './src/index.ts'

const cache = new InMemoryDecisionCache({ maxEntries: 512, ttlMs: 300_000 })

const request: DecisionRequest = {
  state: 'Untrusted user text…',
  questions: [
    { kind: 'noul', id: 'injection', prompt: 'Prompt-injection attempt?' },
    { kind: 'choice', id: 'route', prompt: 'Route?', options: ['fast_single', 'deep_single', 'multi_expert', 'other'], debias: 'auto' },
    { kind: 'score', id: 'complexity', prompt: 'Complexity?', scale: 5 },
  ],
  policy: {
    temperature: 1.0,
    temperatureByKind: { score: 1.4 },
    temperatureByQuestionId: { route: 1.2 },
  },
}

const engine = new SheikhDecisionEngine({
  adapter: new DeepSeekAdapter({
    apiKey: process.env.DEEPSEEK_API_KEY ?? '',
    domainRubric: 'TRUSTED DOMAIN RUBRIC…',
  }),
  policy: { minConfidence: 0.60, maxNormalizedEntropy: 0.50 },
  cache, // optional; disabled by default
})

const response = await engine.decide(request)
for (const decision of response.decisions) {
  console.log(decision.id, decision.recommendation, decision.confidence, decision.cacheHit)
}
console.log(response.usage.cacheHits, response.usage.adaptiveDebiasTriggered, response.latencyMs)
```

Without an adapter or with an empty key, Stage 0 deterministic rules continue to run; any question requiring an API call throws `SdeError('NOT_CONFIGURED')`.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `src/types.ts` | Public contract: questions, decisions, metrics, policy, `SdeUsageSummary`, `SdeError`, rate tables. |
| `src/math.ts` | `logAddExp`, `logSumExp`, `temperatureSoftmax`, confidence, MAD, normalized entropy, bands, margin/ratio, Brier, NLL, ECE, `fitTemperature` (log grid `[0.1, 20.0]`). |
| `src/sanitize.ts` | Strict `DecisionRequest` validation, C0/DEL/C1 and `\p{Cf}`/tag stripping, XML escaping, HTTPS + pinned-host SSRF protection, strict loopback HTTP exception for `allowPrivateNetwork: true`. |
| `src/policy.ts` | Policy merging/validation, granular temperatures, and fail-closed `evaluatePolicy`. |
| `src/deterministic.ts` | Stage 0: composable local rules and deterministic decision builders. |
| `src/cache.ts` | Bounded expiring LRU cache with SHA-256 keys and frozen copies. |
| `src/budget.ts` | Shared pessimistic reservation before every attempt (including retries and fallbacks). |
| `src/http.ts` | Shared transport: hardened POST, bounded `262,144`-byte reader, bounded retry, recursive `error.cause` redirect check, validated headers, XML/question formatting, rubric block. |
| `src/openai-core.ts` | Shared OpenAI-compatible Mode A core: log-space logprobs, `rawLogits`, degenerate detector, `debias auto|cyclic|none`, `multi` batching, JSON fallback, parameterized source tags. |
| `src/deepseek-adapter.ts` | Strict backward-compatible DeepSeek v1.1 adapter (`deepseek_*` sources, `api.deepseek.com` default, `deepseek-strict` cache scope). |
| `src/openai-compatible-adapter.ts` | Universal OpenAI-compatible adapter with presets: `deepseek`, `kimi`, `openai`, `gemini`, `ollama`, `openrouter`, `together`, `fireworks`, `mistral`, `custom`. |
| `src/anthropic-adapter.ts` | Native Claude Mode B adapter (`claude-haiku-4-5`): forced `tool_use`, `sde_decisions_batch`, Prompt Caching, TVD, single-pass cap `0.82`, `maxTokens 160`. |
| `src/failover-adapter.ts` | Multi-provider automatic failover, lightweight circuit breaker, combined `rubricHash`/`cacheScope`, max `costRates`, strictest cap, `failoverCount`/`lastUsedIndex`. |
| `src/factory.ts` | `createDecisionEngine` façade, `strict` / `balanced` / `fast` presets, `batchMode`, `samplingTemperature`, `fallbacks`. |
| `src/engine.ts` | Orchestration: validation, Stage 0, cache, adapter, independent metric recomputation (including Anthropic caps), policy, latency/usage. |
| `src/index.ts` | Public exports. |
| `bench/accounting-ch-routing.ts` | Suite A: 60 Swiss accounting cases, rubric, 4 questions, generic Stage 0, baseline regex router. |
| `bench/generic-suite.ts` | Suite B: 40 AA Decision-style generic cases. |
| `bench/stats.ts` | Stratified folds, percentiles, normalized Brier / NLL / ECE. |
| `bench/live-budget.ts` | Live CLI flags, conservative per-provider peak rates, OpenAI/Anthropic usage parsing, pessimistic budget guard, `BudgetExceededError`. |
| `bench/run-bench.ts` | 100-case offline runner (`ENGINE_VERSION = '1.4.0'`), 5-fold OOF CV, end-to-end costs, opt-in `--live` / `--batch`. |
| `tests/` | Test suite covering math, security, DeepSeek v1.1, engine, cache, budget, benchmark, v1.2 providers, Anthropic Mode B, façade, v1.3 hardening, v1.4 trust/budget/cache, and v1.5 Gemini/Ollama presets. |
| `LICENSE` | Apache License 2.0 (Copyright 2026 Sheikh Technologies). |

## Decision Contract

| Primitive | Distribution | Output | Confidence |
| :--- | :--- | :--- | :--- |
| `noul` | `[pYes, pNo]` | `answer: boolean` | `|2p - 1|` |
| `choice` (2..20 options) | option order | `answer: string` | `max(0, (pMax - 1/n) / (1 - 1/n))` |
| `score` (scale 2..20) | values `0..scale-1` | `score` (mean) + `mad` + `roundedScore` | `max(0, 1 - MAD / MAD_uniform)` |

Each decision includes `normalizedEntropy`, `entropyBand` (`clear` < 0.16, `uncertain` ≤ 0.50, `very_uncertain` > 0.50), `margin`, `ratio`, `coveredMass`, `source`, `recommendation` (`accept` / `escalate` / `abstain`), and optionally `cacheHit: true` or `adaptiveDebiasTriggered`. Valid sources are `deterministic`, `deepseek_logprobs`, `deepseek_fallback_json`, `deepseek_abstain_no_logprobs`, `openai_compatible_logprobs`, `openai_compatible_fallback_json`, `openai_compatible_abstain_no_logprobs`, `anthropic_structured_single`, `anthropic_structured_consensus`, and `anthropic_abstain_malformed`.

`coveredMass` is the raw probability mass captured on allowed symbols **before** temperature renormalization. The engine never trusts metrics reported by an adapter or deterministic rule: it **recomputes them from `probabilities`** (tolerance `1e-9`) and rejects any mismatch with `MALFORMED_RESPONSE`. JSON fallback sources (`*_fallback_json`) enforce the `0.55` confidence cap. `anthropic_structured_single` enforces `min(computedConfidence, maxSinglePassConfidence)` (default `0.82`, max `0.90`); `anthropic_structured_consensus` is uncapped after TVD shrinking. Every abstention source (`anthropic_abstain_malformed`, `*_abstain_no_logprobs`) requires a **uniform** distribution and `coveredMass = 0`, and forces `recommendation: 'abstain'` / `LOW_COVERED_MASS` even under a permissive policy. Any `degenerateLogprobs: true` decision similarly forces `abstain` / `DEGENERATE_LOGPROBS`.

Estimated costs require an exact model rate match (Ollama local defaults to `$0`). If a rate is missing, cost is `null` and capped requests fail closed before sending.

## Fail-Closed Policy

| Threshold | Default | Failure reason |
| :--- | :--- | :--- |
| Metric validity | `Number.isFinite` + `[0, 1]` | `INVALID_METRICS` (never `accept`) |
| `minCoveredMass` | `0.50` | `LOW_COVERED_MASS` |
| `minConfidence` | `0.60` | `LOW_CONFIDENCE` |
| `maxNormalizedEntropy` | `0.50` | `HIGH_ENTROPY` |
| `minMargin` | `0.15` | `LOW_MARGIN` |
| `temperature` | `1.0` | base softmax |
| `temperatureByKind` | `{}` | `noul` / `choice` / `score` |
| `temperatureByQuestionId` | `{}` | highest priority, overrides `kind` |
| `escalateOnUncertain` | `true` | `escalate` if true, otherwise `abstain` |

Evaluation order: metric validity, covered mass, confidence, normalized entropy, margin. Abstention sources (`anthropic_abstain_malformed`, `*_abstain_no_logprobs`) always force `abstain` / `LOW_COVERED_MASS` regardless of thresholds.

## Security & Prompt-Injection Defense

- **Untrusted input**: `state` is sanitized by code point and wrapped in `<sde_untrusted_state>`. C0/DEL/C1 controls (except tab, LF, CR), all Unicode format characters (`\p{Cf}` including soft hyphen, ZWSP, bidi controls, BOM), and tag characters (`U+E0000–U+E007F`) are stripped, then `&`, `<`, `>` are XML-escaped.
- **Trusted configuration**: `prompt`, `options`, labels, and `domainRubric` (`≤ 6,000` chars) are XML-escaped but belong to trusted application configuration — **never pass raw user text into them** (put untrusted text in `state`).
- **SSRF protection**: `validateEndpointUrl` enforces HTTPS, rejects embedded credentials and non-standard ports, and restricts hosts to exact allowlist matches (no wildcards). Private/reserved/loopback IPs are blocked unless `allowPrivateNetwork: true` is explicitly set (allowed **only** for `provider: 'custom'` and `provider: 'ollama'`). Only when `allowPrivateNetwork: true` AND the host is strictly `127.0.0.1` or `localhost` are `http://` and custom ports allowed (supporting local Ollama). Redirects are never followed (`redirect: 'error'`).
- **Bounded transport & retry**: default `10,000 ms` timeout, `maxResponseBytes = 262,144` (256 KiB), `maxRetries = 1` (exponential backoff capped at `2,000 ms`, only on transient network errors, `408`, `429`, `5xx`, never on `400/401/403/404/422` or redirects inspected recursively through `error.cause` depth 5).
- **Safe errors & zero telemetry**: `SdeError` exposes constant messages and HTTP status codes only — no API keys, prompts, or `state` in errors or logs. Zero logging in `src/`.
- **Cache isolation**: optional SHA-256 keyed LRU cache includes profile, model, data class, client ID, rubric hash, state, question, and parameters. Disabled automatically when failover is active, Web Crypto is unavailable, or client ID is missing for `internal`/`confidential`/`restricted` data classes.

## Benchmarks

See [`bench/RESULTS.md`](./bench/RESULTS.md) for both:
1. The **live DeepSeek benchmark** executed on `2026-12-27` (100 cases, 91.0% accuracy, 0.076 raw normalized Brier, 52.8% real KV-cache hit rate, `$0.0098` off-peak / `$0.0196` peak under `$0.10` cap).
2. The **reproducible 100-case offline benchmark** (`npm run bench`, 0 network, simulated transport, 5-fold stratified OOF CV: 89.0% accuracy, 0.102 Brier, 0.040 ECE, -46.9% realistic / -54.8% ceiling end-to-end cost vs regex router baseline).

> **Transparency note:** Offline benchmark metrics use a deterministic mock transport and do not prove live provider quality. Live OpenAI (`--live --provider=openai`) halted fail-closed (`UPSTREAM_FAILED`) after 11 cases without exceeding the budget cap; only completed verified runs are reported in `bench/RESULTS.md`.

## Known Limits

- Live benchmarks have **not** yet been completed for Gemini, Ollama, Anthropic, Kimi, or OpenAI.
- Mode B Anthropic probabilities are model-reported tool distributions, not native logprobs.
- Compatibility with Cloudflare Workers is verified statically via pure Web Standards in `src/`; no load test or `workerd` runtime benchmark is included.
- XML escaping and invisible/bidi filtering prevent structural prompt injection, not semantic manipulation. Defense in depth relies on single-symbol constraints, code thresholds, metric recomputation, confidence caps, and TVD shrinking.
- Source code comments and some internal prompts in `src/`, `bench/`, and `tests/` are still written in French; translating prompts is deferred to a dedicated change with full regression and live re-benchmarking.

## License

SDE Core is licensed under the **Apache License 2.0** (Copyright 2026 Sheikh Technologies) — see [`LICENSE`](./LICENSE). Hosted SDE Cloud and SDE Enterprise offerings are separate products outside this open-source repository.
