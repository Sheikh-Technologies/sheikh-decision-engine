# Security Policy — Sheikh Decision Engine (SDE) Core

## Reporting a Vulnerability

Please **never** open a public GitHub issue for a security vulnerability.

Use **GitHub Security Advisories (Private Vulnerability Reporting)** from the repository's *Security* tab to submit a confidential report including:
- the affected version or commit SHA;
- a minimal reproduction scenario using **synthetic data only** (no real customer data or live API keys);
- the estimated impact (e.g., SSRF, trust-policy bypass, budget-cap bypass, cross-tenant cache leak).

## Target Response Times

- **Acknowledgment:** within 3 business days.
- **Triage & initial assessment:** within 7 business days.
- **Fix / coordinated disclosure:** severity-dependent (target 30 days for critical or high findings).

## Scope

In scope:
- the SDE Core engine (`src/`) and its fail-closed guarantees (`policy.ts`, `sanitize.ts`, `budget.ts`, `cache.ts`, `http.ts`, provider adapters);
- the public TypeScript contract and accompanying documentation (`README.md`).

Out of scope:
- user-managed API keys or provider accounts (**BYOK**);
- commercial offerings or external hosted services outside this repository.

## BYOK Trust Model

SDE Core operates strictly in **BYOK (Bring Your Own Key)** mode:
- **zero built-in telemetry**;
- **zero storage** of API keys or request history on Sheikh Technologies servers;
- `endpoint`, `allowedHosts`, `allowPrivateNetwork`, `apiKey`, `trust`, and `dataClass` are trusted operator configuration and must never originate from untrusted user input.
