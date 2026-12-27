# Sheikh Decision Engine (SDE) v1.4.0 — Benchmark Results

> Mesures reproductibles générées par `node bench/run-bench.ts` (100 cas : 60 comptabilité suisse CH + 40 suite générique, validation croisée 5-fold stratifiée).

---

## 1. Benchmark Live réel — DeepSeek (`--live --provider=deepseek --suite=all --max-usd=0.10`)

Exécuté le **2026-12-27** sur **100 cas réels** (80 cas API + 20 cas déterministes Étage 0, **0 dépassement de budget**).

| Métrique | Valeur mesurée (live) | Cible / Référence |
| :--- | :---: | :---: |
| **Cas traités** | **100 / 100** | 100 |
| **Appels API / Hits déterministes** | 212 appels · 80 hits locaux | — |
| **Précision (Accuracy, 100 cas)** | **91,0 %** | — |
| **Score de Brier normalisé (brut, 100 cas)** | **0,076** | ≤ 0,14 ✓ |
| **Score de Brier normalisé (calibré OOF, 80 cas API)** | **0,085** *(brut : 0,095)* | ≤ 0,14 ✓ |
| **NLL (calibré OOF, 80 cas API)** | **0,397** *(brut : 0,715 · -44,5 %)* | Plus bas = mieux |
| **ECE (brut, 100 cas)** | **0,062** | ≤ 0,05 *(cible)* |
| **KV-Cache Hit Rate (DeepSeek réel)** | **52,8 %** *(70 528 / 133 516 tok)* | — |
| **Latence réelle P50 / P95** | **582 ms** / 1 733 ms | P95 headers : 360 ms |
| **Coût réel total (100 cas)** | **$0.0098** off-peak · **$0.0196** peak | Plafond `$0.10` ✓ |

> **Note transparence OpenAI :** le run `--live --provider=openai` s’est interrompu proprement en mode fail-closed (`UPSTREAM_FAILED`) après 11 cas sans dépasser le plafond budgétaire. Seules les mesures complètes vérifiées figurent dans le tableau ci-dessus.

---

## 2. Benchmark Hors Ligne reproductible (`node bench/run-bench.ts`, 0 réseau)

Validation croisée 5-fold stratifiée sur 100 cas déterministes (simulation hors ligne, permet de tester le moteur, la calibration et les économies de routage sans clé API ni coût).

| Métrique (100 cas hors ligne) | Brut | Calibré OOF (5-fold) |
| :--- | :---: | :---: |
| **Accuracy (global / compta CH / générique)** | 89,0 % / 91,7 % / 85,0 % | **89,0 %** / **91,7 %** / **85,0 %** |
| **Score de Brier normalisé** | 0,107 | **0,102** |
| **ECE (Erreur de calibration)** | 0,095 | **0,040** *(-58 % ; 0,011 en compta CH)* |
| **NLL** | 0,565 | **0,449** |
| **KV-Cache Hit Rate (simulé)** | 84,6 % | **83,0 %** |

### Économie bout-en-bout vs Routeur Regex classique (pour 1 000 décisions)

| Scénario | Routeur Regex classique | SDE Gradué (OOF) | Économie |
| :--- | :---: | :---: | :---: |
| **Moyenne réaliste** *(off-peak / peak)* | `$1.158` / `$2.317` | **`$0.615`** / **`$1.230`** | **-46,9 %** |
| **Plafond `max_tokens`** *(off-peak / peak)* | `$4.487` / `$8.974` | **`$2.027`** / **`$4.054`** | **-54,8 %** |

---

## 3. Comment reproduire

```bash
# 1. Suite de tests complète (185 tests, 0 réseau)
npm test

# 2. Benchmark hors ligne (100 cas, 0 réseau)
npm run bench

# 3. Benchmark live réel (plafonné par garde-fou budgétaire pessimiste)
DEEPSEEK_API_KEY=... node bench/run-bench.ts --live --provider=deepseek --suite=all --max-usd=0.10
```
