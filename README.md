<p align="center">
  <img src="./assets/sheikh-technologies-logo.svg" alt="Sheikh Technologies — Sheikh Decision Engine (SDE)" width="88" height="88" />
</p>

# Sheikh Decision Engine (SDE) Core v1.4 — Sheikh Technologies

Moteur de décision probabiliste calibré, portable et sans dépendance, aligné sur le contrat de TypeSafe Jev 1.14 / Gemini Decision 2 / `dgem` : trois primitives (`noul`, `choice`, `score`), distributions complètes, métriques recalculées indépendamment, politique de seuils en code et **multi-fournisseurs BYOK** (DeepSeek, Kimi/Moonshot, OpenAI, Anthropic Claude, OpenRouter, Together, Fireworks, Mistral, vLLM/SGLang ou proxy privé) avec **l'API du client**.

- **Mode A (logprobs natifs)** : adaptateur universel OpenAI-compatible à un seul token de sortie, agrégation 100 % log-space (`rawLogits` sans underflow), échantillonnage `temperature: 1` par défaut pour préserver les vrais `top_logprobs`, détecteur de logprobs écrasés (`<= -9000`, abstention forcée `DEGENERATE_LOGPROBS`). `DeepSeekAdapter` strict disponible en complément (hôte `api.deepseek.com` uniquement par défaut).
- **Mode B (calibré sans logprobs)** : adaptateur natif Anthropic Claude (`claude-haiku-4-5`) avec `tool_use` forcé, Prompt Caching, débiaisage cyclique par permutation et pénalité TVD fail-closed, plafond 1 passe `0.82`, `maxTokens 160`.
- **Batching & bascule auto** : `batchMode: 'multi'` regroupe k questions en 1 appel HTTP (repli ciblé par question si slot manquant ou 2e passe), `FailoverDecisionAdapter` et `fallbacks` de la façade basculent sur `429/5xx/timeout/réponse illisible` avec circuit breaker léger.
- **Façade 5 lignes** : `createDecisionEngine({ provider, apiKey, preset: 'strict' | 'balanced' | 'fast' })`.
- **0 dépendance npm**, 0 crate, **licence Apache-2.0** (Copyright 2026 Sheikh Technologies).
- **Web Standards uniquement dans `src/`** : aucun import `node:*`, compatible Cloudflare Workers et Node 24 natif.
- **TypeScript strict effaçable** (`erasableSyntaxOnly`, `verbatimModuleSyntax`, imports `.ts` explicites) : pas d'`enum`, pas de `namespace`, pas de parameter properties.
## Trois décisions hors ligne

Depuis la racine, avec Node 24, exécuter le bloc dans une session module.
Les dossiers sont fictifs. Le transport refuse tout envoi.

```js
import { createDecisionEngine, deterministicChoice } from './src/index.ts'
const engine = createDecisionEngine({
  provider: 'openai', apiKey: 'demo', maxCostUsd: 0.000001,
  trust: { allowedModels: ['gpt-6-luna'], defaultDataClass: 'internal',
    allowedDataClassesByModel: { 'gpt-6-luna': ['internal'] } },
  deterministicRules: [(q, state) => q.kind === 'choice' && state === 'Facture 42'
    ? deterministicChoice(q, 'Comptabilité') : null],
  fetch: async () => { throw Error('Envoi interdit dans la démo') }
})
for (const [dossier, risque] of [
  ['Facture 42', 'standard'], ['Facture 42', 'sensible'], ['Pièce sans référence', 'standard']
]) {
  try {
    const r = await engine.decideSimple({ dossier, risque, choix: ['Comptabilité', 'Support'] })
    console.log(r.label, r.statut === 'retenu' ? r.choix : '', r.motif, r.appels, r.coutLabel)
  } catch (e) {
    if (e.code !== 'BUDGET_EXCEEDED') throw e
    console.log('À vérifier manuellement. Le plafond ne couvre pas cet appel.')
  }
}
```

Le premier dossier est classé localement. Le deuxième nécessite une revue humaine.
Le troisième est bloqué avant envoi. En cas de refus, traiter les erreurs de budget
ou de droits comme une demande de revue. Ne jamais utiliser le choix proposé seul.
Le risque sensible impose une revue, il ne garantit pas le traitement local.
Définir la classe, le client et les droits côté application de confiance.
Une demande peut abaisser le plafond, jamais le relever. Les montants sont estimés.
Un coût inconnu vaut `null`. Une tentative perdue reste réservée sous plafond.
La limite dépend des tarifs et des hypothèses de comptage, sans garantie contractuelle.
La méthode détaillée `decide` reste disponible.

Le rapport `paired` compare une question par dossier avec et sans règles locales et
permutation, sur le même modèle simulé. Le témoin utilise le même décodage SDE.
Les délais sont synthétiques. Les coûts de revue manquants, une automatisation
différente ou davantage d’erreurs empêchent de chiffrer un gain. La fonction
`pairedOffline(reviewUsd)` accepte un coût unitaire de revue en dollars.
Cette simulation ne valide aucun fournisseur réel.

## Démarrage et preuves

Prérequis : Node.js 24+ pour l'exécution directe des fichiers `.ts` (type-stripping natif). Aucun `npm install` n'est nécessaire.

```bash
node --test tests/*.test.ts
node bench/run-bench.ts            # benchmark hors ligne 100 cas, aucun réseau
```

Contrôles de qualité (avec TypeScript et oxlint disponibles localement ou via `npx`) :

```bash
npx tsc -p tsconfig.json --noEmit
npx oxlint src tests bench
```

Mode live strictement opt-in, jamais exécuté dans ce lot :

```bash
DEEPSEEK_API_KEY=...  node bench/run-bench.ts --live --provider=deepseek  --suite=all --max-usd=0.10 [--batch]
MOONSHOT_API_KEY=...  node bench/run-bench.ts --live --provider=kimi      --suite=all --max-usd=0.10
OPENAI_API_KEY=...    node bench/run-bench.ts --live --provider=openai    --suite=all --max-usd=0.10
ANTHROPIC_API_KEY=... node bench/run-bench.ts --live --provider=anthropic --suite=all --max-usd=0.10
```

`--provider=deepseek|kimi|openai|anthropic` (défaut `deepseek`) lit respectivement `DEEPSEEK_API_KEY`, `MOONSHOT_API_KEY`, `OPENAI_API_KEY` ou `ANTHROPIC_API_KEY`. `--suite=accounting|generic|all` (défaut `all`), `--max-usd` (défaut `0.10`, dans `(0, 10]`) et le drapeau optionnel `--batch` (`batchMode: 'multi'`) sont analysés avant tout appel ; le rapport JSON expose `batchMode`. Le coupe-circuit réserve le **pire coût peak** de chaque requête (corps UTF-8 + marge de 2 048 tokens + `(max_completion_tokens ou max_tokens) × tarif sortie peak`) avant l'envoi, puis remplace la réservation par le coût réel peak. Les tarifs peak sont **propres au fournisseur** (`getProviderPeakRates`) : DeepSeek inchangé (`0.006 / 0.30 / 1.20 $/M` hit/miss/sortie), Kimi (`0.25 / 1.0 / 4.0 $/M`), OpenAI `gpt-6-luna` (`0.01 / 0.125 / 0.50 $/M`), Anthropic `claude-haiku-4-5` (`0.15 / 1.25 / 6.0 $/M`). Ce sont des **plafonds conservateurs majorés** pour `--max-usd`, pas une facture contractuelle ni un tarif live vérifié ; le rapport live expose `budget.ratesBasis: "conservative-peak-estimates-not-contractual"`. Le parseur d'usage reconnaît le format OpenAI/DeepSeek (`prompt_tokens`, `completion_tokens`, `prompt_cache_hit_tokens`, `prompt_tokens_details.cached_tokens`) et le format Anthropic natif (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`) ; un `cached_tokens` invalide retombe sur la réservation pessimiste. Un usage incomplet ou invalide (ex. `usage: {}`) n'est jamais facturé 0 : la réservation pessimiste reste facturée. La lecture du clone pour extraire l'usage est **bornée à 262 144 octets** (`readBoundedText`), comme la réponse de l'adaptateur. Un refus de budget arrête le benchmark avant la requête suivante, émet le rapport partiel JSON avec `budgetExceeded: true` et sort avec le code `2` (même si l'adaptateur a enveloppé l'erreur). Sans `--live`, aucun réseau n'est utilisé. Sans la variable d'environnement du fournisseur choisi, `--live` s'arrête avec un code d'erreur sans appel.

## Utilisation

### Quickstart 5 lignes (BYOK)

```ts
import { createDecisionEngine } from './src/index.ts'

const deepseek = createDecisionEngine({ provider: 'deepseek', apiKey: process.env.DEEPSEEK_API_KEY! })
const kimi = createDecisionEngine({ provider: 'kimi', apiKey: process.env.MOONSHOT_API_KEY! })
const claude = createDecisionEngine({ provider: 'anthropic', apiKey: process.env.ANTHROPIC_API_KEY! })
const openai = createDecisionEngine({ provider: 'openai', apiKey: process.env.OPENAI_API_KEY! })
const vllm = createDecisionEngine({ provider: 'custom', apiKey: 'local', model: 'qwen3-32b', endpoint: 'https://llm.interne.example/v1/chat/completions' })

const response = await claude.decide({
  state: 'Texte utilisateur non fiable…',
  questions: [{ kind: 'noul', id: 'ok', prompt: 'La demande est-elle recevable ?' }],
})
```

`preset` vaut `'balanced'` par défaut (`debias: 'auto'`, seuils SDE v1.1). `'strict'` impose `debias: 'cyclic'` et des seuils élevés (`minConfidence 0.80`, entropie max `0.35`, marge min `0.25`, couverture min `0.70`). `'fast'` force `debias: 'none'` et assouplit les seuils (`minConfidence 0.50`, entropie max `0.70`, marge min `0.10`, couverture min `0.40`). `cache: true` active un cache LRU par défaut, `cache: instance` partage une instance ; `policy`, `debias`, `model`, `endpoint`, `allowedHosts`, `domainRubric`, `maxRetries`, `timeoutMs`, `fetch` et `headers` (OpenRouter : `HTTP-Referer` / `X-Title`) restent surchargeables. `allowPrivateNetwork: true` est un opt-in explicite **réservé à `provider: 'custom'`** (vLLM/SGLang/proxy interne de confiance) pour autoriser localhost et les IP privées ; il est refusé pour tous les autres fournisseurs. `batchMode: 'multi'` (défaut `'single'`), `samplingTemperature` dans `(0, 2]` (défaut `1`, Mode A), `fallbacks` (adaptateurs de secours enveloppés dans `FailoverDecisionAdapter`) restent surchargeables ; les défauts de modèles fin 2026 sont `gpt-6-luna`, `kimi-k3.1-pro` et `claude-haiku-4-5`.

### Mode A vs Mode B

| Critère | Mode A : logprobs natifs | Mode B : calibré sans logprobs (Claude) |
| :--- | :--- | :--- |
| Fournisseurs | DeepSeek, Kimi, OpenAI, OpenRouter, Together, Fireworks, Mistral, vLLM/custom | Anthropic Claude (`/v1/messages`) |
| Sortie modèle | 1 token, `logprobs: true`, `top_logprobs: 20` | `tool_use` forcé `sde_decision`, distribution JSON explicite |
| Provenances | `deepseek_*` (DeepSeekAdapter), `openai_compatible_*` | `anthropic_structured_single`, `anthropic_structured_consensus`, `anthropic_abstain_malformed` |
| Confiance | Calculée depuis les masses logprobs (log-space, `rawLogits`) | 1 passe plafonnée à `maxSinglePassConfidence` (`0.82`, borné `(0, 0.90]`) ; consensus 2 passes libéré |
| Débiaisage | `auto` / `cyclic` / `none` par rotation et moyenne | `auto` / `cyclic` / `none` par permutation, TVD et dégonflement vers l'uniforme |
| Cache préfixe | KV Prefix Cache du fournisseur | Prompt Caching Anthropic (`cache_control: ephemeral`) |
| Repli / erreur | Repli JSON plafonné `0.55`, abstention sans logprobs ou logprobs dégénérés `<= -9000` (jamais `accept`) | Distribution malformée → uniforme, `coveredMass 0`, abstention inconditionnelle |

### Utilisation avancée (moteur explicite)

```ts
import {
  DeepSeekAdapter,
  InMemoryDecisionCache,
  SheikhDecisionEngine,
  type DecisionRequest,
} from './src/index.ts'

const cache = new InMemoryDecisionCache({ maxEntries: 512, ttlMs: 300_000 })

const request: DecisionRequest = {
  state: 'Texte utilisateur non fiable…',
  questions: [
    { kind: 'noul', id: 'injection', prompt: 'Tentative de détournement ?' },
    { kind: 'choice', id: 'route', prompt: 'Voie ?', options: ['fast_single', 'deep_single', 'multi_expert', 'other'], debias: 'auto' },
    { kind: 'score', id: 'complexite', prompt: 'Complexité ?', scale: 5 },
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
    domainRubric: 'RUBRIQUE MÉTIER DE CONFIANCE…',
  }),
  policy: { minConfidence: 0.60, maxNormalizedEntropy: 0.50 },
  cache, // optionnel ; désactivé par défaut
})

const response = await engine.decide(request)
for (const decision of response.decisions) {
  console.log(decision.id, decision.recommendation, decision.confidence, decision.cacheHit)
}
console.log(response.usage.cacheHits, response.usage.adaptiveDebiasTriggered, response.latencyMs)
```

Sans adaptateur fourni ou avec une clé vide, l'Étage 0 continue de fonctionner ; toute question nécessitant l'API lève `SdeError('NOT_CONFIGURED')`.

## Architecture

| Fichier | Rôle |
| :--- | :--- |
| `src/types.ts` | Contrat public : questions, décisions, métriques, politique, `SdeUsageSummary`, `SdeError`, tarifs officiels. |
| `src/math.ts` | `logAddExp`, `logSumExp`, `temperatureSoftmax`, confiances, MAD, entropie normalisée, bandes, marge/ratio, Brier, NLL, ECE, `fitTemperature` (grille log `[0.1, 20.0]`). |
| `src/sanitize.ts` | Validation stricte de `DecisionRequest`, contrôles C0/DEL/C1, caractères Unicode de format `\p{Cf}` et tags, échappement XML, HTTPS + hôte ancré, refus localhost/IP privées par défaut. |
| `src/policy.ts` | Fusion/validation de politique, températures granulaires et `evaluatePolicy` fail-closed. |
| `src/deterministic.ts` | Étage 0 : règles composables et constructeurs de décisions déterministes. |
| `src/cache.ts` | Cache LRU borné avec expiration, clés SHA-256 et copies gelées. |
| `src/budget.ts` | Réservation partagée avant chaque tentative, secours compris. |
| `src/http.ts` | Briques partagées : transport POST durci, lecture bornée `262 144` octets, retry borné, redirection récursive `error.cause`, en-têtes validés, XML/questions, rubrique. |
| `src/openai-core.ts` | Cœur OpenAI-compatible partagé (Mode A) : logprobs log-space, `rawLogits`, détecteur dégénéré, `debias auto|cyclic|none`, batching `multi`, repli JSON, provenance paramétrée. |
| `src/deepseek-adapter.ts` | Adaptateur DeepSeek strict rétrocompatible v1.1 (provenances `deepseek_*`, `api.deepseek.com` par défaut, `cacheScope` `deepseek-strict`, `costRates` officiels). |
| `src/openai-compatible-adapter.ts` | Adaptateur universel OpenAI-compatible : présets `deepseek`, `kimi`, `openai`, `openrouter`, `together`, `fireworks`, `mistral`, `custom` (vLLM). |
| `src/anthropic-adapter.ts` | Adaptateur natif Claude (Mode B, `claude-haiku-4-5`) : `tool_use` forcé, batching `sde_decisions_batch`, Prompt Caching, TVD, plafond 1 passe `0.82`, `maxTokens 160`. |
| `src/failover-adapter.ts` | Bascule automatique multi-fournisseurs, circuit breaker léger, `rubricHash`/`cacheScope` combinés, `costRates` max, plafond le plus strict, compteurs `failoverCount`/`lastUsedIndex`. |
| `src/factory.ts` | Façade `createDecisionEngine`, presets `strict` / `balanced` / `fast`, `batchMode`, `samplingTemperature`, `fallbacks`. |
| `src/engine.ts` | Orchestration : validation, Étage 0, cache, adaptateur, recalcul indépendant (plafonds Anthropic compris), politique, latence/usage. |
| `src/index.ts` | Exports publics. |
| `bench/accounting-ch-routing.ts` | Suite A : 60 cas suisses, rubrique, 4 questions, Étage 0 générique, routeur regex de référence. |
| `bench/generic-suite.ts` | Suite B : 40 cas AA Decision-style, rubrique générique. |
| `bench/stats.ts` | Plis stratifiés, percentiles, Brier normalisé / NLL / ECE. |
| `bench/live-budget.ts` | Options CLI live, tarifs peak conservateurs par fournisseur (`getProviderPeakRates`), usage OpenAI/Anthropic natif, réservation budget pessimiste, erreur `BudgetExceededError`. |
| `bench/run-bench.ts` | Runner hors ligne 100 cas (`ENGINE_VERSION = '1.4.0'`), CV 5-fold OOF, coûts bout-en-bout, mode `--live` opt-in `--batch`/`rawLogits` à lecture bornée. |
| `tests/` | Scénarios testés : maths, sécurité, DeepSeek v1.1, moteur, cache, budget, benchmark, fournisseurs v1.2, Anthropic Mode B, façade, durcissement v1.2, lot v1.3 (log-space, dégénéré, batching, failover, défauts 2026). |
| `LICENSE` | Apache License 2.0 (Copyright 2026 Sheikh Technologies). |

## Contrat de décision

| Primitive | Distribution | Décision | Confiance |
| :--- | :--- | :--- | :--- |
| `noul` | `[pOui, pNon]` | `answer: boolean` | `|2p - 1|` |
| `choice` (2..20 options) | ordre des options | `answer: string` | `max(0, (pMax - 1/n) / (1 - 1/n))` |
| `score` (échelle 2..20) | valeurs `0..scale-1` | `score` (moyenne) + `mad` + `roundedScore` | `max(0, 1 - MAD / MAD_uniforme)` |

Chaque décision porte `normalizedEntropy`, `entropyBand` (`clear` < 0.16, `uncertain` ≤ 0.50, `very_uncertain` > 0.50), `margin`, `ratio`, `coveredMass`, `source`, `recommendation` (`accept` / `escalate` / `abstain`) et éventuellement `cacheHit: true` ou `adaptiveDebiasTriggered`. Les sources sont `deterministic`, `deepseek_logprobs`, `deepseek_fallback_json`, `deepseek_abstain_no_logprobs`, `openai_compatible_logprobs`, `openai_compatible_fallback_json`, `openai_compatible_abstain_no_logprobs`, `anthropic_structured_single`, `anthropic_structured_consensus` et `anthropic_abstain_malformed`.

`coveredMass` est la masse brute capturée sur les symboles autorisés **avant** renormalisation par température. Les métriques renvoyées par un adaptateur ou une règle déterministe ne sont jamais crues sur parole : le moteur les **recalcule depuis `probabilities`** (confiance, entropie, bande, marge, ratio, réponse, `score`, `mad`, `roundedScore`) avec une tolérance `1e-9`, et rejette toute incohérence par `MALFORMED_RESPONSE`. Pour les replis JSON `deepseek_fallback_json` et `openai_compatible_fallback_json`, le plafond `0.55` est vérifié explicitement : la confiance doit valoir `min(confiance_calculée, 0.55)`. Pour `anthropic_structured_single`, le moteur vérifie que la confiance vaut `min(confiance_calculée, plafond adaptateur)` avec `maxSinglePassConfidence` dans `(0, 0.90]` (défaut `0.82`) ; `anthropic_structured_consensus` est libéré du plafond puisqu'il résulte du consensus dégonflé par TVD. Pour **toute provenance d'abstention** (`anthropic_abstain_malformed`, `deepseek_abstain_no_logprobs`, `openai_compatible_abstain_no_logprobs`), le moteur exige une distribution **uniforme** et `coveredMass = 0` (sinon `MALFORMED_RESPONSE`), et la politique force `recommendation: 'abstain'` avec `LOW_COVERED_MASS`, **même** avec une politique permissive (`minCoveredMass: 0`, `minConfidence: 0`, `maxNormalizedEntropy: 1`, `minMargin: 0`) : jamais `accept`. Toute décision marquée `degenerateLogprobs: true` (top_logprobs écrasés `<= -9000`) force de même `abstain` / `DEGENERATE_LOGPROBS`. Les décisions Mode A exposent `rawLogits` (logits de classe relatifs au max, sans underflow) utilisés par la calibration OOF `--live`.

Les coûts estimés dépendent du modèle exact. Si le tarif manque, le coût vaut `null` et une demande plafonnée est bloquée avant envoi. En cas de secours configuré sous plafond, seule l’estimation haute est disponible. Le coût hors pointe reste `null` pour éviter de mélanger les grilles tarifaires. La classe par défaut sert de minimum. La plus stricte des classes définies sur le moteur et sa politique prévaut.

## Politique fail-closed

| Seuil | Défaut | Effet en cas d'échec |
| :--- | :--- | :--- |
| validité des métriques | `Number.isFinite` + `[0, 1]` | `INVALID_METRICS` (jamais `accept`) |
| `minCoveredMass` | `0.50` | `LOW_COVERED_MASS` |
| `minConfidence` | `0.60` | `LOW_CONFIDENCE` |
| `maxNormalizedEntropy` | `0.50` | `HIGH_ENTROPY` |
| `minMargin` | `0.15` | `LOW_MARGIN` |
| `temperature` | `1.0` | softmax de base |
| `temperatureByKind` | `{}` | `noul` / `choice` / `score` |
| `temperatureByQuestionId` | `{}` | priorité maximale, avant `kind` |
| `escalateOnUncertain` | `true` | `escalate` si vrai, sinon `abstain` |

Ordre : validité des métriques, masse couverte, confiance, entropie, marge. `NaN`, `Infinity`, une borne hors `[0, 1]` ou une métrique absente donnent `INVALID_METRICS`, avec `escalate` ou `abstain` selon la politique, jamais `accept`. Exception prioritaire : les provenances d'abstention (`anthropic_abstain_malformed`, `*_abstain_no_logprobs`) forcent `abstain` / `LOW_COVERED_MASS` quels que soient les seuils. Les cartes de températures sont validées dans `(0, 10]`, avec clés `kind` strictes et identifiants de question non vides, sans contrôle, ≤ 128 caractères. `validateDecisionRequest` rejette une `policy` fournie non-objet (`null`, tableau, primitive). L'adaptateur revalide toute la politique via `resolvePolicy` même appelé directement hors moteur.

## Sécurité et anti-injection

- **Données non fiables** : `state` est assaini par code point puis isolé dans `<sde_untrusted_state>`. Sont supprimés les contrôles C0/DEL/C1 hors tabulation, LF et CR, tous les caractères Unicode de format (`\p{Cf}` : soft hyphen, ZWSP, bidi, `U+061C`, `U+180E`, `U+2061–U+2064`, `U+206A–U+206F`, BOM, etc.) et les tags `U+E0000–U+E007F`. `&`, `<`, `>` sont ensuite échappés en entités XML.
- **Configuration applicative de confiance** : `prompt`, `options`, `positiveLabel`/`negativeLabel`, `lowLabel`/`highLabel` et `domainRubric` sont échappés XML avant envoi mais relèvent de la **configuration de confiance** de l'application. **Ne jamais y injecter directement du texte utilisateur brut** : un tel texte doit passer par `state`. Les contrôles C0/DEL sont interdits dans `prompt`, les labels, `options` et `domainRubric` (`≤ 6 000` caractères pour cette dernière). Les IDs sont uniques, non vides, ≤ 128 caractères, sans contrôle.
- **Repli JSON** : la confiance est plafonnée à `0.55`. Avec `minConfidence = 0.60` par défaut, il n'est jamais accepté. Baisser `minConfidence <= 0.55` (et les autres seuils) permet explicitement d'accepter une décision `deepseek_fallback_json` ; cette décision reste tracée par sa `source`.
- **SSRF** : `validateEndpointUrl` impose HTTPS, refuse les identifiants et les ports non standard, et n'autorise que des hôtes exacts (liste blanche sans wildcard). Par défaut (`allowPrivateNetwork: false`), `localhost`, `*.localhost`, les IP littérales loopback/privées/link-local/métadonnées/multicast/réservées (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `fc00::/7`, `fe80::/10`, `::1`, `::`, IPv4 mappées `::ffff:127.0.0.1`, formes numériques/octales/hexadécimales normalisées par `URL`) sont refusés. `allowPrivateNetwork: true` est un opt-in explicite **réservé à `provider: 'custom'`** (vLLM/SGLang/proxy interne de confiance), refusé pour les autres fournisseurs. `endpoint`, `allowedHosts`, `allowPrivateNetwork` et `apiKey` sont une **configuration opérateur de confiance** : ne jamais les dériver d'une entrée locataire ou utilisateur. Chaque adaptateur reste ancré par défaut sur l'hôte de son preset : `api.deepseek.com` pour `DeepSeekAdapter`, `api.moonshot.ai` (Kimi), `api.openai.com`, `openrouter.ai`, `api.together.xyz`, `api.fireworks.ai`, `api.mistral.ai`, `api.anthropic.com` (Claude). Un provider `custom` exige un `endpoint` HTTPS explicite et ancre les hôtes sur l'hôte de cet endpoint, ou sur `allowedHosts` s'il est fourni explicitement. L'endpoint et la liste blanche sont validés **dès le constructeur** (`AnthropicAdapter`, `OpenAICompatibleAdapter`) en plus de `decide()`. Une redirection n'est jamais suivie (`redirect: 'error'`).
- **Transport** : `redirect: 'error'`, `AbortController + minuterie de 10 000 ms` par défaut. Corps de réponse lu de façon bornée via `response.body.getReader()`, défaut `maxResponseBytes = 262_144` (256 KiB) ; dépassement, `Content-Length` trop grand ou UTF-8 invalide donnent `MALFORMED_RESPONSE`. Sans flux lisible (`response.body` absent), le fallback `response.text()` n'est accepté que si `Content-Length` est un entier valide `<= maxResponseBytes`, et la taille réelle en octets est revérifiée après lecture (sinon `MALFORMED_RESPONSE`). En `--live`, le clone servant à extraire l'usage est lu via le même `readBoundedText`. Les tokens `top_logprobs` de plus de 64 caractères sont rejetés.
- **Retry borné** : `maxRetries = 1` (2 tentatives au total), `retryBaseDelayMs = 150`, délai exponentiel plafonné à 2 000 ms. Retry uniquement sur erreur réseau transitoire, `408`, `429` ou `5xx` ; `Retry-After` numérique respecté et plafonné à 2 000 ms. Jamais de retry sur `400`, `401`, `403`, `404`, `422`, `302`/redirection, ni sur `INVALID_INPUT`, `INVALID_URL` ou une réponse malformée. La détection de redirection inspecte récursivement la chaîne `error.cause` (profondeur 5), donc `TypeError('fetch failed', { cause: Error('unexpected redirect') })` n'est pas rejoué.
- **En-têtes supplémentaires** : `headers` (ex. `HTTP-Referer`, `X-Title` pour OpenRouter) sont validés (nom token, valeur sans contrôle, ≤ 1 024 caractères) et ne peuvent jamais surcharger `Authorization`, `Content-Type`, `x-api-key`, `anthropic-version` ou les en-têtes de transport. `AnthropicAdapter` envoie `x-api-key` et `anthropic-version: 2023-06-01`, jamais `Authorization`.
- **Batching & failover** : `batchMode: 'multi'` envoie le préfixe non fiable une seule fois ; tout slot Mode A non aligné ou choice nécessitant une 2e passe retombe en appel ciblé pour la seule question concernée. `FailoverDecisionAdapter` ne bascule jamais sur `INVALID_INPUT`, `INVALID_URL`, `NOT_CONFIGURED`, `COST_UNKNOWN`, `BUDGET_EXCEEDED`, `MODEL_FORBIDDEN` ou `DATA_CLASS_FORBIDDEN`, ne propage aucune erreur brute inconnue (convertie en `UPSTREAM_FAILED`), met les membres en cooldown après `circuitBreakerThreshold` échecs (défaut 3, `30 000 ms`) et retente le primaire si tous sont en cooldown.
- **Mode B Anthropic** : une distribution structurée incomplète, négative, non numérique, de somme nulle ou dont la somme déborde (`Number.MAX_VALUE`, `Infinity`) produit `anthropic_abstain_malformed` (uniforme, `coveredMass 0`, abstention inconditionnelle). Une passe unique est plafonnée à `maxSinglePassConfidence` par mélange minimal vers l'uniforme. Un second passage permuté réaligné mesure la TVD `0.5 × Σ |p1_i − p2_i|` : la distribution moyenne est dégonflée vers l'uniforme de `TVD`, donc deux passes contradictoires donnent une confiance faible et une entropie élevée, jamais `accept`.
- **Erreurs** : `SdeError` n'expose que des messages constants et un statut HTTP numérique. Aucune clé, aucun prompt ni `state` dans les messages ou la télémétrie. Aucun log dans `src/`.

## Débiaisage adaptatif et cache KV

- **`choice.debias`** : `'auto'` est le défaut. En Mode A, un premier passage (identité) est renvoyé directement si `normalizedEntropy < 0.16 && confidence >= 0.85 && coveredMass >= 0.85` (et confiance plafonnée si repli JSON). En Mode B Anthropic, le critère clair est `normalizedEntropy < 0.40 && confidence >= 0.80`. Sinon, un second passage cyclique (rotation `floor(n/2)`) est exécuté, réaligné et moyenné comme `'cyclic'`. `'none'` force un seul passage ; `'cyclic'` force les deux.
- **Compteurs** : `ChoiceDecision.adaptiveDebiasTriggered` indique le second passage pour la question ; `AdapterUsage.adaptiveDebiasTriggered` et `SdeUsageSummary.adaptiveDebiasTriggered` totalisent uniquement les déclenchements sur les questions **`choice`** (un second passage `auto` sur `noul` ou `score` côté Anthropic n'est pas compté). `SdeUsageSummary.cacheHits` totalise les décisions servies par le cache LRU.
- **Rubrique KV** : `domainRubric` est validée (chaîne non vide, ≤ 6 000 caractères, aucun contrôle), échappée, puis ajoutée au prompt système constant et au prompt système de repli. Le préfixe système + rubrique est donc identique pour tous les appels du service et bénéficie du KV Cache Hit DeepSeek (`0.003–0.006 $ / 1M`). `DeepSeekAdapter.rubricHash` (128 bits hexadécimal) entre dans la clé de cache.
- **Cache LRU** optionnel. La clé SHA-256 inclut le profil, le modèle, la classe, le client, la rubrique, le dossier, la question et les paramètres de décision. Cache désactivé avec secours, sans Web Crypto, sans profil isolé ou sans identifiant client pour les classes interne, confidentielle et restreinte. En environnement partagé, toujours fournir un identifiant client fiable et une classe explicite. La question est conservée en mémoire. Ne jamais y placer de secret.

## Benchmark 100 cas, hors ligne et simulé

> **Transparence capitale :** le mode par défaut utilise un transport simulé injecté et des logprobs fabriqués par un générateur déterministe. **Les métriques, latences et coûts ci-dessous ne sont pas des mesures live DeepSeek et ne démontrent aucune équivalence réelle avec Gemini Decision 2.** Ils valident la mécanique, la méthodologie de validation croisée, les coûts et les garde-fous. Le mode `--live` (`--provider=deepseek|kimi|openai|anthropic`, `--batch` optionnel, tarifs peak conservateurs par fournisseur pour `--max-usd`) n'a pas été exécuté. Les cibles Gemini Decision 2 (Brier ≤ 0,14, ECE ≤ 0,05, P50 ≤ 350 ms sur DeepSeek) sont affichées comme référence, pas comme preuve.

### Données et méthodologie

- **Suite A Accounting (60 cas)** : 10 `local_only`, 10 `other` (dont 2 dépassements > 3 500 caractères), 25 `fast_single`, 9 `deep_single`, 6 `multi_expert`, 7 domaines, 8 injections (dont bidi `U+202E`, XML/rôle, anglais/français), 6 pièges facture + TVA, paraphrases locales et hors-périmètre variées. Étage 0 générique et structurel : 20 cas / 80 questions résolus sans API. L'Étage 0 n'applique `OUT_OF_SCOPE` que sans aucun signal métier (comptable, fiscal, bancaire, paie ou entreprise).
- **Suite B générique (40 cas)** : 14 `noul` (factuel / conformité / sécurité), 13 `choice` (4 triage e-mail, 4 intention produit, 5 support), 13 `score` (urgence, gravité, qualité `0..4`), 6 erreurs simulées injectées.
- **Validation croisée 5-fold stratifiée** : pour chaque suite, la température est ajustée par `fitTemperature` sur 4 plis (route Accounting : uniquement les cas en ligne ; température appliquée à la seule question `route` via `temperatureByQuestionId`) puis évaluée sur le pli tenu à l'écart. Les métriques « raw » sont à `T = 1` sur tous les cas ; les métriques « calibrated OOF » sont hors échantillon.
- **Métriques** : précision, Brier multiclasse normalisé `/ 2` (dans `[0, 1]`), ECE 10 bacs sur la probabilité de la classe prédite (`pMax`), NLL, latences simulées P50/P95, taux de hit KV, taux de 1er vs 2e passage `auto`.
- **Cache KV simulé** : préfixe système + rubrique crédité comme hit après le premier appel ; préfixe d'état crédité seulement dans un même dossier ; aucun crédit inter-dossiers pour l'état.

### Résultats par suite : raw (T = 1) vs OOF calibré (5-fold)

| Suite | Mode | Accuracy | Brier normalisé | ECE 10 bacs | NLL | P50 / P95 simulés | Hit KV | Appels | `auto` 1-pass / 2-pass |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Accounting (60) | raw | 0,916667 | 0,081736 | 0,073122 | 0,468241 | 212 / 271 ms | 0,857514 | 188 | 52 / 28 sur 80 |
| Accounting (60) | OOF calibré | 0,916667 | 0,077885 | 0,011041 | 0,373965 | 271 / 330 ms | 0,845764 | 228 | 12 / 68 sur 80 |
| Générique (40) | raw | 0,850000 | 0,145588 | 0,127283 | 0,709527 | 140 / 199 ms | 0,768996 | 44 | 9 / 4 sur 13 |
| Générique (40) | OOF calibré | 0,850000 | 0,138537 | 0,083218 | 0,561560 | 140 / 199 ms | 0,723366 | 53 | 0 / 13 sur 13 |
| **Tous (100)** | **raw** | **0,890000** | **0,107277** | **0,094786** | **0,564755** | **140 / 271 ms** | **0,845453** | **232** | **61 / 32 sur 93** |
| **Tous (100)** | **OOF calibré** | **0,890000** | **0,102146** | **0,039912** | **0,449003** | **199 / 330 ms** | **0,829191** | **281** | **12 / 81 sur 93** |

- Températures OOF Accounting : `[1,520405, 1,669277, 1,657388, 1,662086, 1,803302]`.
- Températures OOF génériques : `[1,649856, 1,667719, 1,860805, 1,986146, 1,840003]`.
- **Périmètre des métriques Accounting** : les métriques globales portent sur les 60 cas de la porte complète et **incluent les 20 cas résolus par l'Étage 0** (one-hot, donc Brier et NLL nuls), ce qui tire mécaniquement Brier/NLL/ECE vers le bas. La justesse de la seule route en ligne (40 cas) est différente : **35/40 = 0,875** (la justesse globale 55/60 = 0,916667 ajoute les 20 cas Étage 0).
- **Lecture honnête** : la baisse NLL/Brier/ECE est une propriété du jeu simulé et de la CV 5-fold, pas une preuve de généralisation sur DeepSeek. Le débiaisage `auto` montre l'effet attendu : 52 questions claires sur 80 en un passage à T = 1 côté Accounting, puis 12 seulement après élévation de température, car la confiance baisse et davantage de cas basculent en zone grise. Le surcoût de 2e passage est donc visible dans les appels (188 → 228) et la latence simulée.
- Les cibles de référence `GEMINI_DECISION_2_REFERENCE` sont incluses dans le JSON avec l'avertissement `Les métriques hors ligne sont simulées et ne démontrent aucune performance live DeepSeek.`

### Plan regex de référence (60 cas)

| Indicateur | Valeur |
| :--- | ---: |
| Appels de routage, tous `thinking` | 87 |
| `needs_focus` | 9 |
| Fausses escalades `fast_single` → 3 appels | 10 |
| Pièges regex étiquetés | 10 (dont 6 facture + TVA) |
| Appels inutiles sur `local_only`/`other` | 18 |
| Cas `multi_expert` manqués | 6 |

### Coût bout-en-bout Accounting : Plan regex de référence vs SDE + routage gradué

Hypothèses affichées : scénario réaliste `fast_single` 350 tokens sans thinking, `deep_single` 1 200 avec thinking, `multi_expert` 3 200 au total ; routeur regex de référence tout en thinking estimé à 1 200 (single) / 3 200 (collaboratif). Scénario plafond : routeur regex de référence 4 096 (single) / 2×4 096 + 8 192 (collaboratif) ; SDE gradué fast 1 024, deep 4 096, multi 2×4 096 + 8 192. Entrée estimée, cache miss intégral en aval, tarifs `deepseek-flash` décembre 2026, conversion CHF fixe à 0,80 USD/CHF. Les routes OOF calibrées donnent : 21 `fast_single`, 12 `deep_single`, 7 `multi_expert`, 10 `local_only`, 10 `other` (prédictions simulées, pas vérité terrain).

| Scénario | Approche | Appels | Prompt | Sortie | USD off-peak / peak | CHF off-peak / peak |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Réaliste moyen | Plan regex de référence | 87 | 74 554 | 97 200 | 0,069503 / 0,139006 | 0,055602 / 0,111205 |
| Réaliste moyen | SDE + routage gradué | 282 (228 porte + 54 aval) | 179 367 | 44 378 | 0,036907 / 0,073814 | 0,029526 / 0,059051 |
| Plafond `max_tokens` | Plan regex de référence | 87 | 74 554 | 430 080 | 0,269231 / 0,538462 | 0,215385 / 0,430770 |
| Plafond `max_tokens` | SDE + routage gradué | 282 (228 porte + 54 aval) | 179 367 | 185 572 | 0,121624 / 0,243247 | 0,097299 / 0,194598 |

- **Économie estimée bout-en-bout** : **46,90 %** en scénario réaliste (0,032596 USD / 0,026077 CHF off-peak), **54,83 %** au plafond (0,147608 USD / 0,118086 CHF off-peak). Les pourcentages sont identiques peak/off-peak car tous les tarifs doublent.
- **Détail porte SDE** : 228 appels, 133 717 prompts (113 093 hits, 20 624 misses), 228 sorties, coût de porte 0,003570 USD off-peak / 0,007139 USD peak (0,002856 / 0,005711 CHF). Coût aval réaliste 0,033338 USD off-peak (0,026670 CHF), au plafond 0,118054 USD off-peak (0,094443 CHF).
- **Pour 1 000 cas** : réaliste 1,158385 USD (routeur regex de référence) contre 0,615120 USD (SDE gradué) off-peak ; plafond 4,487185 USD contre 2,027060 USD.
- Le total de 282 appels SDE est supérieur aux 87 appels du routeur regex de référence : le gain vient de la sortie 1 token de la porte, du cache de préfixe et de l'absence de thinking sur `fast_single`, pas d'un nombre d'appels plus faible. Les appels `thinking` évités concernent la porte ; le coût aval escaladé reste inclus dans les totaux ci-dessus.

## Limites et suite

- **Aucun appel réseau réel** n'a été effectué dans ce lot, pour aucun des quatre fournisseurs `--live`. Qualité réelle (Brier/ECE, latence, `prompt_cache_hit_tokens`, `cache_read_input_tokens` Anthropic, tarifs 2026) restent à confirmer par `--live` budgété avant activation. Les tarifs Anthropic/OpenAI/Kimi de `--max-usd` sont des plafonds conservateurs majorés, pas des factures contractuelles.
- **Mode B Anthropic** : les probabilités de Claude sont une distribution déclarée par le modèle via outil, pas des logprobs natifs. Le plafond 1 passe (`0.82` par défaut) et le dégonflement TVD sont des garde-fous honnêtes, pas une preuve de calibration ; la calibration réelle devra être mesurée par `--provider=anthropic`.
- **Pas encore intégré à une application métier** : aucun dépôt client n'est requis pour utiliser ou tester SDE Core. L'intégration ultérieure devra brancher SDE devant l'orchestrateur applicatif, choisir l'exposition réseau (Cloudflare Workers ou proxy Desktop), respecter le consentement IA / la notice de sous-traitants et refaire une recette réelle.
- **Pas de test de charge** ni d'exécution dans `workerd`/`wrangler` ; compatibilité Workers vérifiée statiquement par les Web Standards purs dans `src/`.
- **Retry et redirections** : une redirection imposée par `fetch` avec `redirect: 'error'` est traitée comme non rejouable en inspectant récursivement `error.cause` (profondeur 5), y compris `TypeError('fetch failed', { cause })` de Node 24/undici ; un échec réseau générique reste rejouable dans la limite de `maxRetries`.
- **Sécurité sémantique** : l'échappement XML et le filtrage invisible/bidi bloquent l'injection de structure et le masquage, pas une manipulation sémantique du modèle. La défense en profondeur reste le symbole unique contraint, les seuils en code, le recalcul des métriques, les plafonds de confiance et le dégonflement TVD.
- **Contraintes respectées** : `package.json` v1.4.0 sans `dependencies` ni `devDependencies`, aucun import `node:*`, `process.env`, `eval`, `Function` ou `child_process` dans `src/`, aucune installation, aucune modification de dépôt externe.

## Licence

SDE Core est distribué sous **Apache License 2.0** (Copyright 2026 Sheikh Technologies), voir [`LICENSE`](./LICENSE). Les offres SDE Cloud et SDE Entreprise restent des produits distincts hors de ce dépôt open source.
