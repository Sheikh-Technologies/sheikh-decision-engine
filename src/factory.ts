/**
 * SDE v1.3 — façade 5 lignes : createDecisionEngine(options).
 *
 * Trois profils prêts à l'emploi (`strict`, `balanced`, `fast`), n'importe
 * quel fournisseur BYOK : DeepSeek, Kimi, OpenAI, Anthropic Claude, OpenRouter,
 * Together, Fireworks, Mistral ou serveur vLLM/SGLang privé (custom), et
 * bascule automatique optionnelle via `fallbacks`.
 */

import { InMemoryDecisionCache } from './cache.ts'
import { AnthropicAdapter } from './anthropic-adapter.ts'
import type { DeterministicRule } from './deterministic.ts'
import { FailoverDecisionAdapter } from './failover-adapter.ts'
import { isRecord, type SdeFetch } from './http.ts'
import { OpenAICompatibleAdapter, type OpenAICompatibleProvider } from './openai-compatible-adapter.ts'
import { resolvePolicy } from './policy.ts'
import { SheikhDecisionEngine } from './engine.ts'
import {
  SdeError,
  type AdapterCostRates,
  type BatchMode,
  type ChoiceDebiasMode,
  type DataClass,
  type DecisionAdapter,
  type DecisionPolicy,
  type TrustPolicy,
} from './types.ts'

export type SdeProvider = OpenAICompatibleProvider | 'anthropic'
export type SdePreset = 'strict' | 'balanced' | 'fast'

export interface SdePresetDefinition {
  readonly description: string
  readonly debias: ChoiceDebiasMode
  readonly policy: DecisionPolicy
}

export const SDE_FACTORY_PRESETS: Readonly<Record<SdePreset, SdePresetDefinition>> = Object.freeze({
  strict: Object.freeze({
    description: 'Haute confiance : seuils élevés et débiaisage cyclique systématique.',
    debias: 'cyclic',
    policy: Object.freeze({
      minConfidence: 0.80,
      maxNormalizedEntropy: 0.35,
      minMargin: 0.25,
      minCoveredMass: 0.70,
      temperature: 1.0,
      escalateOnUncertain: true,
      temperatureByKind: Object.freeze({}),
      temperatureByQuestionId: Object.freeze({}),
    }),
  }),
  balanced: Object.freeze({
    description: 'Défaut : seuils SDE v1.1 et débiaisage automatique sur zone grise.',
    debias: 'auto',
    policy: Object.freeze({
      minConfidence: 0.60,
      maxNormalizedEntropy: 0.50,
      minMargin: 0.15,
      minCoveredMass: 0.50,
      temperature: 1.0,
      escalateOnUncertain: true,
      temperatureByKind: Object.freeze({}),
      temperatureByQuestionId: Object.freeze({}),
    }),
  }),
  fast: Object.freeze({
    description: 'Rapide et économique : passage unique et seuils assouplis.',
    debias: 'none',
    policy: Object.freeze({
      minConfidence: 0.50,
      maxNormalizedEntropy: 0.70,
      minMargin: 0.10,
      minCoveredMass: 0.40,
      temperature: 1.0,
      escalateOnUncertain: true,
      temperatureByKind: Object.freeze({}),
      temperatureByQuestionId: Object.freeze({}),
    }),
  }),
})

const PROVIDERS: readonly SdeProvider[] = [
  'deepseek', 'kimi', 'openai', 'gemini', 'ollama', 'anthropic', 'openrouter', 'together', 'fireworks', 'mistral', 'custom',
]
const PRESETS: readonly SdePreset[] = ['strict', 'balanced', 'fast']
const DEBIAS_MODES: readonly ChoiceDebiasMode[] = ['auto', 'none', 'cyclic']

interface AdapterConfigBase {
  readonly provider: SdeProvider
  readonly apiKey: string
  readonly model?: string
  readonly endpoint?: string
  readonly allowedHosts?: readonly string[]
  /** Opt-in explicite réservé à `provider: 'custom'` (vLLM/proxy interne de confiance). */
  readonly allowPrivateNetwork?: boolean
  readonly domainRubric?: string
  readonly maxRetries?: number
  readonly timeoutMs?: number
  readonly fetch?: SdeFetch
  readonly headers?: Readonly<Record<string, string>>
  /** Température d'échantillonnage Mode A dans (0, 2] ; défaut 1. */
  readonly samplingTemperature?: number
  /** 'single' (défaut) ou 'multi'. */
  readonly batchMode?: BatchMode
  /** Tarifs explicites optionnels pour un modèle non référencé (jamais hérités d'un autre modèle). */
  readonly costRates?: AdapterCostRates
}

export interface CreateDecisionEngineFallback extends AdapterConfigBase {
  readonly debias?: ChoiceDebiasMode
}

export interface CreateDecisionEngineOptions extends AdapterConfigBase {
  readonly preset?: SdePreset
  readonly cache?: boolean | InMemoryDecisionCache
  readonly deterministicRules?: readonly DeterministicRule[]
  readonly policy?: Partial<DecisionPolicy>
  readonly debias?: ChoiceDebiasMode
  /** Politique de confiance réglée une fois : modèles et classes autorisés. */
  readonly trust?: TrustPolicy
  /** Plafond ferme USD par demande (retries et replis inclus). */
  readonly maxCostUsd?: number
  /** Classe de donnée par défaut quand la demande n'en précise pas. */
  readonly defaultDataClass?: DataClass
  /** Adaptateurs de secours ordonnés, enveloppés dans FailoverDecisionAdapter. */
  readonly fallbacks?: readonly CreateDecisionEngineFallback[]
}

function validateAdapterConfig(config: AdapterConfigBase): void {
  if (!isRecord(config)) throw new SdeError('INVALID_INPUT')
  if (typeof config.provider !== 'string' || !(PROVIDERS as readonly string[]).includes(config.provider)) {
    throw new SdeError('INVALID_INPUT')
  }
  if (typeof config.apiKey !== 'string' || config.apiKey.trim().length === 0) {
    throw new SdeError('INVALID_INPUT')
  }
  if (config.headers !== undefined && config.provider === 'anthropic') {
    throw new SdeError('INVALID_INPUT')
  }
  if (config.allowPrivateNetwork !== undefined && typeof config.allowPrivateNetwork !== 'boolean') {
    throw new SdeError('INVALID_INPUT')
  }
  if (config.allowPrivateNetwork === true && config.provider !== 'custom' && config.provider !== 'ollama') {
    throw new SdeError('INVALID_INPUT')
  }
  if (config.batchMode !== undefined && config.batchMode !== 'single' && config.batchMode !== 'multi') {
    throw new SdeError('INVALID_INPUT')
  }
  if (
    config.samplingTemperature !== undefined &&
    (typeof config.samplingTemperature !== 'number' ||
      !Number.isFinite(config.samplingTemperature) ||
      config.samplingTemperature <= 0 ||
      config.samplingTemperature > 2)
  ) {
    throw new SdeError('INVALID_INPUT')
  }
}

function createAdapterFromConfig(config: AdapterConfigBase, debias: ChoiceDebiasMode): DecisionAdapter {
  const provider = config.provider as SdeProvider
  if (provider === 'anthropic') {
    return new AnthropicAdapter({
      apiKey: config.apiKey,
      model: config.model,
      endpoint: config.endpoint,
      allowedHosts: config.allowedHosts,
      domainRubric: config.domainRubric,
      maxSinglePassConfidence: undefined,
      debias,
      batchMode: config.batchMode,
      maxRetries: config.maxRetries,
      timeoutMs: config.timeoutMs,
      costRates: config.costRates,
      fetch: config.fetch,
    })
  }
  return new OpenAICompatibleAdapter({
    provider,
    apiKey: config.apiKey,
    model: config.model,
    endpoint: config.endpoint,
    allowedHosts: config.allowedHosts,
    allowPrivateNetwork: config.allowPrivateNetwork,
    headers: config.headers,
    domainRubric: config.domainRubric,
    samplingTemperature: config.samplingTemperature,
    batchMode: config.batchMode,
    maxRetries: config.maxRetries,
    timeoutMs: config.timeoutMs,
    costRates: config.costRates,
    fetch: config.fetch,
  })
}

/**
 * Crée un moteur SDE prêt à l'emploi avec l'API du client (BYOK).
 * Exemple : `createDecisionEngine({ provider: 'kimi', apiKey })`.
 */
export function createDecisionEngine(options: CreateDecisionEngineOptions): SheikhDecisionEngine {
  validateAdapterConfig(options)
  const preset = options.preset ?? 'balanced'
  if (!(PRESETS as readonly string[]).includes(preset)) throw new SdeError('INVALID_INPUT')
  const presetDefinition = SDE_FACTORY_PRESETS[preset]
  const debias = options.debias ?? presetDefinition.debias
  if (!DEBIAS_MODES.includes(debias)) throw new SdeError('INVALID_INPUT')
  if (options.policy !== undefined && !isRecord(options.policy)) {
    throw new SdeError('INVALID_INPUT')
  }
  if (
    options.deterministicRules !== undefined &&
    (!Array.isArray(options.deterministicRules) ||
      options.deterministicRules.some((rule) => typeof rule !== 'function'))
  ) {
    throw new SdeError('INVALID_INPUT')
  }
  if (options.fallbacks !== undefined && !Array.isArray(options.fallbacks)) {
    throw new SdeError('INVALID_INPUT')
  }
  const fallbacks = options.fallbacks ?? []
  for (const fallback of fallbacks) {
    validateAdapterConfig(fallback)
    if (fallback.debias !== undefined && !DEBIAS_MODES.includes(fallback.debias)) {
      throw new SdeError('INVALID_INPUT')
    }
  }

  let cache: InMemoryDecisionCache | undefined
  if (options.cache === true) cache = new InMemoryDecisionCache()
  else if (options.cache === false || options.cache === undefined) cache = undefined
  else if (options.cache instanceof InMemoryDecisionCache) cache = options.cache
  else throw new SdeError('INVALID_INPUT')

  const policy = resolvePolicy(presetDefinition.policy, options.policy)
  const primaryAdapter = createAdapterFromConfig(options, debias)
  const adapter: DecisionAdapter = fallbacks.length === 0
    ? primaryAdapter
    : new FailoverDecisionAdapter({
        adapters: [
          primaryAdapter,
          ...fallbacks.map((fallback) => createAdapterFromConfig(fallback, fallback.debias ?? debias)),
        ],
      })

  return new SheikhDecisionEngine({
    adapter,
    policy,
    deterministicRules: options.deterministicRules,
    cache,
    defaultDebias: debias,
    trust: options.trust,
    maxCostUsd: options.maxCostUsd,
    defaultDataClass: options.defaultDataClass,
  })
}
