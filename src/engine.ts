/**
 * SDE v1.1 — moteur : validation, Étage 0, cache LRU optionnel, adaptateur,
 * recalcul indépendant des métriques et politique fail-closed.
 */

import { formatFrenchCostLabel, PessimisticBudgetGuard } from './budget.ts'
import {
  buildIsolatedCacheKey,
  InMemoryDecisionCache,
} from './cache.ts'
import { FailoverDecisionAdapter } from './failover-adapter.ts'
import { DeepSeekAdapter } from './deepseek-adapter.ts'
import type { DeterministicRule } from './deterministic.ts'
import {
  choiceConfidence,
  entropyBand,
  marginAndRatio,
  normalizedEntropy,
  noulConfidence,
  scoreStats,
} from './math.ts'
import {
  applyPolicy,
  assertModelAndDataClassAllowed,
  effectiveTemperature,
  formatFrenchAbstainReason,
  isAbstainSource,
  isValidDataClass,
  isValidDecisionRisk,
  resolvePolicy,
  validateTenantId,
  validateTrustPolicy,
} from './policy.ts'
import { validateDecisionRequest } from './sanitize.ts'
import {
  DEEPSEEK_FLASH_RATES_OFF_PEAK,
  DEEPSEEK_FLASH_RATES_PEAK,
  SdeError,
  estimateUsageCostUsd,
  type AdapterCostRates,
  type TokenRates,
  type AdapterUsage,
  type ChoiceDebiasMode,
  type CostStatus,
  type DataClass,
  type Decision,
  type DecisionAdapter,
  type DecisionPolicy,
  type DecisionQuestion,
  type DecisionRequest,
  type DecisionResponse,
  type DecisionRisk,
  type DecisionSource,
  type SdeUsageSummary,
  type SimpleDecisionRequest,
  type SimpleDecisionResult,
  type TrustPolicy,
} from './types.ts'

const METRIC_TOLERANCE = 1e-9
const PROBABILITY_SUM_TOLERANCE = 1e-6
const ADAPTER_SOURCES: readonly DecisionSource[] = [
  'deepseek_logprobs',
  'deepseek_fallback_json',
  'deepseek_abstain_no_logprobs',
  'openai_compatible_logprobs',
  'openai_compatible_fallback_json',
  'openai_compatible_abstain_no_logprobs',
  'anthropic_structured_single',
  'anthropic_structured_consensus',
  'anthropic_abstain_malformed',
]
const DETERMINISTIC_SOURCES: readonly DecisionSource[] = ['deterministic']
const DEFAULT_ANTHROPIC_SINGLE_PASS_CAP = 0.82
const ANTHROPIC_MAX_SINGLE_PASS_CAP = 0.90
const FALLBACK_SOURCES: readonly DecisionSource[] = [
  'deepseek_fallback_json',
  'openai_compatible_fallback_json',
]

export interface SheikhDecisionEngineOptions {
  /** Sans adaptateur fourni, toute question non déterministe lève NOT_CONFIGURED. */
  readonly adapter?: DecisionAdapter
  readonly policy?: Partial<DecisionPolicy>
  readonly deterministicRules?: readonly DeterministicRule[]
  /** Cache mémoire LRU optionnel ; désactivé tant qu'aucune instance n'est fournie ou si l'isolation est incertaine. */
  readonly cache?: InMemoryDecisionCache
  /** Débiaisage par défaut des questions choice sans `debias` explicite ; défaut 'auto'. */
  readonly defaultDebias?: ChoiceDebiasMode
  /** Politique de confiance réglée une fois : modèles et classes de données autorisés. */
  readonly trust?: TrustPolicy
  /** Plafond ferme USD par demande appliqué par défaut (retries et replis inclus). */
  readonly maxCostUsd?: number
  /** Classe de donnée par défaut quand la demande n'en précise pas. */
  readonly defaultDataClass?: DataClass
}

function isFiniteUnit(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function closeEnough(left: number, right: number): boolean {
  return Math.abs(left - right) <= METRIC_TOLERANCE
}

function malformed(): never {
  throw new SdeError('MALFORMED_RESPONSE')
}

function extractProbabilities(raw: unknown, expectedSize: number): number[] {
  if (!Array.isArray(raw) || raw.length !== expectedSize) malformed()
  let sum = 0
  const probabilities: number[] = []
  for (const value of raw) {
    if (!isFiniteUnit(value)) malformed()
    sum += value
    probabilities.push(value)
  }
  if (Math.abs(sum - 1) > PROBABILITY_SUM_TOLERANCE) malformed()
  return probabilities
}

function argMax(probabilities: readonly number[]): number {
  let bestIndex = 0
  for (let index = 1; index < probabilities.length; index += 1) {
    if (probabilities[index] > probabilities[bestIndex]) bestIndex = index
  }
  return bestIndex
}

/**
 * Valide une décision (adaptateur ou Étage 0) puis recalcule indépendamment
 * toutes les métriques depuis `probabilities` (tolérance 1e-9). Le plafond
 * 0.55 du repli JSON est vérifié explicitement. La recommandation de l'entrée
 * est ignorée : le moteur applique toujours sa propre politique.
 */
function normalizeDecision(
  decision: unknown,
  question: DecisionQuestion,
  allowedSources: readonly DecisionSource[],
  anthropicSinglePassCap: number = DEFAULT_ANTHROPIC_SINGLE_PASS_CAP,
): Decision {
  if (!isRecord(decision)) malformed()
  if (decision.id !== question.id || decision.kind !== question.kind) malformed()
  const source = decision.source as DecisionSource
  if (!allowedSources.includes(source)) malformed()
  if (
    typeof decision.confidence !== 'number' ||
    !Number.isFinite(decision.confidence) ||
    typeof decision.normalizedEntropy !== 'number' ||
    !Number.isFinite(decision.normalizedEntropy) ||
    typeof decision.margin !== 'number' ||
    !Number.isFinite(decision.margin) ||
    typeof decision.ratio !== 'number' ||
    !Number.isFinite(decision.ratio) ||
    !isFiniteUnit(decision.coveredMass)
  ) {
    malformed()
  }

  const base = { ...decision } as Record<string, unknown>
  let probabilities: number[]
  let computedConfidence: number
  let computedEntropy: number
  let computedBand: string
  let computedMargin: number
  let computedRatio: number

  if (question.kind === 'noul') {
    probabilities = extractProbabilities(decision.probabilities, 2)
    if (typeof decision.answer !== 'boolean') malformed()
    const expectedAnswer = probabilities[0] >= 0.5
    if (decision.answer !== expectedAnswer) malformed()
    computedConfidence = noulConfidence(probabilities[0])
    base.answer = expectedAnswer
    base.probabilities = [probabilities[0], probabilities[1]]
  } else if (question.kind === 'choice') {
    probabilities = extractProbabilities(decision.probabilities, question.options.length)
    if (
      typeof decision.answer !== 'string' ||
      !Array.isArray(decision.options) ||
      decision.options.length !== question.options.length ||
      decision.options.some((option, index) => option !== question.options[index])
    ) {
      malformed()
    }
    const expectedAnswer = question.options[argMax(probabilities)]
    if (decision.answer !== expectedAnswer) malformed()
    if (
      decision.adaptiveDebiasTriggered !== undefined &&
      typeof decision.adaptiveDebiasTriggered !== 'boolean'
    ) {
      malformed()
    }
    computedConfidence = choiceConfidence(probabilities)
    base.answer = expectedAnswer
    base.options = [...question.options]
    base.probabilities = [...probabilities]
  } else {
    probabilities = extractProbabilities(decision.probabilities, question.scale)
    const stats = scoreStats(probabilities)
    const expectedRounded = Math.min(question.scale - 1, Math.max(0, Math.round(stats.mean)))
    if (
      decision.scale !== question.scale ||
      typeof decision.score !== 'number' ||
      !Number.isFinite(decision.score) ||
      !closeEnough(decision.score, stats.mean) ||
      typeof decision.mad !== 'number' ||
      !Number.isFinite(decision.mad) ||
      !closeEnough(decision.mad, stats.mad) ||
      typeof decision.roundedScore !== 'number' ||
      !Number.isInteger(decision.roundedScore) ||
      decision.roundedScore !== expectedRounded
    ) {
      malformed()
    }
    computedConfidence = stats.confidence
    base.score = stats.mean
    base.mad = stats.mad
    base.roundedScore = expectedRounded
    base.probabilities = [...probabilities]
  }

  computedEntropy = normalizedEntropy(probabilities)
  computedBand = entropyBand(computedEntropy)
  const extremes = marginAndRatio(probabilities)
  computedMargin = extremes.margin
  computedRatio = extremes.ratio

  let expectedConfidence = computedConfidence
  if (FALLBACK_SOURCES.includes(source)) {
    expectedConfidence = Math.min(computedConfidence, 0.55)
    if (decision.confidence > 0.55 + METRIC_TOLERANCE) malformed()
  } else if (source === 'anthropic_structured_single') {
    // Une passe unique sans logprobs reste plafonnée, cohérente avec l'adaptateur.
    expectedConfidence = Math.min(computedConfidence, anthropicSinglePassCap)
    if (decision.confidence > anthropicSinglePassCap + METRIC_TOLERANCE) malformed()
  } else if (isAbstainSource(source)) {
    // Une provenance d'abstention exige une distribution uniforme et coveredMass = 0.
    if (decision.coveredMass > METRIC_TOLERANCE) malformed()
    const expected = 1 / probabilities.length
    for (const probability of probabilities) {
      if (Math.abs(probability - expected) > METRIC_TOLERANCE) malformed()
    }
  }
  if (
    !closeEnough(decision.confidence, expectedConfidence) ||
    !closeEnough(decision.normalizedEntropy, computedEntropy) ||
    decision.entropyBand !== computedBand ||
    !closeEnough(decision.margin, computedMargin) ||
    !closeEnough(decision.ratio, computedRatio)
  ) {
    malformed()
  }

  if (decision.rawLogits !== undefined) {
    if (!Array.isArray(decision.rawLogits) || decision.rawLogits.length !== probabilities.length) {
      malformed()
    }
    let hasFinite = false
    let maxRaw = Number.NEGATIVE_INFINITY
    for (const raw of decision.rawLogits) {
      if (typeof raw !== 'number' || Number.isNaN(raw) || raw === Number.POSITIVE_INFINITY || raw > METRIC_TOLERANCE) {
        malformed()
      }
      if (raw !== Number.NEGATIVE_INFINITY) {
        hasFinite = true
        if (raw > maxRaw) maxRaw = raw
      }
    }
    if (!hasFinite || Math.abs(maxRaw) > METRIC_TOLERANCE) malformed()
    base.rawLogits = [...decision.rawLogits]
  }
  if (decision.degenerateLogprobs !== undefined) {
    if (typeof decision.degenerateLogprobs !== 'boolean') malformed()
    base.degenerateLogprobs = decision.degenerateLogprobs
  }

  base.source = source
  base.confidence = expectedConfidence
  base.normalizedEntropy = computedEntropy
  base.entropyBand = computedBand
  base.margin = computedMargin
  base.ratio = computedRatio
  delete base.recommendation
  delete base.abstainReason
  delete base.cacheHit
  return base as unknown as Decision
}

function assertAdapterUsage(usage: unknown): AdapterUsage {
  if (!isRecord(usage)) malformed()
  const keys: ReadonlyArray<keyof AdapterUsage> = [
    'promptTokens',
    'completionTokens',
    'cacheHitTokens',
    'cacheMissTokens',
    'apiCalls',
  ]
  for (const key of keys) {
    const value = usage[key]
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) malformed()
    if (key === 'apiCalls' && !Number.isInteger(value)) malformed()
  }
  // Rétrocompatibilité : un adaptateur tiers sans ce compteur vaut 0.
  const adaptiveDebiasTriggered = usage.adaptiveDebiasTriggered === undefined
    ? 0
    : usage.adaptiveDebiasTriggered
  if (
    typeof adaptiveDebiasTriggered !== 'number' ||
    !Number.isInteger(adaptiveDebiasTriggered) ||
    adaptiveDebiasTriggered < 0
  ) {
    malformed()
  }
  return {
    promptTokens: usage.promptTokens as number,
    completionTokens: usage.completionTokens as number,
    cacheHitTokens: usage.cacheHitTokens as number,
    cacheMissTokens: usage.cacheMissTokens as number,
    apiCalls: usage.apiCalls as number,
    adaptiveDebiasTriggered,
  }
}

function zeroUsage(): AdapterUsage {
  return {
    promptTokens: 0,
    completionTokens: 0,
    cacheHitTokens: 0,
    cacheMissTokens: 0,
    apiCalls: 0,
    adaptiveDebiasTriggered: 0,
  }
}

function validateTokenRates(raw: unknown): TokenRates {
  if (!isRecord(raw)) malformed()
  const keys: ReadonlyArray<keyof TokenRates> = ['cacheHitInput', 'cacheMissInput', 'output']
  for (const key of keys) {
    const value = raw[key]
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) malformed()
  }
  return {
    cacheHitInput: raw.cacheHitInput as number,
    cacheMissInput: raw.cacheMissInput as number,
    output: raw.output as number,
  }
}

/**
 * Tarifs utilisés pour les estimations du moteur :
 * - si l'adaptateur expose `costRates`, on les valide et on les applique ;
 * - sinon, retourne `undefined` (coût inconnu, jamais 0 USD muet) ;
 * - rétrocompatibilité : seuls les stubs de test DeepSeek sans `model` ni
 *   `costRates` qui retournent `deepseek_*` conservent les tarifs officiels DeepSeek.
 */
function resolveCostRates(adapter: DecisionAdapter, decisions: readonly Decision[]): AdapterCostRates | undefined {
  const raw = (adapter as { readonly costRates?: unknown }).costRates
  if (raw !== undefined) {
    if (!isRecord(raw)) malformed()
    return {
      offPeak: validateTokenRates(raw.offPeak),
      peak: validateTokenRates(raw.peak),
    }
  }
  const hasExplicitModel = typeof (adapter as { readonly model?: unknown }).model === 'string'
  const nonDeepseek = decisions.some((decision) =>
    decision.source.startsWith('openai_compatible_') || decision.source.startsWith('anthropic_')
  )
  const hasDeepseek = decisions.some((decision) => decision.source.startsWith('deepseek_'))
  if (!hasExplicitModel && !nonDeepseek && hasDeepseek) {
    return { offPeak: DEEPSEEK_FLASH_RATES_OFF_PEAK, peak: DEEPSEEK_FLASH_RATES_PEAK }
  }
  return undefined
}

function summarizeUsage(
  usage: AdapterUsage,
  deterministicHits: number,
  cacheHits: number,
  costRates: AdapterCostRates | undefined,
  options: {
    readonly multiProvider: boolean
    readonly hadNetworkMiss: boolean
    readonly budget?: PessimisticBudgetGuard
    readonly modelUsed?: string
  },
): SdeUsageSummary {
  const snap = options.budget?.snapshot()
  const base = {
    promptTokens: usage.promptTokens,
    completionTokens: usage.completionTokens,
    cacheHitTokens: usage.cacheHitTokens,
    cacheMissTokens: usage.cacheMissTokens,
    apiCalls: Math.max(snap?.attempts ?? 0, usage.apiCalls),
    deterministicHits,
    cacheHits,
    adaptiveDebiasTriggered: usage.adaptiveDebiasTriggered,
    ...(options.modelUsed !== undefined ? { modelUsed: options.modelUsed } : {}),
  }

  if (snap !== undefined) {
    const reservedCostUsd = snap.reservedUsd
    const lostAttempts = snap.lostAttempts
    if (!options.hadNetworkMiss && snap.attempts === 0) {
      const status: CostStatus = cacheHits > 0 ? 'known' : 'zero_local'
      return {
        ...base,
        estimatedCostUsdOffPeak: 0,
        estimatedCostUsdPeak: 0,
        costStatus: status,
        reservedCostUsd: 0,
        lostAttempts: 0,
        budgetRemainingUsd: snap.remainingUsd,
        maxCostUsd: snap.maxUsd,
      }
    }
    const peakUsd = costRates !== undefined
      ? Number((snap.spentUsd + snap.reservedUsd).toFixed(12))
      : null
    const offPeakUsd = !options.multiProvider && costRates !== undefined
      ? estimateUsageCostUsd(usage, costRates.offPeak) + snap.reservedUsd
      : null
    return {
      ...base,
      estimatedCostUsdOffPeak: offPeakUsd,
      estimatedCostUsdPeak: peakUsd,
      costStatus: snap.costStatus,
      reservedCostUsd,
      lostAttempts,
      budgetRemainingUsd: snap.remainingUsd,
      maxCostUsd: snap.maxUsd,
    }
  }

  if (!options.hadNetworkMiss) {
    const status: CostStatus = cacheHits > 0 ? 'known' : 'zero_local'
    return {
      ...base,
      estimatedCostUsdOffPeak: 0,
      estimatedCostUsdPeak: 0,
      costStatus: status,
      reservedCostUsd: 0,
      lostAttempts: 0,
    }
  }

  if (costRates === undefined) {
    return {
      ...base,
      estimatedCostUsdOffPeak: null,
      estimatedCostUsdPeak: null,
      costStatus: 'unknown',
      reservedCostUsd: 0,
      lostAttempts: 0,
    }
  }

  return {
    ...base,
    estimatedCostUsdOffPeak: estimateUsageCostUsd(usage, costRates.offPeak),
    estimatedCostUsdPeak: estimateUsageCostUsd(usage, costRates.peak),
    costStatus: 'known',
    reservedCostUsd: 0,
    lostAttempts: 0,
  }
}

function forceSensitiveReview<T extends Decision>(decision: T, policy: DecisionPolicy): T {
  const recommendation = policy.escalateOnUncertain ? 'escalate' : 'abstain'
  return {
    ...decision,
    recommendation,
    abstainReason: 'SENSITIVE_RISK',
  } as T
}

function effectiveDebias(question: DecisionQuestion): 'auto' | 'none' | 'cyclic' {
  return question.kind === 'choice' ? (question.debias ?? 'auto') : 'none'
}

export class SheikhDecisionEngine {
  private readonly adapter: DecisionAdapter
  private readonly basePolicy: Partial<DecisionPolicy> | undefined
  private readonly deterministicRules: readonly DeterministicRule[]
  private readonly cache: InMemoryDecisionCache | undefined
  private readonly defaultDebias: ChoiceDebiasMode | undefined
  private readonly trust: TrustPolicy | undefined
  private readonly defaultMaxCostUsd: number | undefined
  private readonly defaultDataClass: DataClass | undefined

  constructor(options: SheikhDecisionEngineOptions = {}) {
    this.adapter = options.adapter ?? new DeepSeekAdapter({ apiKey: '' })
    this.basePolicy = options.policy
    this.deterministicRules = options.deterministicRules ?? []
    this.cache = options.cache
    if (
      options.defaultDebias !== undefined &&
      options.defaultDebias !== 'auto' &&
      options.defaultDebias !== 'cyclic' &&
      options.defaultDebias !== 'none'
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    this.defaultDebias = options.defaultDebias
    this.trust = validateTrustPolicy(options.trust)
    if (options.maxCostUsd !== undefined) {
      if (typeof options.maxCostUsd !== 'number' || !Number.isFinite(options.maxCostUsd) || options.maxCostUsd <= 0) {
        throw new SdeError('INVALID_INPUT')
      }
      this.defaultMaxCostUsd = options.maxCostUsd
    }
    if (options.defaultDataClass !== undefined) {
      if (!isValidDataClass(options.defaultDataClass)) throw new SdeError('INVALID_INPUT')
      this.defaultDataClass = options.defaultDataClass
    }
  }

  async decide(input: DecisionRequest): Promise<DecisionResponse> {
    let request = validateDecisionRequest(input)
    const rawInput = input as unknown as Record<string, unknown>
    if (rawInput.dataClass !== undefined && !isValidDataClass(rawInput.dataClass)) {
      throw new SdeError('INVALID_INPUT')
    }
    if (rawInput.risk !== undefined && !isValidDecisionRisk(rawInput.risk)) {
      throw new SdeError('INVALID_INPUT')
    }
    const tenantId = validateTenantId(rawInput.tenantId)
    const rawMaxCostUsd = rawInput.maxCostUsd
    if (
      rawMaxCostUsd !== undefined &&
      (typeof rawMaxCostUsd !== 'number' || !Number.isFinite(rawMaxCostUsd) || rawMaxCostUsd <= 0)
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    const classes: DataClass[] = ['public', 'internal', 'confidential', 'restricted']
    const floor = [this.defaultDataClass, this.trust?.defaultDataClass]
      .filter((value): value is DataClass => value !== undefined)
      .sort((a, b) => classes.indexOf(b) - classes.indexOf(a))[0]
    const dataClass = (rawInput.dataClass as DataClass | undefined) ?? floor
    const risk: DecisionRisk = (rawInput.risk as DecisionRisk | undefined) ?? 'standard'
    const maxCostUsd = rawMaxCostUsd === undefined ? this.defaultMaxCostUsd
      : Math.min(rawMaxCostUsd, this.defaultMaxCostUsd ?? Infinity)
    if (floor && dataClass && classes.indexOf(dataClass) < classes.indexOf(floor)) {
      throw new SdeError('DATA_CLASS_FORBIDDEN')
    }
    const budget = maxCostUsd !== undefined ? new PessimisticBudgetGuard({ maxUsd: maxCostUsd }) : undefined

    if (this.defaultDebias !== undefined) {
      const defaultDebias = this.defaultDebias
      request = {
        ...request,
        questions: request.questions.map((question) => (
          question.kind === 'choice' && question.debias === undefined
            ? { ...question, debias: defaultDebias }
            : question
        )),
      }
    }
    const policy = resolvePolicy(this.basePolicy, request.policy)
    const rawCap = (this.adapter as { readonly maxSinglePassConfidence?: unknown }).maxSinglePassConfidence
    let anthropicSinglePassCap = DEFAULT_ANTHROPIC_SINGLE_PASS_CAP
    if (rawCap !== undefined) {
      if (
        typeof rawCap !== 'number' ||
        !Number.isFinite(rawCap) ||
        rawCap <= 0 ||
        rawCap > ANTHROPIC_MAX_SINGLE_PASS_CAP
      ) {
        malformed()
      }
      anthropicSinglePassCap = rawCap
    }
    const startedAt = performance.now()
    const decisions = Array.from<Decision | undefined>({ length: request.questions.length })
    const remainingQuestions: DecisionQuestion[] = []
    const remainingIndexes: number[] = []
    let deterministicHits = 0

    for (let index = 0; index < request.questions.length; index += 1) {
      const question = request.questions[index]
      let match: Decision | null = null
      for (const rule of this.deterministicRules) {
        let candidate: Decision | null
        try {
          candidate = rule(question, request.state)
        } catch {
          throw new SdeError('INVALID_INPUT')
        }
        if (candidate !== null) {
          match = candidate
          break
        }
      }
      if (match === null) {
        remainingQuestions.push(question)
        remainingIndexes.push(index)
        continue
      }
      // Même validation complète et même recalcul que pour un adaptateur.
      const normalized = normalizeDecision(match, question, DETERMINISTIC_SOURCES, anthropicSinglePassCap)
      const evaluated = applyPolicy(normalized, policy)
      decisions[index] = risk === 'sensible' ? forceSensitiveReview(evaluated, policy) : evaluated
      deterministicHits += 1
    }

    const adapterModelRaw = (this.adapter as { readonly model?: unknown }).model
    const adapterModel = typeof adapterModelRaw === 'string' && adapterModelRaw.trim().length > 0
      ? adapterModelRaw.trim()
      : undefined
    const isCacheIsolated = (this.adapter as { readonly cacheIsolated?: unknown }).cacheIsolated !== false

    // Avant tout accès cache ou envoi modèle sur adaptateur mono-modèle, vérifier la politique de confiance.
    if (remainingIndexes.length > 0 && !(this.adapter instanceof FailoverDecisionAdapter)) {
      assertModelAndDataClassAllowed(this.trust, adapterModel, dataClass)
    }

    const rubricHash = (
      this.adapter as { readonly rubricHash?: unknown }
    ).rubricHash
    const cacheRubric = typeof rubricHash === 'string' ? rubricHash : 'none'
    const cacheScope = (this.adapter as { readonly cacheScope?: unknown }).cacheScope
    const cacheScopeKey = typeof cacheScope === 'string' ? cacheScope.trim() : 'none'
    const cacheModelId = adapterModel ?? (cacheScopeKey !== 'none' ? cacheScopeKey : '')
    const canUseCache =
      this.cache !== undefined &&
      isCacheIsolated &&
      cacheScopeKey.length > 0 &&
      cacheScopeKey !== 'none' &&
      cacheModelId.length > 0

    const misses: Array<{
      readonly question: DecisionQuestion
      readonly index: number
      readonly key: string | undefined
    }> = []
    let cacheHits = 0

    for (const index of remainingIndexes) {
      const question = request.questions[index]
      const key = !canUseCache
        ? undefined
        : await buildIsolatedCacheKey({
            cacheScope: cacheScopeKey,
            modelId: cacheModelId,
            dataClass: dataClass ?? 'unspecified',
            tenantId: tenantId ?? 'none',
            rubricHash: cacheRubric,
            state: request.state,
            question,
            effectiveTemperature: effectiveTemperature(policy, question.id, question.kind),
            debias: effectiveDebias(question),
          })
      if (key !== undefined && this.cache !== undefined) {
        const entry = this.cache.getWithMeta(key)
        if (entry !== undefined) {
          if (entry.decisions.length !== 1) malformed()
          if (entry.meta?.servedByFallback === true) {
            misses.push({ question, index, key: undefined })
            continue
          }
          // Re-vérifier l'autorisation (modèle réel en cache, classe courante) avant de servir le hit.
          assertModelAndDataClassAllowed(this.trust, entry.meta?.modelUsed ?? adapterModel, dataClass)
          const normalized = normalizeDecision(entry.decisions[0], question, ADAPTER_SOURCES, anthropicSinglePassCap)
          const evaluated = applyPolicy(normalized, policy)
          const finalDecision = risk === 'sensible' ? forceSensitiveReview(evaluated, policy) : evaluated
          decisions[index] = { ...finalDecision, cacheHit: true } as Decision
          cacheHits += 1
          continue
        }
      }
      misses.push({ question, index, key })
    }

    let rawUsage = zeroUsage()
    let modelUsed: string | undefined = adapterModel
    let servedByFallback = false
    if (misses.length > 0) {
      let batch
      try {
        batch = await this.adapter.decide(
          misses.map((miss) => miss.question),
          {
            state: request.state,
            policy,
            ...(dataClass !== undefined ? { dataClass } : {}),
            ...(tenantId !== undefined ? { tenantId } : {}),
            ...(this.trust !== undefined ? { trust: this.trust } : {}),
            ...(budget !== undefined ? { budget } : {}),
          },
        )
      } catch (error) {
        if (error instanceof SdeError) throw error
        throw new SdeError('UPSTREAM_FAILED')
      }
      if (!batch || !Array.isArray(batch.decisions)) malformed()
      if (batch.decisions.length !== misses.length) malformed()
      rawUsage = assertAdapterUsage(batch.usage)
      if (typeof batch.modelUsed === 'string' && batch.modelUsed.trim().length > 0) {
        modelUsed = batch.modelUsed.trim()
        if (modelUsed !== adapterModel) assertModelAndDataClassAllowed(this.trust, modelUsed, dataClass)
      }
      servedByFallback = batch.servedByFallback === true
      const canWriteCache =
        this.cache !== undefined &&
        canUseCache &&
        !servedByFallback &&
        (batch.modelUsed === undefined || batch.modelUsed.trim() === cacheModelId)

      for (let offset = 0; offset < misses.length; offset += 1) {
        const miss = misses[offset]
        const normalized = normalizeDecision(batch.decisions[offset], miss.question, ADAPTER_SOURCES, anthropicSinglePassCap)
        const evaluated = applyPolicy(normalized, policy)
        const finalDecision = risk === 'sensible' ? forceSensitiveReview(evaluated, policy) : evaluated
        decisions[miss.index] = finalDecision
        if (canWriteCache && this.cache !== undefined && miss.key !== undefined) {
          this.cache.set(miss.key, [evaluated], {
            modelUsed: modelUsed ?? cacheModelId,
            dataClass: dataClass ?? 'unspecified',
            tenantId: tenantId ?? 'none',
            servedByFallback: false,
          })
        }
      }
    }

    const elapsed = Math.max(0, performance.now() - startedAt)
    const finalDecisions = decisions as Decision[]
    const costRates = resolveCostRates(this.adapter, finalDecisions)
    return {
      decisions: finalDecisions,
      usage: summarizeUsage(rawUsage, deterministicHits, cacheHits, costRates, {
        multiProvider: this.adapter instanceof FailoverDecisionAdapter,
        hadNetworkMiss: misses.length > 0,
        budget,
        modelUsed,
      }),
      latencyMs: Number(elapsed.toFixed(3)),
      policy,
    }
  }

  /**
   * Parcours simple : dossier, choix autorisés et niveau de risque.
   * Retourne un verdict lisible en français avec statut du coût explicite.
   */
  async decideSimple(input: SimpleDecisionRequest): Promise<SimpleDecisionResult> {
    if (!isRecord(input)) throw new SdeError('INVALID_INPUT')
    if (typeof input.dossier !== 'string' || input.dossier.trim().length === 0) {
      throw new SdeError('INVALID_INPUT')
    }
    if (!Array.isArray(input.choix) || input.choix.length < 2 || input.choix.length > 20) {
      throw new SdeError('INVALID_INPUT')
    }
    if (!isValidDecisionRisk(input.risque)) throw new SdeError('INVALID_INPUT')
    if (input.question !== undefined && (typeof input.question !== 'string' || input.question.trim().length === 0)) {
      throw new SdeError('INVALID_INPUT')
    }
    const prompt = input.question?.trim() ?? 'Quel choix autorisé s’applique à ce dossier ?'
    const response = await this.decide({
      state: input.dossier,
      questions: [{
        kind: 'choice',
        id: 'decision',
        prompt,
        options: input.choix,
        ...(input.debias !== undefined ? { debias: input.debias } : {}),
      }],
      risk: input.risque,
      ...(input.dataClass !== undefined ? { dataClass: input.dataClass } : {}),
      ...(input.tenantId !== undefined ? { tenantId: input.tenantId } : {}),
      ...(input.maxCostUsd !== undefined ? { maxCostUsd: input.maxCostUsd } : {}),
    })
    const decision = response.decisions[0]
    if (decision.kind !== 'choice') malformed()
    const statut = decision.recommendation === 'accept' ? 'retenu' : 'a_verifier'
    const baseMotif = formatFrenchAbstainReason(decision.abstainReason)
    const motif = decision.source === 'deterministic' && statut === 'retenu'
      ? `Règle locale : ${baseMotif}`
      : decision.cacheHit === true
        ? `Cache isolé : ${baseMotif}`
        : baseMotif
    return {
      statut,
      label: statut === 'retenu' ? 'Décision retenue' : 'À vérifier',
      choix: decision.answer,
      motif,
      appels: response.usage.apiCalls,
      tentativesPerdues: response.usage.lostAttempts,
      ...(response.usage.modelUsed !== undefined ? { modeleUtilise: response.usage.modelUsed } : {}),
      cacheUtilise: response.usage.cacheHits > 0,
      coutStatut: response.usage.costStatus,
      coutLabel: formatFrenchCostLabel(
        response.usage.costStatus,
        response.usage.estimatedCostUsdPeak,
        response.usage.reservedCostUsd,
      ),
      coutEstimeUsd: response.usage.estimatedCostUsdPeak,
      coutReserveUsd: response.usage.reservedCostUsd,
      ...(response.usage.budgetRemainingUsd !== undefined
        ? { budgetRestantUsd: response.usage.budgetRemainingUsd }
        : {}),
      decision,
      response,
    }
  }
}
