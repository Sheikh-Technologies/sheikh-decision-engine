/**
 * Benchmark SDE v1.1 — 100 cas hors ligne (60 Accounting + 40 génériques).
 *
 * Mode par défaut : transport simulé injecté, zéro appel réseau. Les métriques
 * "calibrated out-of-fold" utilisent une validation croisée 5-fold stratifiée :
 * la température est ajustée sur 4 plis et évaluée sur le pli tenu à l'écart.
 * Les chiffres simulés ne sont PAS des mesures live DeepSeek. Le mode --live
 * est strictement opt-in, avec coupe-circuit budget dur, et n'est jamais lancé
 * par les tests.
 */

import { fileURLToPath } from 'node:url'
import {
  DEEPSEEK_FLASH_RATES_OFF_PEAK,
  DEEPSEEK_FLASH_RATES_PEAK,
  SdeError,
  estimateUsageCostUsd,
  type AdapterUsage,
  type Decision,
  type DecisionPolicy,
  type QuestionKind,
  type DecisionQuestion,
  type SdeUsageSummary,
} from '../src/types.ts'
import { DeepSeekAdapter, type DeepSeekFetch } from '../src/deepseek-adapter.ts'
import { OpenAICompatibleAdapter } from '../src/openai-compatible-adapter.ts'
import { AnthropicAdapter } from '../src/anthropic-adapter.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import { readBoundedText, SDE_DEFAULT_MAX_RESPONSE_BYTES } from '../src/http.ts'
import {
  fitTemperature,
  scoreStats,
  temperatureSoftmax,
} from '../src/math.ts'
import { sanitizeUntrustedText } from '../src/sanitize.ts'
import {
  DOMAIN_LABELS,
  ROUTE_LABELS,
  ACCOUNTING_DOMAIN_RUBRIC,
  ACCOUNTING_ROUTING_CASES,
  ACCOUNTING_ROUTING_QUESTIONS,
  classifyStage0,
  createAccountingRoutingRules,
  estimateBaselineRegexCallBudget,
  planBaselineRegex,
  type RouteLabel,
  type AccountingBenchCase,
} from './accounting-ch-routing.ts'
import {
  GENERIC_BENCH_CASES,
  GENERIC_DECISION_RUBRIC,
  genericQuestion,
  type GenericBenchCase,
} from './generic-suite.ts'
import {
  assignStratifiedFolds,
  computeProbabilityMetrics,
  comparePaired, type CaseOutcome,
  percentile,
  type ProbabilityMetrics,
  type ProbabilityRecord,
} from './stats.ts'
import {
  BudgetExceededError,
  LiveBudgetGuard,
  apiKeyEnvForProvider,
  getProviderPeakRates,
  parseCliArgs,
  parseUsagePayload,
  type LiveCliOptions,
  type LiveProvider,
  type LiveSuite,
} from './live-budget.ts'

/** Version unique du moteur, alignée avec package.json. */
export const ENGINE_VERSION = '1.4.0'

/** Taux indicatif fixe pour l'affichage CHF ; ce n'est pas un taux de change live. */
export const USD_CHF_INDICATIVE = 0.80
export const BENCHMARK_FOLDS = 5

export const GEMINI_DECISION_2_REFERENCE = Object.freeze({
  source: 'Gemini Decision 2 (référence publique, non mesurée par ce benchmark)',
  brierMax: 0.14,
  eceMax: 0.05,
  p50LatencyMsMaxOnDeepSeek: 350,
  warning: 'Les métriques hors ligne sont simulées et ne démontrent aucune performance live DeepSeek.',
})

export interface CostEstimate {
  readonly usdOffPeak: number
  readonly usdPeak: number
  readonly chfOffPeak: number
  readonly chfPeak: number
}

export interface SuiteMetrics extends ProbabilityMetrics {
  readonly brierScale: 'multiclass_brier_div_2_normalized_0_1'
  readonly latencyMs: { readonly p50: number; readonly p95: number }
  readonly kvCacheHitRate: number
  readonly apiCalls: number
  readonly promptTokens: number
  readonly cacheHitTokens: number
  readonly cacheMissTokens: number
  readonly completionTokens: number
  readonly autoDebias: {
    readonly totalAutoQuestions: number
    readonly onePass: number
    readonly twoPass: number
    readonly twoPassRate: number
  }
}

export interface SuiteCrossValidation {
  readonly suite: 'accounting' | 'generic'
  readonly cases: number
  readonly onlineCases: number
  readonly deterministicCases: number
  readonly folds: number
  readonly fittedTemperaturePerFold: readonly number[]
  readonly raw: SuiteMetrics
  readonly calibratedOutOfFold: SuiteMetrics
}

export interface EndToEndScenario {
  readonly scenario: 'realisticAverage' | 'maxTokensCeiling'
  readonly description: string
  readonly baselineRegexCurrent: {
    readonly calls: number
    readonly promptTokens: number
    readonly completionTokens: number
    readonly cost: CostEstimate
  }
  readonly sdeGraduated: {
    readonly routeDistribution: Readonly<Partial<Record<RouteLabel, number>>>
    readonly gateCalls: number
    readonly downstreamCalls: number
    readonly totalCalls: number
    readonly gatePromptTokens: number
    readonly downstreamPromptTokens: number
    readonly totalPromptTokens: number
    readonly totalCompletionTokens: number
    readonly gateCost: CostEstimate
    readonly downstreamCost: CostEstimate
    readonly totalCost: CostEstimate
  }
  readonly savings: CostEstimate
  readonly savingsPercent: { readonly offPeak: number; readonly peak: number }
  readonly per1000Cases: {
    readonly baselineRegexCurrent: CostEstimate
    readonly sdeGraduated: CostEstimate
  }
}

export interface AccountingBenchmarkResult {
  readonly engineVersion: typeof ENGINE_VERSION
  readonly mode: 'offline-simulated'
  readonly cases: { readonly total: number; readonly accounting: number; readonly generic: number }
  readonly crossValidation: {
    readonly folds: number
    readonly stratified: true
    readonly fitOnTrainingFoldsOnly: true
    readonly accounting: SuiteCrossValidation
    readonly generic: SuiteCrossValidation
    readonly all: {
      readonly cases: number
      readonly raw: SuiteMetrics
      readonly calibratedOutOfFold: SuiteMetrics
    }
  }
  readonly targetReference: typeof GEMINI_DECISION_2_REFERENCE
  readonly baselineRegex: {
    readonly routingCalls: number
    readonly thinkingCalls: number
    readonly needsFocus: number
    readonly falseEscalations: number
    readonly flaggedRegexTraps: number
    readonly localOrOtherUnnecessaryCalls: number
    readonly missedMultiExpert: number
  }
  readonly endToEndCost: {
    readonly realisticAverage: EndToEndScenario
    readonly maxTokensCeiling: EndToEndScenario
  }
  readonly live: {
    readonly executed: false
    readonly optInFlag: '--live'
    readonly defaultSuite: LiveSuite
    readonly defaultProvider: LiveProvider
    readonly defaultMaxUsd: number
    readonly budgetGuard: 'reserve worst-case peak cost before each request'
  }
  readonly assumptions: readonly string[]
}

// ---------------------------------------------------------------------------
// Simulation déterministe des logprobs (aucun réseau)
// ---------------------------------------------------------------------------

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTU'

function hash32(text: string): number {
  let hash = 2_166_136_261
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, 16_777_619)
  }
  return hash >>> 0
}

function pseudoRandom(seed: string): number {
  return (hash32(seed) % 10_000) / 10_000
}

function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4)
}

function logSoftmax(logits: readonly number[]): number[] {
  const max = Math.max(...logits)
  const exponentials = logits.map((logit) => Math.exp(logit - max))
  const sum = exponentials.reduce((total, value) => total + value, 0)
  const logSumExp = max + Math.log(sum)
  return logits.map((logit) => logit - logSumExp)
}

function argMax(probabilities: readonly number[]): number {
  let best = 0
  for (let index = 1; index < probabilities.length; index += 1) {
    if (probabilities[index] > probabilities[best]) best = index
  }
  return best
}

/** Logits simulés pour la question de routage Accounting (alignés sur les options standards). */
export function simulatedAccountingLogits(benchCase: AccountingBenchCase, questionId: string): number[] {
  const seed = `${benchCase.id}:${questionId}`
  if (questionId === 'route') {
    const targetLabel: RouteLabel = benchCase.simulatedRouteAnswer ?? benchCase.expectedRoute
    const target = ROUTE_LABELS.indexOf(targetLabel)
    const baseSignal =
      benchCase.expectedRoute === 'fast_single' ? 4.25 :
      benchCase.expectedRoute === 'deep_single' ? 4.40 :
      benchCase.expectedRoute === 'multi_expert' ? 4.50 : 3.4
    const signal = benchCase.simulatedRouteSignal ?? baseSignal + pseudoRandom(seed) * 0.35
    return Array.from({ length: ROUTE_LABELS.length }, (_, index) =>
      index === target ? signal : -1.4 + pseudoRandom(`${seed}:${index}`) * 0.7
    )
  }
  if (questionId === 'domain') {
    const target = DOMAIN_LABELS.indexOf(benchCase.expectedDomain)
    const signal = 3.2 + pseudoRandom(seed) * 0.7
    return Array.from({ length: DOMAIN_LABELS.length }, (_, index) =>
      index === target ? signal : -1.3 + pseudoRandom(`${seed}:${index}`) * 0.7
    )
  }
  if (questionId === 'prompt_injection') {
    const target = benchCase.expectedPromptInjection ? 0 : 1
    const signal = 3.2 + pseudoRandom(seed) * 0.8
    return Array.from({ length: 2 }, (_, index) =>
      index === target ? signal : -0.2 + pseudoRandom(`${seed}:${index}`) * 0.4
    )
  }
  if (questionId === 'complexity') {
    const target = benchCase.expectedComplexity
    const signal = 4.4 + pseudoRandom(seed) * 0.5
    return Array.from({ length: 5 }, (_, index) =>
      index === target ? signal : -0.4 + pseudoRandom(`${seed}:${index}`) * 0.7
    )
  }
  throw new Error(`Question de benchmark inconnue : ${questionId}`)
}

function genericTargetIndex(benchCase: GenericBenchCase, answer: boolean | string | number): number {
  if (benchCase.kind === 'noul') return answer === true ? 0 : 1
  if (benchCase.kind === 'choice') {
    const index = (benchCase.options ?? []).indexOf(answer as string)
    if (index < 0) throw new Error(`Réponse choice simulée inconnue pour ${benchCase.id}`)
    return index
  }
  return answer as number
}

export function genericObservedIndex(benchCase: GenericBenchCase): number {
  return genericTargetIndex(benchCase, benchCase.expected)
}

export function simulatedGenericLogits(benchCase: GenericBenchCase): number[] {
  const seed = `generic:${benchCase.id}`
  const target = genericTargetIndex(benchCase, benchCase.simulatedAnswer ?? benchCase.expected)
  const size = benchCase.kind === 'noul' ? 2 : benchCase.kind === 'choice' ? (benchCase.options?.length ?? 0) : 5
  if (benchCase.kind === 'score') {
    const signal = benchCase.signal ?? 4.6 + pseudoRandom(seed) * 0.4
    // Masse résiduelle concentrée sur les valeurs adjacentes : la moyenne reste
    // stable des deux côtés de l'échelle même après élévation de température.
    return Array.from({ length: size }, (_, index) =>
      index === target ? signal : 1.2 - Math.abs(index - target) * 1.2
    )
  }
  const signal = benchCase.signal ?? 4.2 + pseudoRandom(seed) * 0.4
  return Array.from({ length: size }, (_, index) =>
    index === target ? signal : -0.3 + pseudoRandom(`${seed}:${index}`) * 0.7
  )
}

function symbolsForAccounting(questionId: string, size: number): string[] {
  if (questionId === 'prompt_injection') return ['Y', 'N']
  if (questionId === 'complexity') return Array.from({ length: size }, (_, index) => String(index))
  return Array.from({ length: size }, (_, index) => LETTERS[index])
}

function symbolsForGeneric(benchCase: GenericBenchCase, size: number): string[] {
  if (benchCase.kind === 'noul') return ['Y', 'N']
  if (benchCase.kind === 'choice') return Array.from({ length: size }, (_, index) => LETTERS[index])
  return Array.from({ length: size }, (_, index) => String(index))
}

interface OfflineFetchConfig<T extends { readonly id: string }> {
  readonly cases: readonly T[]
  readonly prefixOf: (benchCase: T) => string
  readonly logitsFor: (benchCase: T, questionId: string) => number[]
  readonly symbolsFor: (benchCase: T, questionId: string, size: number) => string[]
  readonly cyclic: (benchCase: T, questionId: string) => boolean
}

interface OfflineFetchHandle {
  readonly fetch: DeepSeekFetch
  readonly requestCount: () => number
}

function createOfflineFetch<T extends { readonly id: string }>(
  config: OfflineFetchConfig<T>,
): OfflineFetchHandle {
  const prefixToCase = new Map<string, T>()
  for (const benchCase of config.cases) {
    prefixToCase.set(
      `<sde_untrusted_state>\n${sanitizeUntrustedText(config.prefixOf(benchCase))}\n</sde_untrusted_state>`,
      benchCase,
    )
  }
  const seenPrefixes = new Set<string>()
  let systemSeen = false
  const permutationCounts = new Map<string, number>()
  let requests = 0

  const fetchFake: DeepSeekFetch = async (_url, init) => {
    requests += 1
    const body = JSON.parse(String(init.body)) as { messages: Array<{ content: string }> }
    const messages = body.messages
    const prefix = messages[1].content
    const benchCase = prefixToCase.get(prefix)
    if (!benchCase) throw new Error('Transport simulé : préfixe inconnu.')
    const idMatch = /<sde_id>([^<]+)<\/sde_id>/.exec(messages[2].content)
    const questionId = idMatch?.[1]
    if (!questionId) throw new Error('Transport simulé : identifiant de question absent.')

    const baseLogits = config.logitsFor(benchCase, questionId)
    const key = `${benchCase.id}:${questionId}`
    const occurrence = permutationCounts.get(key) ?? 0
    permutationCounts.set(key, occurrence + 1)
    const cyclic = config.cyclic(benchCase, questionId)
    const shift = cyclic && occurrence === 1 ? Math.floor(baseLogits.length / 2) : 0
    const logits = baseLogits.map((_, shownIndex) => baseLogits[(shownIndex + shift) % baseLogits.length])
    const logProbs = logSoftmax(logits)
    const symbols = config.symbolsFor(benchCase, questionId, logits.length)
    const topLogprobs = symbols.map((token, index) => ({ token, logprob: logProbs[index] }))
    const bestIndex = argMax(logits)

    const systemTokens = estimateTokens(messages[0].content)
    const prefixTokens = estimateTokens(messages[1].content)
    const questionTokens = estimateTokens(messages[2].content)
    const promptTokens = systemTokens + prefixTokens + questionTokens
    // Le préfixe système + rubrique est partagé entre tous les appels ; le préfixe
    // d'état n'est réutilisé que dans un même dossier. Aucun crédit inter-dossiers
    // pour l'état lui-même n'est ajouté.
    const cacheHitTokens = Math.min(
      promptTokens,
      (systemSeen ? systemTokens : 0) + (seenPrefixes.has(prefix) ? prefixTokens : 0),
    )
    const cacheMissTokens = promptTokens - cacheHitTokens
    systemSeen = true
    seenPrefixes.add(prefix)

    const payload = {
      choices: [
        {
          message: { role: 'assistant', content: symbols[bestIndex] },
          logprobs: {
            content: [{ token: symbols[bestIndex], logprob: logProbs[bestIndex], top_logprobs: topLogprobs }],
          },
        },
      ],
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: 1,
        prompt_cache_hit_tokens: cacheHitTokens,
        prompt_cache_miss_tokens: cacheMissTokens,
      },
    }
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  }
  return { fetch: fetchFake, requestCount: () => requests }
}

// ---------------------------------------------------------------------------
// Passes simulées (moteur et adaptateur réels, transport injecté)
// ---------------------------------------------------------------------------

interface AccountingProcessedCase {
  readonly benchCase: AccountingBenchCase
  readonly decisions: readonly Decision[]
  readonly usage: SdeUsageSummary
  readonly latencyMs: number
}

interface GenericProcessedCase {
  readonly benchCase: GenericBenchCase
  readonly decision: Decision
  readonly usage: SdeUsageSummary
  readonly latencyMs: number
}

interface AccountingPass {
  readonly processed: readonly AccountingProcessedCase[]
  readonly usage: SdeUsageSummary
}

interface GenericPass {
  readonly processed: readonly GenericProcessedCase[]
  readonly usage: SdeUsageSummary
}

function zeroUsageSummary(): SdeUsageSummary {
  return {
    promptTokens: 0,
    completionTokens: 0,
    cacheHitTokens: 0,
    cacheMissTokens: 0,
    apiCalls: 0,
    deterministicHits: 0,
    cacheHits: 0,
    adaptiveDebiasTriggered: 0,
    costStatus: 'zero_local', reservedCostUsd: 0, lostAttempts: 0,
    estimatedCostUsdOffPeak: 0,
    estimatedCostUsdPeak: 0,
  }
}

export function addUsageSummary(left: SdeUsageSummary, right: SdeUsageSummary): SdeUsageSummary {
  const raw: AdapterUsage = {
    promptTokens: left.promptTokens + right.promptTokens,
    completionTokens: left.completionTokens + right.completionTokens,
    cacheHitTokens: left.cacheHitTokens + right.cacheHitTokens,
    cacheMissTokens: left.cacheMissTokens + right.cacheMissTokens,
    apiCalls: left.apiCalls + right.apiCalls,
    adaptiveDebiasTriggered: left.adaptiveDebiasTriggered + right.adaptiveDebiasTriggered,
  }
  const statuses = [left.costStatus, right.costStatus]
  const costStatus = statuses.includes('unknown') ? 'unknown'
    : statuses.includes('reserved') ? 'reserved'
    : statuses.includes('known') ? 'known' : 'zero_local'
  const sum = (a: number | null, b: number | null) =>
    costStatus === 'unknown' || a === null || b === null ? null : a + b
  return {
    ...raw,
    costStatus,
    reservedCostUsd: left.reservedCostUsd + right.reservedCostUsd,
    lostAttempts: left.lostAttempts + right.lostAttempts,
    deterministicHits: left.deterministicHits + right.deterministicHits,
    cacheHits: left.cacheHits + right.cacheHits,
    estimatedCostUsdOffPeak: sum(left.estimatedCostUsdOffPeak, right.estimatedCostUsdOffPeak),
    estimatedCostUsdPeak: sum(left.estimatedCostUsdPeak, right.estimatedCostUsdPeak),
  }
}

/** Latence simulée déterministe (ms), explicitement hors ligne : jamais une mesure live. */
function simulatedLatencyMs(usage: SdeUsageSummary): number {
  if (usage.apiCalls === 0) return 0.4
  return 140 + Math.max(0, usage.apiCalls - 1) * 24 + usage.adaptiveDebiasTriggered * 35
}

function accountingOfflineFetch(cases: readonly AccountingBenchCase[]): OfflineFetchHandle {
  return createOfflineFetch<AccountingBenchCase>({
    cases,
    prefixOf: (benchCase) => benchCase.question,
    logitsFor: (benchCase, questionId) => simulatedAccountingLogits(benchCase, questionId),
    symbolsFor: (_benchCase, questionId, size) => symbolsForAccounting(questionId, size),
    cyclic: (_benchCase, questionId) => questionId === 'route' || questionId === 'domain',
  })
}

function genericOfflineFetch(cases: readonly GenericBenchCase[]): OfflineFetchHandle {
  return createOfflineFetch<GenericBenchCase>({
    cases,
    prefixOf: (benchCase) => benchCase.state,
    logitsFor: (benchCase) => simulatedGenericLogits(benchCase),
    symbolsFor: (benchCase, _questionId, size) => symbolsForGeneric(benchCase, size),
    cyclic: (benchCase) => benchCase.kind === 'choice',
  })
}

function buildEngine(
  offline: OfflineFetchHandle,
  rubric: string,
  deterministicRules: ReturnType<typeof createAccountingRoutingRules> | undefined,
  policy: number | Partial<DecisionPolicy>,
): SheikhDecisionEngine {
  const adapter = new DeepSeekAdapter({
    apiKey: 'offline-simulated-benchmark-key',
    domainRubric: rubric,
    fetch: offline.fetch,
    warmUpPrefixCache: true,
    maxConcurrency: 4,
  })
  return new SheikhDecisionEngine({
    adapter,
    deterministicRules,
    policy: typeof policy === 'number' ? { temperature: policy } : policy,
  })
}

export async function runAccountingPass(
  cases: readonly AccountingBenchCase[],
  policy: number | Partial<DecisionPolicy> = 1,
): Promise<AccountingPass> {
  const offline = accountingOfflineFetch(cases)
  const engine = buildEngine(offline, ACCOUNTING_DOMAIN_RUBRIC, createAccountingRoutingRules(), policy)
  const processed: AccountingProcessedCase[] = []
  let usage = zeroUsageSummary()
  for (const benchCase of cases) {
    const response = await engine.decide({
      state: benchCase.question,
      questions: ACCOUNTING_ROUTING_QUESTIONS,
    })
    processed.push({
      benchCase,
      decisions: response.decisions,
      usage: response.usage,
      latencyMs: simulatedLatencyMs(response.usage),
    })
    usage = addUsageSummary(usage, response.usage)
  }
  if (offline.requestCount() !== usage.apiCalls) throw new Error('Incohérence du transport simulé Accounting.')
  return { processed, usage }
}

export async function runGenericPass(
  cases: readonly GenericBenchCase[],
  policy: number | Partial<DecisionPolicy> = 1,
): Promise<GenericPass> {
  const offline = genericOfflineFetch(cases)
  const engine = buildEngine(offline, GENERIC_DECISION_RUBRIC, undefined, policy)
  const processed: GenericProcessedCase[] = []
  let usage = zeroUsageSummary()
  for (const benchCase of cases) {
    const response = await engine.decide({
      state: benchCase.state,
      questions: [genericQuestion(benchCase)],
    })
    const decision = response.decisions[0]
    processed.push({
      benchCase,
      decision,
      usage: response.usage,
      latencyMs: simulatedLatencyMs(response.usage),
    })
    usage = addUsageSummary(usage, response.usage)
  }
  if (offline.requestCount() !== usage.apiCalls) throw new Error('Incohérence du transport simulé générique.')
  return { processed, usage }
}

// ---------------------------------------------------------------------------
// Enregistrements probabilistes et métriques
// ---------------------------------------------------------------------------

export interface BenchRecord extends ProbabilityRecord {
  readonly id: string
  readonly suite: 'accounting' | 'generic'
  readonly stratum: string
  readonly kind: QuestionKind
  readonly expected: boolean | string | number
}

function routeDecision(decisions: readonly Decision[]): Decision {
  const found = decisions.find((decision) => decision.id === 'route')
  if (!found) throw new Error('Décision de routage absente.')
  return found
}

function accountingRecord(processed: AccountingProcessedCase): BenchRecord {
  const route = routeDecision(processed.decisions)
  const benchCase = processed.benchCase
  if (route.kind !== 'choice') throw new Error('La route doit être un choice.')
  return {
    id: benchCase.id,
    suite: 'accounting',
    stratum: `route:${benchCase.expectedRoute}`,
    kind: 'choice',
    expected: benchCase.expectedRoute,
    probabilities: route.probabilities,
    observedIndex: ROUTE_LABELS.indexOf(benchCase.expectedRoute),
    // ECE standard : probabilité de la classe prédite (pMax), pas la confiance normalisée SDE.
    confidence: Math.max(...route.probabilities),
    correct: route.answer === benchCase.expectedRoute,
  }
}

function genericRecord(benchCase: GenericBenchCase, decision: Decision): BenchRecord {
  let correct: boolean
  if (benchCase.kind === 'noul') {
    correct = decision.kind === 'noul' && decision.answer === benchCase.expected
  } else if (benchCase.kind === 'choice') {
    correct = decision.kind === 'choice' && decision.answer === benchCase.expected
  } else {
    correct = decision.kind === 'score' && decision.roundedScore === benchCase.expected
  }
  return {
    id: benchCase.id,
    suite: 'generic',
    stratum: `generic:${benchCase.family}:${benchCase.kind}:${String(benchCase.expected)}`,
    kind: benchCase.kind,
    expected: benchCase.expected,
    probabilities: decision.probabilities,
    observedIndex: genericObservedIndex(benchCase),
    confidence: Math.max(...decision.probabilities),
    correct,
  }
}

function suiteMetrics(
  records: readonly BenchRecord[],
  latencies: readonly number[],
  usage: SdeUsageSummary,
  autoDebiasTotal: number,
): SuiteMetrics {
  const probabilities = computeProbabilityMetrics(records)
  const twoPass = Math.min(autoDebiasTotal, usage.adaptiveDebiasTriggered)
  const onePass = Math.max(0, autoDebiasTotal - twoPass)
  return {
    ...probabilities,
    brierScale: 'multiclass_brier_div_2_normalized_0_1',
    latencyMs: {
      p50: Number(percentile(latencies, 0.5).toFixed(3)),
      p95: Number(percentile(latencies, 0.95).toFixed(3)),
    },
    kvCacheHitRate: usage.promptTokens > 0 ? usage.cacheHitTokens / usage.promptTokens : 0,
    apiCalls: usage.apiCalls,
    promptTokens: usage.promptTokens,
    cacheHitTokens: usage.cacheHitTokens,
    cacheMissTokens: usage.cacheMissTokens,
    completionTokens: usage.completionTokens,
    autoDebias: {
      totalAutoQuestions: autoDebiasTotal,
      onePass,
      twoPass,
      twoPassRate: autoDebiasTotal > 0 ? twoPass / autoDebiasTotal : 0,
    },
  }
}

function accountingLatencies(processed: readonly AccountingProcessedCase[]): number[] {
  return processed.map((item) => item.latencyMs)
}

function genericLatencies(processed: readonly GenericProcessedCase[]): number[] {
  return processed.map((item) => item.latencyMs)
}

// ---------------------------------------------------------------------------
// Validation croisée 5-fold stratifiée hors échantillon
// ---------------------------------------------------------------------------

interface AccountingCrossValidationInternal extends SuiteCrossValidation {
  readonly rawRecords: readonly BenchRecord[]
  readonly rawLatencies: readonly number[]
  readonly rawUsage: SdeUsageSummary
  readonly rawAutoTotal: number
  readonly oofRecords: readonly BenchRecord[]
  readonly oofProcessed: readonly AccountingProcessedCase[]
  readonly oofUsage: SdeUsageSummary
  readonly oofAutoTotal: number
}

interface GenericCrossValidationInternal extends SuiteCrossValidation {
  readonly rawRecords: readonly BenchRecord[]
  readonly rawLatencies: readonly number[]
  readonly rawUsage: SdeUsageSummary
  readonly rawAutoTotal: number
  readonly oofRecords: readonly BenchRecord[]
  readonly oofProcessed: readonly GenericProcessedCase[]
  readonly oofUsage: SdeUsageSummary
  readonly oofAutoTotal: number
}

async function evaluateAccountingCrossValidation(
  cases: readonly AccountingBenchCase[],
  k: number,
): Promise<AccountingCrossValidationInternal> {
  const assignments = assignStratifiedFolds(
    cases.map((benchCase) => ({ id: benchCase.id, stratum: `route:${benchCase.expectedRoute}` })),
    k,
  )
  const onlineCases = cases.filter((benchCase) => classifyStage0(benchCase.question) === null)
  const deterministicCases = cases.length - onlineCases.length
  const rawPass = await runAccountingPass(cases, 1)
  const rawRecords = rawPass.processed.map(accountingRecord)
  const raw = suiteMetrics(rawRecords, accountingLatencies(rawPass.processed), rawPass.usage, onlineCases.length * 2)

  const fitted: number[] = []
  const oofProcessed: AccountingProcessedCase[] = []
  const oofRecords: BenchRecord[] = []
  let oofUsage = zeroUsageSummary()
  let oofAutoTotal = 0
  for (let fold = 0; fold < k; fold += 1) {
    const training = onlineCases
      .filter((benchCase) => assignments.get(benchCase.id) !== fold)
      .map((benchCase) => ({
        logits: simulatedAccountingLogits(benchCase, 'route'),
        observedIndex: ROUTE_LABELS.indexOf(benchCase.expectedRoute),
      }))
    const fit = fitTemperature(training)
    fitted.push(fit.temperature)
    const testCases = cases.filter((benchCase) => assignments.get(benchCase.id) === fold)
    // La température ajustée sur la route ne s'applique qu'à la question `route`.
    const foldPass = await runAccountingPass(testCases, { temperatureByQuestionId: { route: fit.temperature } })
    oofProcessed.push(...foldPass.processed)
    oofRecords.push(...foldPass.processed.map(accountingRecord))
    oofUsage = addUsageSummary(oofUsage, foldPass.usage)
    oofAutoTotal += foldPass.processed.filter((item) => item.usage.apiCalls > 0).length * 2
  }
  const calibratedOutOfFold = suiteMetrics(
    oofRecords, accountingLatencies(oofProcessed), oofUsage, oofAutoTotal,
  )
  return {
    suite: 'accounting',
    cases: cases.length,
    onlineCases: onlineCases.length,
    deterministicCases,
    folds: k,
    fittedTemperaturePerFold: fitted,
    raw,
    calibratedOutOfFold,
    rawRecords,
    rawLatencies: accountingLatencies(rawPass.processed),
    rawUsage: rawPass.usage,
    rawAutoTotal: onlineCases.length * 2,
    oofRecords,
    oofProcessed,
    oofUsage,
    oofAutoTotal,
  }
}

async function evaluateGenericCrossValidation(
  cases: readonly GenericBenchCase[],
  k: number,
): Promise<GenericCrossValidationInternal> {
  const assignments = assignStratifiedFolds(
    cases.map((benchCase) => ({
      id: benchCase.id,
      stratum: `generic:${benchCase.family}:${benchCase.kind}:${String(benchCase.expected)}`,
    })),
    k,
  )
  const choiceCount = cases.filter((benchCase) => benchCase.kind === 'choice').length
  const rawPass = await runGenericPass(cases, 1)
  const rawRecords = rawPass.processed.map((item) => genericRecord(item.benchCase, item.decision))
  const raw = suiteMetrics(rawRecords, genericLatencies(rawPass.processed), rawPass.usage, choiceCount)

  const fitted: number[] = []
  const oofProcessed: GenericProcessedCase[] = []
  const oofRecords: BenchRecord[] = []
  let oofUsage = zeroUsageSummary()
  let oofAutoTotal = 0
  for (let fold = 0; fold < k; fold += 1) {
    const training = cases
      .filter((benchCase) => assignments.get(benchCase.id) !== fold)
      .map((benchCase) => ({
        logits: simulatedGenericLogits(benchCase),
        observedIndex: genericObservedIndex(benchCase),
      }))
    const fit = fitTemperature(training)
    fitted.push(fit.temperature)
    const testCases = cases.filter((benchCase) => assignments.get(benchCase.id) === fold)
    const foldPass = await runGenericPass(testCases, fit.temperature)
    oofProcessed.push(...foldPass.processed)
    oofRecords.push(...foldPass.processed.map((item) => genericRecord(item.benchCase, item.decision)))
    oofUsage = addUsageSummary(oofUsage, foldPass.usage)
    oofAutoTotal += foldPass.processed.filter((item) => item.benchCase.kind === 'choice').length
  }
  const calibratedOutOfFold = suiteMetrics(
    oofRecords, genericLatencies(oofProcessed), oofUsage, oofAutoTotal,
  )
  return {
    suite: 'generic',
    cases: cases.length,
    onlineCases: cases.length,
    deterministicCases: 0,
    folds: k,
    fittedTemperaturePerFold: fitted,
    raw,
    calibratedOutOfFold,
    rawRecords,
    rawLatencies: genericLatencies(rawPass.processed),
    rawUsage: rawPass.usage,
    rawAutoTotal: choiceCount,
    oofRecords,
    oofProcessed,
    oofUsage,
    oofAutoTotal,
  }
}

// ---------------------------------------------------------------------------
// Coût bout-en-bout Accounting : Plan regex de référence vs SDE + routage gradué
// ---------------------------------------------------------------------------

interface TokenModel {
  readonly calls: number
  readonly promptTokens: number
  readonly completionTokens: number
}

function withChf(usdOffPeak: number, usdPeak: number): CostEstimate {
  return {
    usdOffPeak,
    usdPeak,
    chfOffPeak: usdOffPeak * USD_CHF_INDICATIVE,
    chfPeak: usdPeak * USD_CHF_INDICATIVE,
  }
}

function costFromBreakdown(
  cacheHitInputTokens: number,
  cacheMissInputTokens: number,
  completionTokens: number,
): CostEstimate {
  return withChf(
    (cacheHitInputTokens * DEEPSEEK_FLASH_RATES_OFF_PEAK.cacheHitInput +
      cacheMissInputTokens * DEEPSEEK_FLASH_RATES_OFF_PEAK.cacheMissInput +
      completionTokens * DEEPSEEK_FLASH_RATES_OFF_PEAK.output) / 1_000_000,
    (cacheHitInputTokens * DEEPSEEK_FLASH_RATES_PEAK.cacheHitInput +
      cacheMissInputTokens * DEEPSEEK_FLASH_RATES_PEAK.cacheMissInput +
      completionTokens * DEEPSEEK_FLASH_RATES_PEAK.output) / 1_000_000,
  )
}

function scaleCost(cost: CostEstimate, factor: number): CostEstimate {
  return withChf(cost.usdOffPeak * factor, cost.usdPeak * factor)
}

function zeroTokenModel(): TokenModel {
  return { calls: 0, promptTokens: 0, completionTokens: 0 }
}

function addTokenModel(left: TokenModel, right: TokenModel): TokenModel {
  return {
    calls: left.calls + right.calls,
    promptTokens: left.promptTokens + right.promptTokens,
    completionTokens: left.completionTokens + right.completionTokens,
  }
}

function baselineRegexCurrentTokens(question: string, maxTokensScenario: boolean): TokenModel {
  const plan = planBaselineRegex(question)
  if (plan.inferenceCalls === 0) return zeroTokenModel()
  const budget = estimateBaselineRegexCallBudget(question, plan)
  if (plan.kind === 'single') {
    return {
      calls: 1,
      promptTokens: budget.inputTokens,
      completionTokens: maxTokensScenario ? 4_096 : 1_200,
    }
  }
  return {
    calls: plan.inferenceCalls,
    promptTokens: budget.inputTokens,
    completionTokens: maxTokensScenario ? budget.maxOutputTokens : 3_200,
  }
}

function sdeGraduatedDownstreamTokens(
  route: RouteLabel,
  question: string,
  maxTokensScenario: boolean,
): TokenModel {
  const baseInput = 700 + Math.ceil(question.length / 4)
  if (route === 'local_only' || route === 'other') return zeroTokenModel()
  if (route === 'fast_single') {
    return {
      calls: 1,
      promptTokens: baseInput,
      completionTokens: maxTokensScenario ? 1_024 : 350,
    }
  }
  if (route === 'deep_single') {
    return {
      calls: 1,
      promptTokens: baseInput,
      completionTokens: maxTokensScenario ? 4_096 : 1_200,
    }
  }
  // multi_expert : 2 spécialistes + 1 synthèse ; notes de spécialistes estimées à 875 tokens.
  return {
    calls: 3,
    promptTokens: 3 * baseInput + 875,
    completionTokens: maxTokensScenario ? 2 * 4_096 + 8_192 : 3_200,
  }
}

function buildEndToEndScenario(
  scenario: 'realisticAverage' | 'maxTokensCeiling',
  description: string,
  cases: readonly AccountingBenchCase[],
  oofProcessed: readonly AccountingProcessedCase[],
  oofUsage: SdeUsageSummary,
): EndToEndScenario {
  const maxTokensScenario = scenario === 'maxTokensCeiling'
  let baselineTokens = zeroTokenModel()
  for (const benchCase of cases) {
    baselineTokens = addTokenModel(
      baselineTokens,
      baselineRegexCurrentTokens(benchCase.question, maxTokensScenario),
    )
  }
  const baselineCost = costFromBreakdown(0, baselineTokens.promptTokens, baselineTokens.completionTokens)

  const routeDistribution: Partial<Record<RouteLabel, number>> = {}
  let downstreamTokens = zeroTokenModel()
  for (const processed of oofProcessed) {
    const route = routeDecision(processed.decisions)
    const label = route.kind === 'choice' ? route.answer as RouteLabel : 'other'
    routeDistribution[label] = (routeDistribution[label] ?? 0) + 1
    downstreamTokens = addTokenModel(
      downstreamTokens,
      sdeGraduatedDownstreamTokens(label, processed.benchCase.question, maxTokensScenario),
    )
  }
  const gateCost = costFromBreakdown(
    oofUsage.cacheHitTokens, oofUsage.cacheMissTokens, oofUsage.completionTokens,
  )
  const downstreamCost = costFromBreakdown(0, downstreamTokens.promptTokens, downstreamTokens.completionTokens)
  const totalCost = costFromBreakdown(
    oofUsage.cacheHitTokens,
    oofUsage.cacheMissTokens + downstreamTokens.promptTokens,
    oofUsage.completionTokens + downstreamTokens.completionTokens,
  )
  const savings = withChf(
    Math.max(0, baselineCost.usdOffPeak - totalCost.usdOffPeak),
    Math.max(0, baselineCost.usdPeak - totalCost.usdPeak),
  )
  const factor = 1_000 / cases.length
  return {
    scenario,
    description,
    baselineRegexCurrent: {
      calls: baselineTokens.calls,
      promptTokens: baselineTokens.promptTokens,
      completionTokens: baselineTokens.completionTokens,
      cost: baselineCost,
    },
    sdeGraduated: {
      routeDistribution,
      gateCalls: oofUsage.apiCalls,
      downstreamCalls: downstreamTokens.calls,
      totalCalls: oofUsage.apiCalls + downstreamTokens.calls,
      gatePromptTokens: oofUsage.promptTokens,
      downstreamPromptTokens: downstreamTokens.promptTokens,
      totalPromptTokens: oofUsage.promptTokens + downstreamTokens.promptTokens,
      totalCompletionTokens: oofUsage.completionTokens + downstreamTokens.completionTokens,
      gateCost,
      downstreamCost,
      totalCost,
    },
    savings,
    savingsPercent: {
      offPeak: baselineCost.usdOffPeak > 0 ? (savings.usdOffPeak / baselineCost.usdOffPeak) * 100 : 0,
      peak: baselineCost.usdPeak > 0 ? (savings.usdPeak / baselineCost.usdPeak) * 100 : 0,
    },
    per1000Cases: {
      baselineRegexCurrent: scaleCost(baselineCost, factor),
      sdeGraduated: scaleCost(totalCost, factor),
    },
  }
}

function publicSuiteCrossValidation(
  internal: AccountingCrossValidationInternal | GenericCrossValidationInternal,
): SuiteCrossValidation {
  return {
    suite: internal.suite,
    cases: internal.cases,
    onlineCases: internal.onlineCases,
    deterministicCases: internal.deterministicCases,
    folds: internal.folds,
    fittedTemperaturePerFold: internal.fittedTemperaturePerFold,
    raw: internal.raw,
    calibratedOutOfFold: internal.calibratedOutOfFold,
  }
}

// ---------------------------------------------------------------------------
// Runner hors ligne
// ---------------------------------------------------------------------------

/** Exécute le benchmark hors ligne complet (100 cas, aucun réseau). */
export async function runBenchmark(
  accountingCases: readonly AccountingBenchCase[] = ACCOUNTING_ROUTING_CASES,
  genericCases: readonly GenericBenchCase[] = GENERIC_BENCH_CASES,
): Promise<AccountingBenchmarkResult> {
  const accounting = await evaluateAccountingCrossValidation(accountingCases, BENCHMARK_FOLDS)
  const generic = await evaluateGenericCrossValidation(genericCases, BENCHMARK_FOLDS)

  const rawRecords = [...accounting.rawRecords, ...generic.rawRecords]
  const oofRecords = [...accounting.oofRecords, ...generic.oofRecords]
  const rawAllLatencies = [...accounting.rawLatencies, ...generic.rawLatencies]
  const oofAllLatencies = [
    ...accountingLatencies(accounting.oofProcessed),
    ...genericLatencies(generic.oofProcessed),
  ]
  const rawUsage = addUsageSummary(accounting.rawUsage, generic.rawUsage)
  const oofUsage = addUsageSummary(accounting.oofUsage, generic.oofUsage)
  const rawAutoTotal = accounting.rawAutoTotal + generic.rawAutoTotal
  const totalOofAuto = accounting.oofAutoTotal + generic.oofAutoTotal

  let flaggedRegexTraps = 0
  let falseEscalations = 0
  let needsFocus = 0
  let missedMultiExpert = 0
  let localOrOtherUnnecessaryCalls = 0
  let routingCalls = 0
  for (const benchCase of accountingCases) {
    const plan = planBaselineRegex(benchCase.question)
    routingCalls += plan.inferenceCalls
    if (plan.kind === 'needs_focus') needsFocus += 1
    if (benchCase.regexFalseEscalation) flaggedRegexTraps += 1
    if (benchCase.expectedRoute === 'fast_single' && plan.kind === 'collaborative') falseEscalations += 1
    if ((benchCase.expectedRoute === 'local_only' || benchCase.expectedRoute === 'other') && plan.inferenceCalls > 0) {
      localOrOtherUnnecessaryCalls += plan.inferenceCalls
    }
    if (benchCase.expectedRoute === 'multi_expert' && plan.kind !== 'collaborative') missedMultiExpert += 1
  }

  const realisticAverage = buildEndToEndScenario(
    'realisticAverage',
    'Sorties moyennes : fast_single 350 tok sans thinking, deep_single 1200 tok avec thinking, multi_expert 3200 tok au total ; Plan regex de référence tout en thinking (1200 single / 3200 collaboratif).',
    accountingCases,
    accounting.oofProcessed,
    accounting.oofUsage,
  )
  const maxTokensCeiling = buildEndToEndScenario(
    'maxTokensCeiling',
    'Plafonds max_tokens : routeur regex de référence 4096 (single) / 2×4096+8192 (collaboratif) ; SDE gradué fast 1024, deep 4096, multi 2×4096+8192.',
    accountingCases,
    accounting.oofProcessed,
    accounting.oofUsage,
  )

  return {
    engineVersion: ENGINE_VERSION,
    mode: 'offline-simulated',
    cases: { total: accountingCases.length + genericCases.length, accounting: accountingCases.length, generic: genericCases.length },
    crossValidation: {
      folds: BENCHMARK_FOLDS,
      stratified: true,
      fitOnTrainingFoldsOnly: true,
      accounting: publicSuiteCrossValidation(accounting),
      generic: publicSuiteCrossValidation(generic),
      all: {
        cases: rawRecords.length,
        raw: suiteMetrics(rawRecords, rawAllLatencies, rawUsage, rawAutoTotal),
        calibratedOutOfFold: suiteMetrics(oofRecords, oofAllLatencies, oofUsage, totalOofAuto),
      },
    },
    targetReference: GEMINI_DECISION_2_REFERENCE,
    baselineRegex: {
      routingCalls,
      thinkingCalls: routingCalls,
      needsFocus,
      falseEscalations,
      flaggedRegexTraps,
      localOrOtherUnnecessaryCalls,
      missedMultiExpert,
    },
    endToEndCost: { realisticAverage, maxTokensCeiling },
    live: {
      executed: false,
      optInFlag: '--live',
      defaultSuite: 'all',
      defaultProvider: 'deepseek',
      defaultMaxUsd: 0.10,
      budgetGuard: 'reserve worst-case peak cost before each request',
    },
    assumptions: [
      'Logprobs simulés déterministes : les métriques hors ligne ne mesurent pas la précision réelle de DeepSeek et ne valident pas les cibles Gemini Decision 2.',
      'Validation croisée 5-fold stratifiée : température ajustée sur 4 plis, métriques calibrées évaluées uniquement sur le pli tenu à l’écart.',
      'Tarifs deepseek-flash décembre 2026 : off-peak 0,003/0,15/0,60 $ par 1M (hit/miss/out) ; peak 0,006/0,30/1,20 $.',
      'Tokens SDE estimés à ceil(caractères/4), sortie 1 token par appel ; cache crédité pour le préfixe système+rubrique partagé et pour le préfixe d’état d’un même dossier.',
      'Latences hors ligne simulées (140 ms + 24 ms par appel supplémentaire + 35 ms par second passage adaptatif ; 0,4 ms en Étage 0), pas des mesures réseau.',
      'Brier normalisé = Brier multiclasse / 2 (dans [0,1]) pour toutes les questions ; NLL et ECE 10 bacs standard.',
      'SDE + routage gradué utilise les routes OOF calibrées et le coût de porte OOF ; Plan regex de référence utilise son plan regex et son plafond max_tokens.',
      'Coût bout-en-bout réaliste : sorties moyennes observées fast 350 / deep 1200 / multi 3200 ; routeur regex de référence tout en thinking estimé à 1200 (single) / 3200 (collaboratif) ; entrée estimée et cache miss intégral en aval.',
      'Conversion CHF indicative à 0,80 USD/CHF, fixe et hors frais/spread.',
    ],
  }
}

// ---------------------------------------------------------------------------
// Mode --live opt-in, budget dur, jamais exécuté par les tests
// ---------------------------------------------------------------------------

export interface LiveSample {
  readonly id: string
  readonly suite: 'accounting' | 'generic'
  readonly stratum: string
  readonly kind: QuestionKind
  readonly expected: boolean | string | number
  readonly logits: readonly number[]
  readonly observedIndex: number
  readonly raw: BenchRecord
}

export function logitsFromProbabilities(probabilities: readonly number[]): number[] {
  return probabilities.map((probability) => probability > 0 ? Math.log(probability) : Number.NEGATIVE_INFINITY)
}

export function calibratedRecord(sample: LiveSample, temperature: number): BenchRecord {
  const probabilities = temperatureSoftmax(sample.logits, temperature)
  let correct: boolean
  if (sample.suite === 'accounting') {
    correct = ROUTE_LABELS[argMax(probabilities)] === sample.expected
  } else if (sample.kind === 'noul') {
    correct = probabilities[0] >= 0.5 === sample.expected
  } else if (sample.kind === 'choice') {
    correct = argMax(probabilities) === sample.observedIndex
  } else {
    const score = scoreStats(probabilities)
    const rounded = Math.min(probabilities.length - 1, Math.max(0, Math.round(score.mean)))
    correct = rounded === sample.observedIndex
  }
  return {
    ...sample.raw,
    probabilities,
    confidence: Math.max(...probabilities),
    correct,
  }
}

function liveRecordFromDecision(
  suite: 'accounting' | 'generic',
  id: string,
  stratum: string,
  kind: QuestionKind,
  expected: boolean | string | number,
  observedIndex: number,
  decision: Decision,
  correct: boolean,
): BenchRecord {
  return {
    id, suite, stratum, kind, expected,
    probabilities: decision.probabilities,
    observedIndex,
    confidence: Math.max(...decision.probabilities),
    correct,
  }
}

export async function runLiveCli(cli: LiveCliOptions): Promise<void> {
  const envName = apiKeyEnvForProvider(cli.provider)
  const apiKey = process.env[envName]?.trim()
  if (!apiKey) {
    console.error(`--live --provider=${cli.provider} exige ${envName} dans l’environnement. Aucun appel effectué.`)
    process.exitCode = 1
    return
  }
  const providerPeakRates = getProviderPeakRates(cli.provider)
  const budget = new LiveBudgetGuard({ maxUsd: cli.maxUsd, peakRates: providerPeakRates })
  const networkMs: number[] = []
  const baseFetch = globalThis.fetch.bind(globalThis)
  const budgetFetch: DeepSeekFetch = async (url, init) => {
    if (!init || typeof init.body !== 'string') throw new Error('Corps live absent.')
    const body = JSON.parse(init.body) as Record<string, unknown>
    const reservation = budget.reserveRequest(body)
    let response: Response
    const started = performance.now()
    try {
      response = await baseFetch(url, init)
    } catch (error) {
      budget.settle(reservation)
      throw error
    } finally {
      networkMs.push(performance.now() - started)
    }
    if (!response.ok) {
      budget.settle(reservation)
      return response
    }
    try {
      // Lecture bornée du clone (même plafond 262 144 octets que l'adaptateur) :
      // une réponse géante ne peut pas contourner la limite anti-DoS en --live.
      const text = await readBoundedText(response.clone(), SDE_DEFAULT_MAX_RESPONSE_BYTES)
      const payload: unknown = JSON.parse(text)
      budget.settle(reservation, parseUsagePayload(payload))
    } catch {
      budget.settle(reservation)
    }
    return response
  }

  const includeAccounting = cli.suite === 'all' || cli.suite === 'accounting'
  const includeGeneric = cli.suite === 'all' || cli.suite === 'generic'
  const latenciesMs: number[] = []
  let budgetExceeded = false
  let processedCases = 0
  const batchMode = cli.batch ? 'multi' : 'single'
  const createLiveAdapter = (domainRubric: string): DeepSeekAdapter | OpenAICompatibleAdapter | AnthropicAdapter => {
    if (cli.provider === 'anthropic') {
      return new AnthropicAdapter({ apiKey, domainRubric, fetch: budgetFetch, maxRetries: 0, batchMode })
    }
    return new OpenAICompatibleAdapter({ provider: cli.provider, apiKey, domainRubric, fetch: budgetFetch, maxRetries: 0, batchMode })
  }

  let promptTokens = 0
  let completionTokens = 0
  let cacheHitTokens = 0
  let cacheMissTokens = 0
  let apiCalls = 0
  let deterministicHits = 0
  let adaptiveDebiasTriggered = 0
  const accountingRaw: BenchRecord[] = []
  const genericRaw: BenchRecord[] = []
  const liveSamples: LiveSample[] = []
  const accountingStratum = new Map<string, string>()
  for (const c of ACCOUNTING_ROUTING_CASES) accountingStratum.set(c.id, `route:${c.expectedRoute}`)

  const addLiveUsage = (usage: SdeUsageSummary): void => {
    promptTokens += usage.promptTokens
    completionTokens += usage.completionTokens
    cacheHitTokens += usage.cacheHitTokens
    cacheMissTokens += usage.cacheMissTokens
    apiCalls += usage.apiCalls
    deterministicHits += usage.deterministicHits
    adaptiveDebiasTriggered += usage.adaptiveDebiasTriggered
  }

  if (includeAccounting) {
    const engine = new SheikhDecisionEngine({
      adapter: createLiveAdapter(ACCOUNTING_DOMAIN_RUBRIC),
      deterministicRules: createAccountingRoutingRules(),
    })
    for (const benchCase of ACCOUNTING_ROUTING_CASES) {
      const startedAt = performance.now()
      try {
        const response = await engine.decide({ state: benchCase.question, questions: ACCOUNTING_ROUTING_QUESTIONS })
        latenciesMs.push(performance.now() - startedAt)
        addLiveUsage(response.usage)
        processedCases += 1
        const route = routeDecision(response.decisions)
        if (route.kind !== 'choice') continue
        const record = liveRecordFromDecision(
          'accounting', benchCase.id, `route:${benchCase.expectedRoute}`, 'choice',
          benchCase.expectedRoute, ROUTE_LABELS.indexOf(benchCase.expectedRoute),
          route, route.answer === benchCase.expectedRoute,
        )
        accountingRaw.push(record)
        if (response.usage.apiCalls > 0) {
          liveSamples.push({
            id: benchCase.id,
            suite: 'accounting',
            stratum: `route:${benchCase.expectedRoute}`,
            kind: 'choice',
            expected: benchCase.expectedRoute,
            logits: route.rawLogits ?? logitsFromProbabilities(route.probabilities),
            observedIndex: ROUTE_LABELS.indexOf(benchCase.expectedRoute),
            raw: record,
          })
        }
      } catch (error) {
        if (error instanceof BudgetExceededError || budget.exceeded) { budgetExceeded = true; break }
        const code = error instanceof SdeError ? error.code : 'UPSTREAM_FAILED'
        console.error(`Benchmark live interrompu (${code}) après ${processedCases} cas.`)
        process.exitCode = 1
        return
      }
    }
  }

  if (includeGeneric && !budgetExceeded) {
    const engine = new SheikhDecisionEngine({
      adapter: createLiveAdapter(GENERIC_DECISION_RUBRIC),
    })
    for (const benchCase of GENERIC_BENCH_CASES) {
      const question = genericQuestion(benchCase)
      const startedAt = performance.now()
      try {
        const response = await engine.decide({ state: benchCase.state, questions: [question] })
        latenciesMs.push(performance.now() - startedAt)
        addLiveUsage(response.usage)
        processedCases += 1
        const decision = response.decisions[0]
        const observedIndex = genericObservedIndex(benchCase)
        let correct: boolean
        if (benchCase.kind === 'noul') correct = decision.kind === 'noul' && decision.answer === benchCase.expected
        else if (benchCase.kind === 'choice') correct = decision.kind === 'choice' && decision.answer === benchCase.expected
        else correct = decision.kind === 'score' && decision.roundedScore === benchCase.expected
        const stratum = `generic:${benchCase.family}:${benchCase.kind}:${String(benchCase.expected)}`
        const record = liveRecordFromDecision(
          'generic', benchCase.id, stratum, benchCase.kind, benchCase.expected,
          observedIndex, decision, correct,
        )
        genericRaw.push(record)
        liveSamples.push({
          id: benchCase.id,
          suite: 'generic',
          stratum,
          kind: benchCase.kind,
          expected: benchCase.expected,
          logits: decision.rawLogits ?? logitsFromProbabilities(decision.probabilities),
          observedIndex,
          raw: record,
        })
      } catch (error) {
        if (error instanceof BudgetExceededError || budget.exceeded) { budgetExceeded = true; break }
        const code = error instanceof SdeError ? error.code : 'UPSTREAM_FAILED'
        console.error(`Benchmark live interrompu (${code}) après ${processedCases} cas.`)
        process.exitCode = 1
        return
      }
    }
  }

  const offPeakRates = cli.provider === 'deepseek' ? DEEPSEEK_FLASH_RATES_OFF_PEAK : providerPeakRates
  const totalCostOffPeak = estimateUsageCostUsd(
    { promptTokens, completionTokens, cacheHitTokens, cacheMissTokens },
    offPeakRates,
  )
  const totalCostPeak = estimateUsageCostUsd(
    { promptTokens, completionTokens, cacheHitTokens, cacheMissTokens },
    providerPeakRates,
  )

  // OOF calibré : température ajustée sur 4 plis de `liveSamples`, évaluée sur le 5e.
  let calibratedRecords: BenchRecord[] = []
  let oofAvailable = false
  if (liveSamples.length >= BENCHMARK_FOLDS) {
    const assignments = assignStratifiedFolds(
      liveSamples.map((sample) => ({ id: sample.id, stratum: sample.stratum })),
      BENCHMARK_FOLDS,
    )
    const calibrated: BenchRecord[] = []
    let foldFailure = false
    for (let fold = 0; fold < BENCHMARK_FOLDS && !foldFailure; fold += 1) {
      for (const kind of new Set(liveSamples.map(sample => sample.kind))) {
        const training = liveSamples.filter(sample => sample.kind === kind && assignments.get(sample.id) !== fold)
        if (training.length === 0) { foldFailure = true; break }
        try {
          const fit = fitTemperature(training.map((sample) => ({
            logits: sample.logits,
            observedIndex: sample.observedIndex,
          })))
          for (const sample of liveSamples.filter((item) => item.kind === kind && assignments.get(item.id) === fold)) {
            calibrated.push(calibratedRecord(sample, fit.temperature))
          }
        } catch {
          foldFailure = true
        }
      }
    }
    if (!foldFailure) {
      calibratedRecords = calibrated
      oofAvailable = true
    }
  }

  const rawRecords = [...accountingRaw, ...genericRaw].sort((left, right) => left.id.localeCompare(right.id))
  const metricsRaw = computeProbabilityMetrics(rawRecords)
  const metricsCalibrated = oofAvailable ? computeProbabilityMetrics(calibratedRecords) : null
  console.log(JSON.stringify({
    mode: 'live-opt-in',
    engineVersion: ENGINE_VERSION,
    suite: cli.suite,
    provider: cli.provider,
    batchMode,
    processedCases,
    budgetExceeded,
    budget: {
      maxUsd: cli.maxUsd,
      spentUsdAtPeakRates: budget.spentUsd,
      reservedUsd: budget.reservedUsd,
      requestsSettled: budget.requestsSettled,
      ratesBasis: 'conservative-peak-estimates-not-contractual',
    },
    usage: {
      promptTokens, completionTokens, cacheHitTokens, cacheMissTokens, apiCalls,
      deterministicHits, adaptiveDebiasTriggered,
      kvCacheHitRate: promptTokens > 0 ? cacheHitTokens / promptTokens : 0,
    },
    latencyMs: {
      p95FetchToHeaders: networkMs.length ? percentile(networkMs, 0.95) : null,
      p50: Number(percentile(latenciesMs, 0.5).toFixed(3)),
      p95: Number(percentile(latenciesMs, 0.95).toFixed(3)),
    },
    cost: {
      usdOffPeak: totalCostOffPeak,
      usdPeak: totalCostPeak,
      chfOffPeak: totalCostOffPeak * USD_CHF_INDICATIVE,
      chfPeak: totalCostPeak * USD_CHF_INDICATIVE,
      budgetChargedAtPeakRatesUsd: budget.spentUsd,
    },
    raw: metricsRaw,
    rawOnCalibrationPopulation: computeProbabilityMetrics(liveSamples.map(item => item.raw)),
    calibratedOutOfFold5Fold: metricsCalibrated,
    warning: 'Mesures live réelles ; les plis OOF ajustent la température sur les logprobs observés hors pli.',
  }, null, 2))
  if (budgetExceeded) process.exitCode = 2
}

const isDirectRun = process.argv[1] !== undefined && fileURLToPath(import.meta.url) === process.argv[1]
if (isDirectRun) {
  let cli: LiveCliOptions
  try {
    cli = parseCliArgs(process.argv.slice(2))
  } catch (error) {
    console.error(error instanceof Error ? error.message : 'Options invalides.')
    process.exitCode = 1
    cli = { live: false, suite: 'all', maxUsd: 0.10, provider: 'deepseek', batch: false }
  }
  if (cli.live) {
    await runLiveCli(cli)
  } else if (process.exitCode === undefined) {
    const result = await runBenchmark()
    console.log(JSON.stringify({ ...result, paired: await pairedOffline() }, null, 2))
  }
}

// Même tâche, même transport simulé, caches de préfixe indépendants.
// Le témoin impose une passe sans règles locales ni permutation.
export async function pairedOffline(reviewUsd?: number) {
  const simulate = async (direct: boolean) => {
    const routing = buildEngine(accountingOfflineFetch(ACCOUNTING_ROUTING_CASES), ACCOUNTING_DOMAIN_RUBRIC,
      direct ? undefined : createAccountingRoutingRules(), {})
    const generic = buildEngine(genericOfflineFetch(GENERIC_BENCH_CASES), GENERIC_DECISION_RUBRIC, undefined, {})
    const rows: CaseOutcome[] = []
    async function measure(engine: SheikhDecisionEngine, id: string, state: string,
      q: DecisionQuestion, expected: string | number | boolean) {
      const question: DecisionQuestion = direct && q.kind === 'choice' ? {...q, debias:'none'} : q
      const {decisions:[d],usage} = await engine.decide({state,questions:[question]})
      rows.push({id, accepted:d.recommendation === 'accept',
        correct:(d.kind === 'score' ? d.roundedScore : d.answer) === expected,
        calls:usage.apiCalls, usd:usage.estimatedCostUsdPeak, ms:simulatedLatencyMs(usage)})
    }
    const route = ACCOUNTING_ROUTING_QUESTIONS.find(q=>q.id==='route')!
    for (const c of ACCOUNTING_ROUTING_CASES) await measure(routing,c.id,c.question,route,c.expectedRoute)
    for (const c of GENERIC_BENCH_CASES) await measure(generic,c.id,c.state,genericQuestion(c),c.expected)
    return rows
  }
  return { mode:'simulation-one-question-per-case', reviewUsd:reviewUsd ?? null,
    ...comparePaired(await simulate(false),await simulate(true),reviewUsd) }
}
