/**
 * SDE v1.2 — cœur partagé des adaptateurs OpenAI-compatibles (Mode A logprobs).
 *
 * Utilisé par DeepSeekAdapter (provenances deepseek_*, profil strict) et
 * OpenAICompatibleAdapter (provenances openai_compatible_*). Un seul token de
 * sortie, logprobs sur les symboles autorisés, débiaisage auto/cyclic/none,
 * transport HTTP durci partagé avec AnthropicAdapter.
 */

import { hash128Hex } from './cache.ts'
import {
  buildPrefix,
  defaultSleep,
  isRecord,
  letterForIndex,
  nonNegativeNumber,
  postJsonWithRetryTracked,
  ROUTE_LETTERS,
  SDE_DEFAULT_MAX_RESPONSE_BYTES,
  SDE_DEFAULT_MAX_RETRIES,
  SDE_DEFAULT_RETRY_BASE_DELAY_MS,
  SDE_DEFAULT_TIMEOUT_MS,
  SDE_MAX_TOKEN_LENGTH,
  questionBlock,
  scoreSymbol,
  validateQuestionShape,
  zeroUsage,
  addUsage,
  type SdeFetch,
} from './http.ts'
import {
  choiceConfidence,
  entropyBand,
  logAddExp,
  logSumExp,
  marginAndRatio,
  normalizedEntropy,
  noulConfidence,
  scoreStats,
  temperatureSoftmax,
  uniformDistribution,
} from './math.ts'
import { assertModelAndDataClassAllowed, applyPolicy, effectiveTemperature, resolvePolicy } from './policy.ts'
import { DEFAULT_ALLOWED_ENDPOINT_HOSTS, validateEndpointUrl } from './sanitize.ts'
import {
  SdeError,
  type AdapterBatchResult,
  type AdapterContext,
  type AdapterCostRates,
  type AdapterUsage,
  type BatchMode,
  type ChoiceDecision,
  type ChoiceQuestion,
  type Decision,
  type DecisionAdapter,
  type DecisionPolicy,
  type DecisionQuestion,
  type FallbackMode,
  type NoulDecision,
  type ScoreDecision,
} from './types.ts'

const FALLBACK_CONFIDENCE_CAP = 0.55
const AUTO_CLEAR_MAX_ENTROPY = 0.16
const AUTO_CLEAR_MIN_CONFIDENCE = 0.85
const AUTO_CLEAR_MIN_COVERED_MASS = 0.85
/** Seuil sous lequel un logprob est considéré écrasé par le fournisseur. */
export const DEGENERATE_LOGPROBS_THRESHOLD = -9000

export type OpenAIProvenancePrefix = 'deepseek' | 'openai_compatible'
export type OpenAIProvenanceSource =
  | 'deepseek_logprobs'
  | 'deepseek_fallback_json'
  | 'deepseek_abstain_no_logprobs'
  | 'openai_compatible_logprobs'
  | 'openai_compatible_fallback_json'
  | 'openai_compatible_abstain_no_logprobs'

interface TopLogprob {
  readonly token: string
  readonly logprob: number
}

interface PrimaryReply {
  readonly topLogprobs: readonly TopLogprob[] | null
  readonly usage: AdapterUsage
  readonly hasValidUsage: boolean
}

interface ParsedPayload {
  readonly record: Record<string, unknown>
  readonly choices: readonly unknown[]
}

interface PermutationResult {
  readonly probabilities: number[]
  readonly classLogits?: readonly number[]
  readonly coveredMass: number
  readonly degenerateLogprobs?: boolean
  readonly source: OpenAIProvenanceSource
  readonly usage: AdapterUsage
}

interface LogprobEntry {
  readonly token: string
  readonly logprob: number
  readonly topRaw: unknown
}

interface AggregatedLogits {
  readonly classLogits: number[]
  readonly coveredMass: number
  readonly degenerateLogprobs: boolean
}

const NOUL_YES = new Set(['Y', 'YES', 'OUI', 'TRUE', '1'])
const NOUL_NO = new Set(['N', 'NO', 'NON', 'FALSE', '0'])

export interface OpenAICompatibleCoreOptions {
  /** Nom du fournisseur, utilisé uniquement dans l'empreinte de cache. */
  readonly provider: string
  readonly endpoint: string
  readonly allowedHosts?: readonly string[]
  readonly allowPrivateNetwork?: boolean
  readonly cacheScopePrefix?: string
  readonly model: string
  readonly systemPrompt: string
  readonly fallbackSystemPrompt: string
  readonly sourcePrefix: OpenAIProvenancePrefix
  /** Champs supplémentaires du corps (ex. thinking désactivé pour DeepSeek, reasoning_effort pour OpenAI). */
  readonly bodyExtras?: Readonly<Record<string, unknown>>
  /** Nom du champ de borne de sortie ; défaut 'max_tokens'. */
  readonly maxTokensField?: 'max_tokens' | 'max_completion_tokens'
  /** Indique si le champ `temperature` est envoyé dans le corps ; défaut true. */
  readonly sendTemperature?: boolean
  /** Tarifs vérifiés utilisés pour réserver/régler le budget par tentative. */
  readonly costRates?: AdapterCostRates
  /** En-têtes supplémentaires déjà validés (sans contrôle, non réservés). */
  readonly headers?: Readonly<Record<string, string>>
  readonly timeoutMs?: number
  readonly fallbackMode?: FallbackMode
  /** Température d'échantillonnage Mode A dans (0, 2] ; défaut 1 (décision SDE par argmax). */
  readonly samplingTemperature?: number
  /** 'single' (défaut, rétrocompatible) ou 'multi' (un appel HTTP pour k questions). */
  readonly batchMode?: BatchMode
  readonly warmUpPrefixCache?: boolean
  readonly maxConcurrency?: number
  readonly maxResponseBytes?: number
  readonly maxRetries?: number
  readonly retryBaseDelayMs?: number
  readonly sleep?: (delayMs: number) => Promise<void>
  readonly fetch?: SdeFetch
  readonly apiKey?: string
}

function extractUsageWithValidity(payload: Record<string, unknown>): { readonly usage: AdapterUsage; readonly valid: boolean } {
  const hasRaw = isRecord(payload.usage)
  const raw = hasRaw ? (payload.usage as Record<string, unknown>) : {}
  const parsedPrompt = nonNegativeNumber(raw.prompt_tokens)
  const parsedCompletion = nonNegativeNumber(raw.completion_tokens)
  const promptTokens = parsedPrompt ?? 0
  const completionTokens = parsedCompletion ?? 0
  const directCacheHit = nonNegativeNumber(raw.prompt_cache_hit_tokens)
  let rawCacheHit = directCacheHit ?? 0
  if (raw.prompt_cache_hit_tokens === undefined) {
    // Format OpenAI : prompt_tokens_details.cached_tokens si prompt_cache_hit_tokens absent.
    const details = isRecord(raw.prompt_tokens_details) ? raw.prompt_tokens_details : undefined
    const cached = details !== undefined ? nonNegativeNumber(details.cached_tokens) : null
    if (cached !== null) rawCacheHit = cached
  }
  // Aucun rabais si le compteur dépasse le total annoncé.
  const cacheHitTokens = rawCacheHit <= promptTokens ? rawCacheHit : 0
  // Le total prévaut sur un compteur de cache incohérent.
  const cacheMissTokens = promptTokens - cacheHitTokens
  return {
    usage: {
      promptTokens,
      completionTokens,
      cacheHitTokens,
      cacheMissTokens,
      apiCalls: 1,
      adaptiveDebiasTriggered: 0,
    },
    valid: hasRaw && parsedPrompt !== null && parsedCompletion !== null && rawCacheHit <= promptTokens,
  }
}

function parseEnvelope(payload: unknown): ParsedPayload {
  if (!isRecord(payload) || !Array.isArray(payload.choices) || payload.choices.length === 0) {
    throw new SdeError('MALFORMED_RESPONSE')
  }
  return { record: payload, choices: payload.choices }
}

function parseLogprobEntries(choice: Record<string, unknown>): readonly LogprobEntry[] | null {
  if (!isRecord(choice.logprobs)) return null
  const content = choice.logprobs.content
  if (!Array.isArray(content) || content.length === 0) return null
  const entries: LogprobEntry[] = []
  for (const raw of content) {
    if (!isRecord(raw) || typeof raw.token !== 'string') throw new SdeError('MALFORMED_RESPONSE')
    if (typeof raw.logprob !== 'number' || !Number.isFinite(raw.logprob) || raw.logprob > 1e-6) {
      throw new SdeError('MALFORMED_RESPONSE')
    }
    entries.push({ token: raw.token, logprob: raw.logprob, topRaw: raw.top_logprobs })
  }
  return entries
}

function parseTopLogprobs(raw: unknown): readonly TopLogprob[] | null {
  if (!Array.isArray(raw) || raw.length === 0) return null
  const entries: TopLogprob[] = []
  for (const item of raw) {
    if (!isRecord(item) || typeof item.token !== 'string') throw new SdeError('MALFORMED_RESPONSE')
    if (item.token.length > SDE_MAX_TOKEN_LENGTH) throw new SdeError('MALFORMED_RESPONSE')
    if (typeof item.logprob !== 'number' || !Number.isFinite(item.logprob) || item.logprob > 1e-6) {
      throw new SdeError('MALFORMED_RESPONSE')
    }
    entries.push({ token: item.token, logprob: item.logprob })
  }
  return entries
}

function parsePrimaryReply(payload: unknown): PrimaryReply {
  const envelope = parseEnvelope(payload)
  const choice = envelope.choices[0]
  if (!isRecord(choice)) throw new SdeError('MALFORMED_RESPONSE')
  const entries = parseLogprobEntries(choice)
  const usageInfo = extractUsageWithValidity(envelope.record)
  return {
    topLogprobs: entries === null ? null : parseTopLogprobs(entries[0].topRaw),
    usage: usageInfo.usage,
    hasValidUsage: usageInfo.valid,
  }
}

/** Détecteur de logprobs écrasés : une seule entrée dominante, toutes les autres <= -9000. */
export function isDegenerateLogprobs(topLogprobs: readonly TopLogprob[]): boolean {
  if (topLogprobs.length < 2) return false
  let dominant = 0
  for (const entry of topLogprobs) {
    if (entry.logprob > DEGENERATE_LOGPROBS_THRESHOLD) dominant += 1
  }
  return dominant === 1
}

function oneHot(index: number, size: number): number[] {
  return Array.from({ length: size }, (_, position) => (position === index ? 1 : 0))
}

function argMax(probabilities: readonly number[]): number {
  let bestIndex = 0
  for (let index = 1; index < probabilities.length; index += 1) {
    if (probabilities[index] > probabilities[bestIndex]) bestIndex = index
  }
  return bestIndex
}

function aggregateClassLogits(
  topLogprobs: readonly TopLogprob[],
  classForNormalizedToken: (normalizedToken: string) => number | null,
  size: number,
): AggregatedLogits {
  // Un même token de surface ne doit jamais être compté deux fois.
  const bestByToken = new Map<string, number>()
  for (const entry of topLogprobs) {
    const normalized = entry.token.trim().toUpperCase()
    if (normalized.length === 0) continue
    if (classForNormalizedToken(normalized) === null) continue
    const existing = bestByToken.get(normalized)
    if (existing === undefined || entry.logprob > existing) bestByToken.set(normalized, entry.logprob)
  }
  const classLogMass = Array.from({ length: size }, () => Number.NEGATIVE_INFINITY)
  for (const [token, logprob] of bestByToken) {
    const classification = classForNormalizedToken(token)
    if (classification === null) continue
    classLogMass[classification] = logAddExp(classLogMass[classification], logprob)
  }
  const totalLogMass = logSumExp(classLogMass)
  const coveredMass = totalLogMass === Number.NEGATIVE_INFINITY
    ? 0
    : Math.min(1, Math.exp(totalLogMass))
  let maxLog = Number.NEGATIVE_INFINITY
  for (const mass of classLogMass) {
    if (mass > maxLog) maxLog = mass
  }
  const classLogits = maxLog === Number.NEGATIVE_INFINITY
    ? classLogMass.map(() => Number.NEGATIVE_INFINITY)
    : classLogMass.map((mass) => (mass === Number.NEGATIVE_INFINITY ? Number.NEGATIVE_INFINITY : mass - maxLog))
  return {
    classLogits,
    coveredMass,
    degenerateLogprobs: isDegenerateLogprobs(topLogprobs),
  }
}

function probabilitiesFromLogits(classLogits: readonly number[], temperature: number): number[] {
  if (classLogits.every((logit) => logit === Number.NEGATIVE_INFINITY)) {
    return uniformDistribution(classLogits.length)
  }
  return temperatureSoftmax(classLogits, temperature)
}

function batchQuestionBlock(questions: readonly DecisionQuestion[]): string {
  const items = questions.map((question, index) => [
    `<sde_item index="${index + 1}">`,
    questionBlock(question),
    '</sde_item>',
  ].join('\n'))
  return [
    '<sde_batch>',
    ...items,
    `<sde_output>Réponds strictement une ligne par question, au format 1: &lt;SYMBOLE&gt;, 2: &lt;SYMBOLE&gt;, ..., avec un espace après les deux-points, sans aucun autre texte.</sde_output>`,
    '</sde_batch>',
  ].join('\n')
}

function alignBatchSlots(
  entries: readonly LogprobEntry[],
  questionCount: number,
): Array<readonly TopLogprob[] | null> {
  const slots: Array<readonly TopLogprob[] | null> = Array.from({ length: questionCount }, () => null)
  if (entries.length === 0) return slots
  let text = ''
  const ranges: Array<{ readonly start: number; readonly end: number; readonly index: number }> = []
  for (let index = 0; index < entries.length; index += 1) {
    const start = text.length
    text += entries[index].token
    ranges.push({ start, end: text.length, index })
  }
  const tokenRangeAt = (offset: number): { readonly start: number; readonly end: number; readonly index: number } | null => {
    for (const range of ranges) {
      if (offset >= range.start && offset < range.end) return range
    }
    return null
  }
  for (let questionIndex = 1; questionIndex <= questionCount; questionIndex += 1) {
    const pattern = new RegExp(`(?:^|\\n)[ \\t]*${questionIndex}[ \\t]*:`, 'g')
    const match = pattern.exec(text)
    if (match === null) continue
    const separatorEnd = match.index + match[0].length
    let position = separatorEnd
    while (position < text.length && (text[position] === ' ' || text[position] === '\t')) position += 1
    if (position >= text.length) continue
    const nextChar = text[position]
    if (nextChar === '\n' || nextChar === '\r') continue
    const range = tokenRangeAt(position)
    if (range === null || range.start < separatorEnd) continue
    const entry = entries[range.index]
    if (entry.token.trim().length === 0) continue
    const top = parseTopLogprobs(entry.topRaw)
    if (top !== null) slots[questionIndex - 1] = top
  }
  return slots
}

function noulTokenClass(token: string): number | null {
  if (NOUL_YES.has(token)) return 0
  if (NOUL_NO.has(token)) return 1
  return null
}

function choiceTokenClass(token: string, count: number): number | null {
  if (token.length !== 1) return null
  const index = ROUTE_LETTERS.indexOf(token)
  return index >= 0 && index < count ? index : null
}

function scoreTokenClass(token: string, scale: number): number | null {
  if (scale <= 10) {
    if (!/^[0-9]$/.test(token)) return null
    const index = Number(token)
    return index < scale ? index : null
  }
  return choiceTokenClass(token, scale)
}

export class OpenAICompatibleCore implements DecisionAdapter {
  readonly rubricHash: string
  readonly cacheScope: string
  readonly model: string
  private readonly endpoint: string
  private readonly allowedHosts: readonly string[] | undefined
  private readonly allowPrivateNetwork: boolean
  private readonly sourcePrefix: OpenAIProvenancePrefix
  private readonly bodyExtras: Readonly<Record<string, unknown>>
  private readonly maxTokensField: 'max_tokens' | 'max_completion_tokens'
  private readonly sendTemperature: boolean
  private readonly costRates: AdapterCostRates | undefined
  private readonly headers: Readonly<Record<string, string>>
  private readonly timeoutMs: number
  private readonly fallbackMode: FallbackMode
  private readonly samplingTemperature: number
  private readonly batchMode: BatchMode
  private readonly warmUpPrefixCache: boolean
  private readonly maxConcurrency: number
  private readonly systemPrompt: string
  private readonly fallbackSystemPrompt: string
  private readonly maxResponseBytes: number
  private readonly maxRetries: number
  private readonly retryBaseDelayMs: number
  private readonly sleep: (delayMs: number) => Promise<void>
  private readonly apiKey: string
  private readonly transport: SdeFetch

  constructor(options: OpenAICompatibleCoreOptions) {
    if (!options || typeof options.apiKey !== 'string') throw new SdeError('INVALID_INPUT')
    this.apiKey = options.apiKey
    this.endpoint = options.endpoint
    this.allowedHosts = options.allowedHosts
    this.allowPrivateNetwork = options.allowPrivateNetwork ?? false
    this.model = options.model
    this.sourcePrefix = options.sourcePrefix
    this.bodyExtras = options.bodyExtras ?? {}
    this.maxTokensField = options.maxTokensField ?? 'max_tokens'
    this.sendTemperature = options.sendTemperature ?? true
    this.costRates = options.costRates
    this.headers = options.headers ?? {}
    this.systemPrompt = options.systemPrompt
    this.fallbackSystemPrompt = options.fallbackSystemPrompt
    this.timeoutMs = options.timeoutMs ?? SDE_DEFAULT_TIMEOUT_MS
    this.fallbackMode = options.fallbackMode ?? 'abstain'
    this.samplingTemperature = options.samplingTemperature ?? 1
    this.batchMode = options.batchMode ?? 'single'
    this.warmUpPrefixCache = options.warmUpPrefixCache ?? true
    this.maxConcurrency = options.maxConcurrency ?? 4
    this.maxResponseBytes = options.maxResponseBytes ?? SDE_DEFAULT_MAX_RESPONSE_BYTES
    this.maxRetries = options.maxRetries ?? SDE_DEFAULT_MAX_RETRIES
    this.retryBaseDelayMs = options.retryBaseDelayMs ?? SDE_DEFAULT_RETRY_BASE_DELAY_MS
    this.sleep = options.sleep ?? defaultSleep
    this.transport = options.fetch ?? ((url, init) => {
      if (typeof globalThis.fetch !== 'function') throw new Error('fetch unavailable')
      return globalThis.fetch(url, init)
    })
    if (typeof options.endpoint !== 'string' || typeof options.model !== 'string' || options.model.trim().length === 0) {
      throw new SdeError('INVALID_INPUT')
    }
    if (this.fallbackMode !== 'abstain' && this.fallbackMode !== 'json') {
      throw new SdeError('INVALID_INPUT')
    }
    if (
      typeof this.samplingTemperature !== 'number' ||
      !Number.isFinite(this.samplingTemperature) ||
      this.samplingTemperature <= 0 ||
      this.samplingTemperature > 2
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    if (this.batchMode !== 'single' && this.batchMode !== 'multi') {
      throw new SdeError('INVALID_INPUT')
    }
    if (!Number.isFinite(this.timeoutMs) || this.timeoutMs <= 0) throw new SdeError('INVALID_INPUT')
    if (!Number.isInteger(this.maxConcurrency) || this.maxConcurrency < 1) {
      throw new SdeError('INVALID_INPUT')
    }
    if (!Number.isInteger(this.maxResponseBytes) || this.maxResponseBytes < 1 || this.maxResponseBytes > 10_000_000) {
      throw new SdeError('INVALID_INPUT')
    }
    if (!Number.isInteger(this.maxRetries) || this.maxRetries < 0 || this.maxRetries > 5) {
      throw new SdeError('INVALID_INPUT')
    }
    if (typeof this.retryBaseDelayMs !== 'number' || !Number.isFinite(this.retryBaseDelayMs) || this.retryBaseDelayMs < 0 || this.retryBaseDelayMs > 10_000) {
      throw new SdeError('INVALID_INPUT')
    }
    if (typeof this.warmUpPrefixCache !== 'boolean') throw new SdeError('INVALID_INPUT')
    if (typeof options.sleep !== 'undefined' && typeof options.sleep !== 'function') {
      throw new SdeError('INVALID_INPUT')
    }
    if (this.allowedHosts !== undefined && !Array.isArray(this.allowedHosts)) {
      throw new SdeError('INVALID_URL')
    }
    if (typeof this.allowPrivateNetwork !== 'boolean') throw new SdeError('INVALID_INPUT')
    this.rubricHash = hash128Hex(this.systemPrompt)
    const batchSuffix = this.batchMode === 'multi' ? '\nbatch:multi' : ''
    this.cacheScope = hash128Hex(`${options.cacheScopePrefix ?? options.provider}\n${this.model}\n${this.endpoint}${batchSuffix}`)
  }

  async decide(
    questions: readonly DecisionQuestion[],
    context: AdapterContext,
  ): Promise<AdapterBatchResult> {
    const endpoint = validateEndpointUrl(
      this.endpoint,
      this.allowedHosts ?? DEFAULT_ALLOWED_ENDPOINT_HOSTS,
      this.allowPrivateNetwork,
    )
    const apiKey = this.apiKey.trim()
    if (apiKey.length === 0) throw new SdeError('NOT_CONFIGURED')
    if (!context || typeof context !== 'object' || typeof context.state !== 'string' || !Array.isArray(questions)) {
      throw new SdeError('INVALID_INPUT')
    }
    // Validation complète même hors moteur : aucune politique partielle ou NaN.
    const policy = resolvePolicy(context.policy as Partial<DecisionPolicy> | undefined)
    // Vérification d'autorisation modèle et classe avant tout appel ou calcul.
    assertModelAndDataClassAllowed(context.trust, this.model, context.dataClass)
    if (questions.length === 0) return { decisions: [], usage: zeroUsage(), modelUsed: this.model }
    for (const question of questions) validateQuestionShape(question)

    const prefix = buildPrefix(context.state)
    if (this.batchMode === 'multi' && questions.length > 1) {
      return await this.evaluateBatchMode(endpoint, apiKey, prefix, questions, policy, context)
    }
    const results = Array.from<{ readonly decision: Decision; readonly usage: AdapterUsage }>({
      length: questions.length,
    })
    const runAt = async (index: number): Promise<void> => {
      results[index] = await this.evaluateQuestion(
        endpoint, apiKey, prefix, questions[index], policy, context,
      )
    }

    if (this.warmUpPrefixCache && questions.length > 1) {
      // Question 1 d'abord : le préfixe système + rubrique + état chauffe le KV cache.
      await runAt(0)
      const tasks: Array<() => Promise<void>> = []
      for (let index = 1; index < questions.length; index += 1) {
        tasks.push(() => runAt(index))
      }
      await this.runWithConcurrency(tasks)
    } else {
      const tasks: Array<() => Promise<void>> = []
      for (let index = 0; index < questions.length; index += 1) {
        tasks.push(() => runAt(index))
      }
      await this.runWithConcurrency(tasks)
    }

    let usage = zeroUsage()
    const decisions: Decision[] = []
    for (const result of results) {
      usage = addUsage(usage, result.usage)
      decisions.push(result.decision)
    }
    return { decisions, usage, modelUsed: this.model }
  }

  private source(kind: 'logprobs' | 'fallback_json' | 'abstain_no_logprobs'): OpenAIProvenanceSource {
    return `${this.sourcePrefix}_${kind}` as OpenAIProvenanceSource
  }

  private async runWithConcurrency(tasks: ReadonlyArray<() => Promise<void>>): Promise<void> {
    let nextIndex = 0
    const worker = async (): Promise<void> => {
      while (nextIndex < tasks.length) {
        const current = nextIndex
        nextIndex += 1
        await tasks[current]()
      }
    }
    const workers: Array<Promise<void>> = []
    const count = Math.min(this.maxConcurrency, tasks.length)
    for (let workerIndex = 0; workerIndex < count; workerIndex += 1) workers.push(worker())
    await Promise.all(workers)
  }

  private async evaluateQuestion(
    endpoint: string,
    apiKey: string,
    prefix: string,
    question: DecisionQuestion,
    policy: DecisionPolicy,
    context: AdapterContext,
  ): Promise<{ readonly decision: Decision; readonly usage: AdapterUsage }> {
    const temperature = effectiveTemperature(policy, question.id, question.kind)
    if (question.kind === 'choice' && question.debias === 'cyclic') {
      return await this.evaluateCyclicChoice(endpoint, apiKey, prefix, question, policy, temperature, context)
    }
    const originalOptions = question.kind === 'choice' ? question.options : undefined
    const first = await this.evaluatePermutation(
      endpoint, apiKey, prefix, question, originalOptions, temperature, context,
    )
    if (question.kind === 'choice' && (question.debias === undefined || question.debias === 'auto')) {
      const rawConfidence = choiceConfidence(first.probabilities)
      const effectiveConfidence = first.source === this.source('fallback_json')
        ? Math.min(rawConfidence, FALLBACK_CONFIDENCE_CAP)
        : rawConfidence
      const clear =
        normalizedEntropy(first.probabilities) < AUTO_CLEAR_MAX_ENTROPY &&
        effectiveConfidence >= AUTO_CLEAR_MIN_CONFIDENCE &&
        first.coveredMass >= AUTO_CLEAR_MIN_COVERED_MASS
      if (clear) {
        const decision = this.buildDecision(
          question, originalOptions, first.probabilities, first.coveredMass,
          first.source, policy, false,
          { rawLogits: first.classLogits, degenerateLogprobs: first.degenerateLogprobs },
        )
        return { decision, usage: first.usage }
      }
      const second = await this.evaluateShiftedChoice(
        endpoint, apiKey, prefix, question, policy, temperature, context,
      )
      const combined = this.combineCyclic(question, first, second, policy, true)
      return {
        decision: combined.decision,
        usage: { ...combined.usage, adaptiveDebiasTriggered: 1 },
      }
    }
    const decision = this.buildDecision(
      question, originalOptions, first.probabilities, first.coveredMass,
      first.source, policy, question.kind === 'choice' ? false : undefined,
      { rawLogits: first.classLogits, degenerateLogprobs: first.degenerateLogprobs },
    )
    return { decision, usage: first.usage }
  }

  private async evaluateBatchMode(
    endpoint: string,
    apiKey: string,
    prefix: string,
    questions: readonly DecisionQuestion[],
    policy: DecisionPolicy,
    context: AdapterContext,
  ): Promise<AdapterBatchResult> {
    const tracked = await postJsonWithRetryTracked(
      this.transport,
      endpoint,
      {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        ...this.headers,
      },
      this.batchBody(prefix, questions),
      this.httpOptions(context),
    )
    let envelope: ParsedPayload
    let choice: unknown
    let entries: readonly LogprobEntry[] | null
    try {
      envelope = parseEnvelope(tracked.payload)
      choice = envelope.choices[0]
      if (!isRecord(choice)) throw new SdeError('MALFORMED_RESPONSE')
      entries = parseLogprobEntries(choice)
    } catch (error) {
      tracked.reservation?.keepReserved()
      throw error
    }
    const usageInfo = extractUsageWithValidity(envelope.record)
    tracked.reservation?.settle(usageInfo.valid ? usageInfo.usage : undefined)
    const batchUsage = usageInfo.usage
    const slots = entries === null
      ? Array.from({ length: questions.length }, () => null)
      : alignBatchSlots(entries, questions.length)
    const decisions: Decision[] = []
    let extraUsage = zeroUsage()
    let adaptiveCount = 0
    for (let index = 0; index < questions.length; index += 1) {
      const question = questions[index]
      const slot = slots[index]
      if (slot === null) {
        const targeted = await this.evaluateQuestion(endpoint, apiKey, prefix, question, policy, context)
        decisions.push(targeted.decision)
        extraUsage = addUsage(extraUsage, targeted.usage)
        adaptiveCount += targeted.usage.adaptiveDebiasTriggered
        continue
      }
      const temperature = effectiveTemperature(policy, question.id, question.kind)
      const firstPartial = this.permutationFromTopLogprobs(question, slot, temperature)
      const first: PermutationResult = { ...firstPartial, usage: zeroUsage() }
      if (question.kind === 'choice') {
        if (question.debias === 'cyclic') {
          const second = await this.evaluateShiftedChoice(endpoint, apiKey, prefix, question, policy, temperature, context)
          const combined = this.combineCyclic(question, first, second, policy, false)
          decisions.push(combined.decision)
          extraUsage = addUsage(extraUsage, combined.usage)
          adaptiveCount += combined.usage.adaptiveDebiasTriggered
          continue
        }
        if (question.debias === undefined || question.debias === 'auto') {
          const rawConfidence = choiceConfidence(first.probabilities)
          const effectiveConfidence = first.source === this.source('fallback_json')
            ? Math.min(rawConfidence, FALLBACK_CONFIDENCE_CAP)
            : rawConfidence
          const clear =
            normalizedEntropy(first.probabilities) < AUTO_CLEAR_MAX_ENTROPY &&
            effectiveConfidence >= AUTO_CLEAR_MIN_CONFIDENCE &&
            first.coveredMass >= AUTO_CLEAR_MIN_COVERED_MASS
          if (!clear) {
            const second = await this.evaluateShiftedChoice(endpoint, apiKey, prefix, question, policy, temperature, context)
            const combined = this.combineCyclic(question, first, second, policy, true)
            decisions.push(combined.decision)
            extraUsage = addUsage(extraUsage, { ...combined.usage, adaptiveDebiasTriggered: 1 })
            adaptiveCount += 1
            continue
          }
        }
      }
      decisions.push(this.buildDecision(
        question,
        question.kind === 'choice' ? question.options : undefined,
        first.probabilities,
        first.coveredMass,
        first.source,
        policy,
        question.kind === 'choice' ? false : undefined,
        { rawLogits: first.classLogits, degenerateLogprobs: first.degenerateLogprobs },
      ))
    }
    return {
      decisions,
      usage: addUsage(batchUsage, { ...extraUsage, adaptiveDebiasTriggered: adaptiveCount }),
      modelUsed: this.model,
    }
  }

  private async evaluateCyclicChoice(
    endpoint: string,
    apiKey: string,
    prefix: string,
    question: ChoiceQuestion,
    policy: DecisionPolicy,
    temperature: number,
    context: AdapterContext,
  ): Promise<{ readonly decision: Decision; readonly usage: AdapterUsage }> {
    const first = await this.evaluatePermutation(
      endpoint, apiKey, prefix, question, question.options, temperature, context,
    )
    const second = await this.evaluateShiftedChoice(
      endpoint, apiKey, prefix, question, policy, temperature, context,
    )
    return this.combineCyclic(question, first, second, policy, false)
  }

  private async evaluateShiftedChoice(
    endpoint: string,
    apiKey: string,
    prefix: string,
    question: ChoiceQuestion,
    policy: DecisionPolicy,
    temperature: number,
    context: AdapterContext,
  ): Promise<PermutationResult> {
    void policy
    const count = question.options.length
    const offset = Math.floor(count / 2)
    const shownOptions = question.options.map(
      (_, index) => question.options[(index + offset) % count],
    )
    return await this.evaluatePermutation(
      endpoint, apiKey, prefix, question, shownOptions, temperature, context,
    )
  }

  private combineCyclic(
    question: ChoiceQuestion,
    first: PermutationResult,
    second: PermutationResult,
    policy: DecisionPolicy,
    adaptiveTriggered: boolean,
  ): { readonly decision: Decision; readonly usage: AdapterUsage } {
    const count = question.options.length
    const offset = Math.floor(count / 2)
    let averages = Array.from({ length: count }, () => 0)
    let coveredMass = 0
    for (const [shift, result] of [[0, first], [offset, second]] as const) {
      coveredMass += result.coveredMass / 2
      for (let shownIndex = 0; shownIndex < count; shownIndex += 1) {
        const originalIndex = (shownIndex + shift) % count
        averages[originalIndex] += result.probabilities[shownIndex] / 2
      }
    }
    const sources: readonly OpenAIProvenanceSource[] = [first.source, second.source]
    const fallbackSource = this.source('fallback_json')
    const abstainSource = this.source('abstain_no_logprobs')
    let source = this.source('logprobs')
    if (sources.includes(fallbackSource)) {
      source = fallbackSource
    } else if (sources.includes(abstainSource)) {
      // Une seule passe sans logprobs ne doit jamais devenir confiante par moyenne.
      source = abstainSource
      coveredMass = 0
      averages = uniformDistribution(count)
    }
    const decision = this.buildDecision(
      question, question.options, averages, coveredMass, source, policy, adaptiveTriggered,
      { degenerateLogprobs: first.degenerateLogprobs === true || second.degenerateLogprobs === true },
    )
    return { decision, usage: addUsage(first.usage, second.usage) }
  }

  private async evaluatePermutation(
    endpoint: string,
    apiKey: string,
    prefix: string,
    question: DecisionQuestion,
    shownOptions: readonly string[] | undefined,
    temperature: number,
    context: AdapterContext,
  ): Promise<PermutationResult> {
    const body = this.primaryBody(prefix, question, shownOptions)
    const tracked = await postJsonWithRetryTracked(
      this.transport,
      endpoint,
      {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        ...this.headers,
      },
      body,
      this.httpOptions(context),
    )
    let reply: PrimaryReply
    try {
      reply = parsePrimaryReply(tracked.payload)
    } catch (error) {
      tracked.reservation?.keepReserved()
      throw error
    }
    tracked.reservation?.settle(reply.hasValidUsage ? reply.usage : undefined)
    if (reply.topLogprobs === null) {
      if (this.fallbackMode === 'abstain') {
        const size = question.kind === 'noul' ? 2 : question.kind === 'choice' ? question.options.length : question.scale
        return {
          probabilities: uniformDistribution(size),
          coveredMass: 0,
          source: this.source('abstain_no_logprobs'),
          usage: reply.usage,
        }
      }
      return await this.fallbackJson(endpoint, apiKey, prefix, question, shownOptions, reply.usage, context)
    }

    return { ...this.permutationFromTopLogprobs(question, reply.topLogprobs, temperature), usage: reply.usage }
  }

  private permutationFromTopLogprobs(
    question: DecisionQuestion,
    topLogprobs: readonly TopLogprob[],
    temperature: number,
  ): Omit<PermutationResult, 'usage'> {
    const source = this.source('logprobs')
    if (question.kind === 'noul') {
      const aggregated = aggregateClassLogits(topLogprobs, noulTokenClass, 2)
      const hasFinite = aggregated.classLogits.some((logit) => logit !== Number.NEGATIVE_INFINITY)
      return {
        probabilities: probabilitiesFromLogits(aggregated.classLogits, temperature),
        ...(hasFinite ? { classLogits: aggregated.classLogits } : {}),
        coveredMass: aggregated.coveredMass,
        ...(aggregated.degenerateLogprobs ? { degenerateLogprobs: true } : {}),
        source,
      }
    }
    if (question.kind === 'choice') {
      const count = question.options.length
      const aggregated = aggregateClassLogits(topLogprobs, (token) => choiceTokenClass(token, count), count)
      const hasFinite = aggregated.classLogits.some((logit) => logit !== Number.NEGATIVE_INFINITY)
      return {
        probabilities: probabilitiesFromLogits(aggregated.classLogits, temperature),
        ...(hasFinite ? { classLogits: aggregated.classLogits } : {}),
        coveredMass: aggregated.coveredMass,
        ...(aggregated.degenerateLogprobs ? { degenerateLogprobs: true } : {}),
        source,
      }
    }
    const scale = question.scale
    const aggregated = aggregateClassLogits(topLogprobs, (token) => scoreTokenClass(token, scale), scale)
    const hasFinite = aggregated.classLogits.some((logit) => logit !== Number.NEGATIVE_INFINITY)
    return {
      probabilities: probabilitiesFromLogits(aggregated.classLogits, temperature),
      ...(hasFinite ? { classLogits: aggregated.classLogits } : {}),
      coveredMass: aggregated.coveredMass,
      ...(aggregated.degenerateLogprobs ? { degenerateLogprobs: true } : {}),
      source,
    }
  }

  private batchBody(
    prefix: string,
    questions: readonly DecisionQuestion[],
  ): Record<string, unknown> {
    return {
      model: this.model,
      messages: [
        { role: 'system', content: this.systemPrompt },
        { role: 'user', content: prefix },
        { role: 'user', content: batchQuestionBlock(questions) },
      ],
      ...this.bodyExtras,
      ...(this.sendTemperature ? { temperature: this.samplingTemperature } : {}),
      [this.maxTokensField]: Math.min(256, questions.length * 6 + 4),
      logprobs: true,
      top_logprobs: 20,
      stream: false,
    }
  }

  private primaryBody(
    prefix: string,
    question: DecisionQuestion,
    shownOptions?: readonly string[],
  ): Record<string, unknown> {
    return {
      model: this.model,
      messages: [
        { role: 'system', content: this.systemPrompt },
        { role: 'user', content: prefix },
        { role: 'user', content: questionBlock(question, shownOptions) },
      ],
      ...this.bodyExtras,
      ...(this.sendTemperature ? { temperature: this.samplingTemperature } : {}),
      [this.maxTokensField]: 1,
      logprobs: true,
      top_logprobs: 20,
      stream: false,
    }
  }

  private async fallbackJson(
    endpoint: string,
    apiKey: string,
    prefix: string,
    question: DecisionQuestion,
    shownOptions: readonly string[] | undefined,
    firstUsage: AdapterUsage,
    context: AdapterContext,
  ): Promise<PermutationResult> {
    const body = {
      model: this.model,
      messages: [
        { role: 'system', content: this.fallbackSystemPrompt },
        { role: 'user', content: prefix },
        { role: 'user', content: questionBlock(question, shownOptions) },
        {
          role: 'user',
          content: '<sde_output>Réponds uniquement en JSON strict : {"answer":"&lt;symbole&gt;"}</sde_output>',
        },
      ],
      ...this.bodyExtras,
      ...(this.sendTemperature ? { temperature: 0 } : {}),
      [this.maxTokensField]: 48,
      response_format: { type: 'json_object' },
      stream: false,
    }
    const tracked = await postJsonWithRetryTracked(
      this.transport,
      endpoint,
      {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        ...this.headers,
      },
      body,
      this.httpOptions(context),
    )
    let envelope: ParsedPayload
    let choice: unknown
    try {
      envelope = parseEnvelope(tracked.payload)
      choice = envelope.choices[0]
      if (!isRecord(choice) || !isRecord(choice.message) || typeof choice.message.content !== 'string') {
        throw new SdeError('MALFORMED_RESPONSE')
      }
    } catch (error) {
      tracked.reservation?.keepReserved()
      throw error
    }
    const usageInfo = extractUsageWithValidity(envelope.record)
    tracked.reservation?.settle(usageInfo.valid ? usageInfo.usage : undefined)
    let parsed: unknown
    try {
      parsed = JSON.parse(choice.message.content)
    } catch {
      throw new SdeError('MALFORMED_RESPONSE')
    }
    if (!isRecord(parsed) || typeof parsed.answer !== 'string') throw new SdeError('MALFORMED_RESPONSE')
    const answer = parsed.answer.trim().toUpperCase()
    const size = question.kind === 'noul' ? 2 : question.kind === 'choice' ? question.options.length : question.scale
    let index: number | null = null
    if (question.kind === 'noul') index = noulTokenClass(answer)
    else if (question.kind === 'choice') index = choiceTokenClass(answer, question.options.length)
    else index = scoreTokenClass(answer, question.scale)
    if (index === null) throw new SdeError('MALFORMED_RESPONSE')
    return {
      probabilities: oneHot(index, size),
      coveredMass: 1,
      source: this.source('fallback_json'),
      usage: addUsage(firstUsage, usageInfo.usage),
    }
  }

  private buildDecision(
    question: DecisionQuestion,
    shownOptions: readonly string[] | undefined,
    probabilities: readonly number[],
    coveredMass: number,
    source: OpenAIProvenanceSource,
    policy: DecisionPolicy,
    adaptiveTriggered?: boolean,
    extras?: { readonly rawLogits?: readonly number[]; readonly degenerateLogprobs?: boolean },
  ): Decision {
    const entropy = normalizedEntropy(probabilities)
    const band = entropyBand(entropy)
    const extremes = marginAndRatio(probabilities)
    const id = question.id
    const prompt = question.prompt
    let rawConfidence: number
    let decision: Decision
    if (question.kind === 'noul') {
      const pYes = probabilities[0]
      rawConfidence = noulConfidence(pYes)
      decision = {
        kind: 'noul', id, prompt, source, probabilities: [pYes, probabilities[1]],
        answer: pYes >= 0.5,
        confidence: rawConfidence, normalizedEntropy: entropy, entropyBand: band,
        margin: extremes.margin, ratio: extremes.ratio, coveredMass,
        recommendation: 'escalate',
      } satisfies NoulDecision
    } else if (question.kind === 'choice') {
      const options = shownOptions ?? question.options
      rawConfidence = choiceConfidence(probabilities)
      decision = {
        kind: 'choice', id, prompt, source, probabilities: [...probabilities],
        options: [...options],
        answer: options[argMax(probabilities)],
        adaptiveDebiasTriggered: adaptiveTriggered ?? false,
        confidence: rawConfidence, normalizedEntropy: entropy, entropyBand: band,
        margin: extremes.margin, ratio: extremes.ratio, coveredMass,
        recommendation: 'escalate',
      } satisfies ChoiceDecision
    } else {
      const stats = scoreStats(probabilities)
      rawConfidence = stats.confidence
      const score = stats.mean
      const roundedScore = Math.min(question.scale - 1, Math.max(0, Math.round(score)))
      decision = {
        kind: 'score', id, prompt, source, probabilities: [...probabilities],
        scale: question.scale, score, mad: stats.mad, roundedScore,
        confidence: rawConfidence, normalizedEntropy: entropy, entropyBand: band,
        margin: extremes.margin, ratio: extremes.ratio, coveredMass,
        recommendation: 'escalate',
      } satisfies ScoreDecision
    }
    const confidence =
      source === this.source('fallback_json')
        ? Math.min(rawConfidence, FALLBACK_CONFIDENCE_CAP)
        : rawConfidence
    const extra: Record<string, unknown> = {}
    if (extras?.rawLogits !== undefined) extra.rawLogits = [...extras.rawLogits]
    if (extras?.degenerateLogprobs === true) extra.degenerateLogprobs = true
    return applyPolicy({ ...decision, confidence, ...extra } as Decision, policy)
  }

  private httpOptions(context: AdapterContext) {
    return {
      timeoutMs: this.timeoutMs,
      maxRetries: this.maxRetries,
      retryBaseDelayMs: this.retryBaseDelayMs,
      maxResponseBytes: this.maxResponseBytes,
      sleep: this.sleep,
      budget: context.budget,
      costRates: this.costRates?.peak,
      trust: context.trust,
      model: this.model,
      dataClass: context.dataClass,
    }
  }
}

export { letterForIndex, scoreSymbol }
