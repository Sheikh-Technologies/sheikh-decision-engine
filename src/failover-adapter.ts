/**
 * SDE v1.4 — bascule automatique multi-fournisseurs avec circuit breaker léger.
 *
 * Bascule uniquement sur erreur fournisseur/transitoire (UPSTREAM_FAILED,
 * TIMEOUT, MALFORMED_RESPONSE) ou erreur inconnue non SdeError. Ne bascule
 * jamais sur INVALID_INPUT, INVALID_URL, NOT_CONFIGURED, BUDGET_EXCEEDED,
 * COST_UNKNOWN, MODEL_FORBIDDEN ou DATA_CLASS_FORBIDDEN.
 *
 * Sécurité :
 * - Vérifie l'autorisation (modèle, classe de donnée) avant CHAQUE candidat.
 * - Partage le même garde-fou budgétaire `context.budget` entre toutes les tentatives.
 * - Expose `cacheIsolated = false` pour empêcher tout hit croisé entre primaire et secours.
 */

import { hash128Hex } from './cache.ts'
import { isRecord } from './http.ts'
import { assertModelAndDataClassAllowed } from './policy.ts'
import {
  SdeError,
  type AdapterBatchResult,
  type AdapterContext,
  type AdapterCostRates,
  type DecisionAdapter,
  type DecisionQuestion,
  type SdeErrorCode,
  type TokenRates,
} from './types.ts'

export const NON_FAILOVER_CODES: ReadonlySet<SdeErrorCode> = new Set([
  'INVALID_INPUT',
  'INVALID_URL',
  'NOT_CONFIGURED',
  'BUDGET_EXCEEDED',
  'COST_UNKNOWN',
  'MODEL_FORBIDDEN',
  'DATA_CLASS_FORBIDDEN',
])

export interface FailoverDecisionAdapterOptions {
  readonly adapters: readonly DecisionAdapter[]
  /** Nombre d'échecs consécutifs avant mise en cooldown ; défaut 3. */
  readonly circuitBreakerThreshold?: number
  /** Durée de cooldown en ms ; défaut 30 000. */
  readonly circuitBreakerCooldownMs?: number
  /** Horloge injectable (tests) ; défaut Date.now. */
  readonly now?: () => number
}

interface MemberState {
  failures: number
  cooldownUntil: number
}

function parseRates(raw: unknown): TokenRates | null {
  if (!isRecord(raw)) return null
  const keys: ReadonlyArray<keyof TokenRates> = ['cacheHitInput', 'cacheMissInput', 'output']
  for (const key of keys) {
    const value = raw[key]
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return null
  }
  return {
    cacheHitInput: raw.cacheHitInput as number,
    cacheMissInput: raw.cacheMissInput as number,
    output: raw.output as number,
  }
}

function readCostRates(adapter: DecisionAdapter): AdapterCostRates | null {
  const raw = (adapter as { readonly costRates?: unknown }).costRates
  if (!isRecord(raw)) return null
  const offPeak = parseRates(raw.offPeak)
  const peak = parseRates(raw.peak)
  if (offPeak === null || peak === null) return null
  return { offPeak, peak }
}

function maxRate(left: TokenRates, right: TokenRates): TokenRates {
  return {
    cacheHitInput: Math.max(left.cacheHitInput, right.cacheHitInput),
    cacheMissInput: Math.max(left.cacheMissInput, right.cacheMissInput),
    output: Math.max(left.output, right.output),
  }
}

export class FailoverDecisionAdapter implements DecisionAdapter {
  readonly rubricHash: string
  readonly cacheScope: string
  /** Multi-adaptateurs : cache désactivé par défaut tant que le modèle réel n'est pas isolé. */
  readonly cacheIsolated = false
  readonly costRates: AdapterCostRates | undefined
  readonly hasUnknownMemberRates: boolean
  readonly maxSinglePassConfidence: number | undefined
  /** Nombre de fois où un membre secondaire a servi la requête. */
  failoverCount = 0
  /** Index du dernier adaptateur ayant répondu avec succès. */
  lastUsedIndex = 0

  private readonly adapters: readonly DecisionAdapter[]
  private readonly states: MemberState[]
  private readonly threshold: number
  private readonly cooldownMs: number
  private readonly now: () => number

  constructor(options: FailoverDecisionAdapterOptions) {
    if (!isRecord(options)) throw new SdeError('INVALID_INPUT')
    if (
      !Array.isArray(options.adapters) ||
      options.adapters.length === 0 ||
      options.adapters.some((adapter) => !isRecord(adapter) || typeof adapter.decide !== 'function')
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    const threshold = options.circuitBreakerThreshold ?? 3
    if (!Number.isInteger(threshold) || threshold < 1) throw new SdeError('INVALID_INPUT')
    const cooldownMs = options.circuitBreakerCooldownMs ?? 30_000
    if (typeof cooldownMs !== 'number' || !Number.isFinite(cooldownMs) || cooldownMs < 0) {
      throw new SdeError('INVALID_INPUT')
    }
    if (options.now !== undefined && typeof options.now !== 'function') {
      throw new SdeError('INVALID_INPUT')
    }
    this.adapters = [...options.adapters]
    this.threshold = threshold
    this.cooldownMs = cooldownMs
    this.now = options.now ?? (() => Date.now())
    this.states = this.adapters.map(() => ({ failures: 0, cooldownUntil: 0 }))

    const rubricParts: string[] = []
    const scopeParts: string[] = []
    let offPeak: TokenRates | undefined
    let peak: TokenRates | undefined
    let strictestCap: number | undefined
    let unknownMemberRates = false
    this.adapters.forEach((adapter, index) => {
      const rubric = (adapter as { readonly rubricHash?: unknown }).rubricHash
      const scope = (adapter as { readonly cacheScope?: unknown }).cacheScope
      rubricParts.push(`${index}:${typeof rubric === 'string' ? rubric : 'none'}`)
      scopeParts.push(`${index}:${typeof scope === 'string' ? scope : 'none'}`)
      const rates = readCostRates(adapter)
      if (rates !== null) {
        offPeak = offPeak === undefined ? rates.offPeak : maxRate(offPeak, rates.offPeak)
        peak = peak === undefined ? rates.peak : maxRate(peak, rates.peak)
      } else {
        unknownMemberRates = true
      }
      const cap = (adapter as { readonly maxSinglePassConfidence?: unknown }).maxSinglePassConfidence
      if (cap !== undefined) {
        if (typeof cap !== 'number' || !Number.isFinite(cap) || cap <= 0 || cap > 0.90) {
          throw new SdeError('INVALID_INPUT')
        }
        strictestCap = strictestCap === undefined ? cap : Math.min(strictestCap, cap)
      }
    })
    this.rubricHash = hash128Hex(`failover\n${rubricParts.join('\n')}`)
    this.cacheScope = hash128Hex(`failover\n${scopeParts.join('\n')}`)
    this.hasUnknownMemberRates = unknownMemberRates
    this.costRates = offPeak !== undefined && peak !== undefined
      ? Object.freeze({ offPeak, peak })
      : undefined
    this.maxSinglePassConfidence = strictestCap
  }

  async decide(
    questions: readonly DecisionQuestion[],
    context: AdapterContext,
  ): Promise<AdapterBatchResult> {
    const nowMs = this.now()
    const candidates: number[] = []
    for (let index = 0; index < this.adapters.length; index += 1) {
      if (nowMs >= this.states[index].cooldownUntil) candidates.push(index)
    }
    // Si tous les membres sont en cooldown, retente le primaire en dernier recours.
    const order = candidates.length > 0 ? candidates : [0]
    let lastError: SdeError | undefined
    for (const index of order) {
      const adapter = this.adapters[index]
      const rawModel = (adapter as { readonly model?: unknown }).model
      const modelId = typeof rawModel === 'string' ? rawModel : undefined
      // Contrôle d'autorisation (modèle, classe de donnée) avant CHAQUE tentative/bascule.
      assertModelAndDataClassAllowed(context.trust, modelId, context.dataClass)
      try {
        const result = await adapter.decide(questions, context)
        this.states[index].failures = 0
        this.states[index].cooldownUntil = 0
        this.lastUsedIndex = index
        if (index > 0) this.failoverCount += 1
        const resolvedModel = result.modelUsed ?? modelId
        if (index > 0 || (resolvedModel !== undefined && result.modelUsed === undefined)) {
          return {
            ...result,
            ...(resolvedModel !== undefined ? { modelUsed: resolvedModel } : {}),
            ...(index > 0 ? { servedByFallback: true } : {}),
          }
        }
        return result
      } catch (error) {
        if (error instanceof SdeError && NON_FAILOVER_CODES.has(error.code)) throw error
        this.recordFailure(index, nowMs)
        lastError = error instanceof SdeError ? error : new SdeError('UPSTREAM_FAILED')
      }
    }
    throw lastError ?? new SdeError('UPSTREAM_FAILED')
  }

  private recordFailure(index: number, nowMs: number): void {
    const state = this.states[index]
    state.failures += 1
    if (state.failures >= this.threshold) {
      state.cooldownUntil = nowMs + this.cooldownMs
    }
  }
}
