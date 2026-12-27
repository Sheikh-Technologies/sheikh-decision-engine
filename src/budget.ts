/**
 * SDE v1.4 — garde-fou budgétaire pessimiste commun par demande.
 * Web Standards uniquement : aucun import de module Node natif.
 *
 * Invariants :
 * - Toute tentative sortante (primaire, retry, repli, concurrence) réserve son
 *   pire coût avant l'appel réseau, de manière synchrone (pas de double dépense
 *   en Promise.all).
 * - Lit `max_completion_tokens ?? max_tokens` dans le corps sortant.
 * - Tarif inconnu sous plafond => COST_UNKNOWN avant tout envoi (0 appel).
 * - Plafond dépassé => BUDGET_EXCEEDED avant tout envoi (0 appel).
 * - Réponse perdue, timeout, erreur réseau ou usage absent après départ => la
 *   réservation reste consommée (jamais libérée à 0).
 */

import {
  SdeError,
  type CostStatus,
  type RequestBudgetGuard,
  type RequestBudgetReservation,
  type RequestBudgetSnapshot,
  type TokenRates,
} from './types.ts'

const BUDGET_EPSILON = 1e-12
const DEFAULT_SAFETY_TOKENS = 2_048

export interface PessimisticBudgetGuardOptions {
  /** Plafond ferme en USD pour toute la demande (retries et replis inclus). */
  readonly maxUsd: number
  /** Marge de tokens ajoutée au nombre d'octets UTF-8 estimé du corps. */
  readonly safetyTokens?: number
}

export interface BudgetUsageLike {
  readonly promptTokens: number
  readonly completionTokens: number
  readonly cacheHitTokens: number
  readonly cacheMissTokens: number
}

export function extractMaxOutputTokens(body: Record<string, unknown>): number | null {
  const raw = body.max_completion_tokens !== undefined ? body.max_completion_tokens : body.max_tokens
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0 || !Number.isInteger(raw)) {
    return null
  }
  return raw
}

export function estimateWorstCaseAttemptUsd(
  body: Record<string, unknown>,
  rates: TokenRates,
  safetyTokens: number = DEFAULT_SAFETY_TOKENS,
): number | null {
  const maxOutput = extractMaxOutputTokens(body)
  if (maxOutput === null) return null
  const bytes = new TextEncoder().encode(JSON.stringify(body)).byteLength
  // Borne supérieure prudente : 1 octet UTF-8 <= 1 token + marge de template.
  return (
    (bytes + safetyTokens) * rates.cacheMissInput +
    maxOutput * rates.output
  ) / 1_000_000
}

export function computeActualAttemptUsd(
  usage: BudgetUsageLike,
  rates: TokenRates,
): number {
  return (
    usage.cacheHitTokens * rates.cacheHitInput +
    usage.cacheMissTokens * rates.cacheMissInput +
    usage.completionTokens * rates.output
  ) / 1_000_000
}

export class PessimisticBudgetGuard implements RequestBudgetGuard {
  readonly maxUsd: number
  readonly safetyTokens: number
  spentUsd = 0
  reservedUsd = 0
  attempts = 0
  lostAttempts = 0
  unknownCostSeen = false
  exceeded = false

  constructor(options: PessimisticBudgetGuardOptions) {
    if (
      !options ||
      typeof options.maxUsd !== 'number' ||
      !Number.isFinite(options.maxUsd) ||
      options.maxUsd <= 0
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    const safetyTokens = options.safetyTokens ?? DEFAULT_SAFETY_TOKENS
    if (!Number.isInteger(safetyTokens) || safetyTokens < 0) {
      throw new SdeError('INVALID_INPUT')
    }
    this.maxUsd = options.maxUsd
    this.safetyTokens = safetyTokens
  }

  reserve(body: Record<string, unknown>, rates: TokenRates | undefined): RequestBudgetReservation {
    if (rates === undefined) {
      this.unknownCostSeen = true
      throw new SdeError('COST_UNKNOWN')
    }
    const worstCaseUsd = estimateWorstCaseAttemptUsd(body, rates, this.safetyTokens)
    if (worstCaseUsd === null) {
      this.unknownCostSeen = true
      throw new SdeError('COST_UNKNOWN')
    }
    if (this.spentUsd + this.reservedUsd + worstCaseUsd > this.maxUsd + BUDGET_EPSILON) {
      this.exceeded = true
      throw new SdeError('BUDGET_EXCEEDED')
    }
    // Incrément synchrone avant tout await : sûr sous concurrence Promise.all.
    this.reservedUsd += worstCaseUsd
    this.attempts += 1
    let closed = false
    const reservation: RequestBudgetReservation = {
      worstCaseUsd,
      settle: (usage?: BudgetUsageLike) => {
        if (closed) return
        closed = true
        if (usage === undefined) {
          // Usage absent/illisible : la réservation pessimiste reste bloquée.
          this.lostAttempts += 1
          return
        }
        const actual = computeActualAttemptUsd(usage, rates)
        if (!Number.isFinite(actual) || actual < 0) {
          this.lostAttempts += 1
          return
        }
        this.reservedUsd = Math.max(0, this.reservedUsd - worstCaseUsd)
        this.spentUsd += actual
      },
      keepReserved: () => {
        if (closed) return
        closed = true
        // Réponse perdue, timeout ou erreur réseau : jamais de libération à 0.
        this.lostAttempts += 1
      },
    }
    return reservation
  }

  snapshot(): RequestBudgetSnapshot {
    const remainingUsd = Math.max(0, this.maxUsd - this.spentUsd - this.reservedUsd)
    let costStatus: CostStatus
    if (this.unknownCostSeen) costStatus = 'unknown'
    else if (this.reservedUsd > BUDGET_EPSILON || this.lostAttempts > 0) costStatus = 'reserved'
    else if (this.attempts === 0) costStatus = 'zero_local'
    else costStatus = 'known'
    return {
      maxUsd: this.maxUsd,
      spentUsd: this.spentUsd,
      reservedUsd: this.reservedUsd,
      remainingUsd,
      attempts: this.attempts,
      lostAttempts: this.lostAttempts,
      costStatus,
    }
  }
}

export function formatFrenchCostLabel(
  costStatus: CostStatus,
  costUsd: number | null,
  reservedUsd: number,
): string {
  if (costStatus === 'zero_local') return '0 USD (règle locale, aucun appel modèle)'
  if (costStatus === 'unknown') return 'Coût inconnu (tarif du modèle non vérifié)'
  if (costStatus === 'reserved') {
    const total = (costUsd ?? 0)
    return `Coût réservé : ${reservedUsd.toFixed(6)} USD bloqués (cumul plafonné ${total.toFixed(6)} USD, réponse perdue ou usage manquant)`
  }
  return `Coût connu : ${(costUsd ?? 0).toFixed(6)} USD`
}
