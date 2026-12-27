import { estimateWorstCaseAttemptUsd } from '../src/budget.ts'
/**
 * SDE v1.1 — coupe-circuit budget dur du mode --live et analyse des options CLI.
 * Aucun appel réseau ici. Le budget réserve toujours le pire cas au tarif peak
 * avant chaque requête, puis remplace la réservation par le coût réel peak.
 */

import {
  DEEPSEEK_FLASH_RATES_PEAK,
  PROVIDER_CONSERVATIVE_PEAK_RATES,
  type TokenRates,
} from '../src/types.ts'

export type LiveSuite = 'accounting' | 'generic' | 'all'
export type LiveProvider = 'deepseek' | 'kimi' | 'openai' | 'anthropic'

export const LIVE_PROVIDER_ENV: Readonly<Record<LiveProvider, string>> = Object.freeze({
  deepseek: 'DEEPSEEK_API_KEY',
  kimi: 'MOONSHOT_API_KEY',
  openai: 'OPENAI_API_KEY',
  anthropic: 'ANTHROPIC_API_KEY',
})

export function apiKeyEnvForProvider(provider: LiveProvider): string {
  return LIVE_PROVIDER_ENV[provider]
}

/**
 * Table de tarifs peak conservateurs par fournisseur (USD / million de tokens)
 * pour le plafond dur --max-usd. Ce sont des plafonds de sécurité majorés
 * (Anthropic/OpenAI/Kimi), pas des factures contractuelles : à valider contre
 * les grilles tarifaires réelles avant tout --live. DeepSeek reste inchangé.
 */
export const PROVIDER_PEAK_RATES: Readonly<Record<LiveProvider, TokenRates>> = Object.freeze({
  deepseek: DEEPSEEK_FLASH_RATES_PEAK,
  kimi: PROVIDER_CONSERVATIVE_PEAK_RATES.kimi,
  openai: PROVIDER_CONSERVATIVE_PEAK_RATES.openai,
  anthropic: PROVIDER_CONSERVATIVE_PEAK_RATES.anthropic,
})

export function getProviderPeakRates(provider: LiveProvider): TokenRates {
  if (provider !== 'deepseek' && provider !== 'kimi' && provider !== 'openai' && provider !== 'anthropic') {
    throw new RangeError('Fournisseur live inconnu pour la tarification.')
  }
  return PROVIDER_PEAK_RATES[provider]
}

export interface LiveCliOptions {
  readonly live: boolean
  readonly suite: LiveSuite
  readonly maxUsd: number
  readonly provider: LiveProvider
  /** Drapeau --batch : 'multi' (un appel pour k questions) si vrai. */
  readonly batch?: boolean
}

export interface ParsedUsage {
  readonly promptTokens: number
  readonly completionTokens: number
  readonly cacheHitTokens: number
  readonly cacheMissTokens: number
}

export class BudgetExceededError extends Error {
  readonly spentUsd: number
  readonly maxUsd: number
  readonly worstCaseUsd: number

  constructor(spentUsd: number, maxUsd: number, worstCaseUsd: number) {
    super('Budget live atteint : appel suivant refusé avant envoi.')
    this.name = 'BudgetExceededError'
    this.spentUsd = spentUsd
    this.maxUsd = maxUsd
    this.worstCaseUsd = worstCaseUsd
  }
}

function parseNumber(value: string | undefined, flag: string): number {
  if (value === undefined || value.trim() === '') throw new RangeError(`${flag} attend une valeur numérique.`)
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) throw new RangeError(`${flag} invalide.`)
  return parsed
}

/**
 * Analyse `--live`, `--provider=<deepseek|kimi|openai|anthropic>`,
 * `--suite=<accounting|generic|all>`, `--max-usd=<0.10>` et `--batch`.
 */
export function parseCliArgs(argv: readonly string[]): LiveCliOptions {
  let live = false
  let suite: LiveSuite = 'all'
  let maxUsd = 0.10
  let provider: LiveProvider = 'deepseek'
  let batch = false
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]
    if (arg === '--live') {
      live = true
      continue
    }
    if (arg === '--batch') {
      batch = true
      continue
    }
    if (arg === '--provider' || arg.startsWith('--provider=')) {
      const raw = arg === '--provider' ? argv[++index] : arg.slice('--provider='.length)
      if (raw !== 'deepseek' && raw !== 'kimi' && raw !== 'openai' && raw !== 'anthropic') {
        throw new RangeError('--provider doit valoir deepseek, kimi, openai ou anthropic.')
      }
      provider = raw
      continue
    }
    if (arg === '--suite' || arg.startsWith('--suite=')) {
      const raw = arg === '--suite' ? argv[++index] : arg.slice('--suite='.length)
      if (raw !== 'accounting' && raw !== 'generic' && raw !== 'all') {
        throw new RangeError('--suite doit valoir accounting, generic ou all.')
      }
      suite = raw
      continue
    }
    if (arg === '--max-usd' || arg.startsWith('--max-usd=')) {
      const raw = arg === '--max-usd' ? argv[++index] : arg.slice('--max-usd='.length)
      const parsed = parseNumber(raw, '--max-usd')
      if (parsed <= 0 || parsed > 10) throw new RangeError('--max-usd doit être dans (0, 10].')
      maxUsd = parsed
      continue
    }
    throw new RangeError(`Option inconnue : ${arg}`)
  }
  return { live, suite, maxUsd, provider, batch }
}

export interface BudgetGuardOptions {
  readonly maxUsd: number
  /** Marge de sécurité pour les tokens de template de chat non visibles dans le corps. */
  readonly safetyTokens?: number
  readonly peakRates?: TokenRates
}

interface Reservation {
  readonly worstCaseUsd: number
}

/** Compteur de budget à réservation pessimiste ; ne connaît aucun secret. */
export class LiveBudgetGuard {
  readonly maxUsd: number
  spentUsd = 0
  reservedUsd = 0
  requestsSettled = 0
  /** Passe à true dès qu'une réservation est refusée ; lisible même si l'erreur est enveloppée. */
  exceeded = false
  private readonly safetyTokens: number
  private readonly rates: TokenRates

  constructor(options: BudgetGuardOptions) {
    if (typeof options.maxUsd !== 'number' || !Number.isFinite(options.maxUsd) || options.maxUsd <= 0) {
      throw new RangeError('Budget invalide.')
    }
    const safetyTokens = options.safetyTokens ?? 2_048
    if (!Number.isInteger(safetyTokens) || safetyTokens < 0) throw new RangeError('safetyTokens invalide.')
    this.maxUsd = options.maxUsd
    this.safetyTokens = safetyTokens
    this.rates = options.peakRates ?? DEEPSEEK_FLASH_RATES_PEAK
  }

  /** Réserve le pire coût peak de la requête, ou refuse AVANT tout envoi. */
  reserveRequest(body: Record<string, unknown>): Reservation {
    const worstCaseUsd = estimateWorstCaseAttemptUsd(body, this.rates, this.safetyTokens)
    if (worstCaseUsd === null) throw new RangeError('Limite de sortie absente ou invalide.')
    if (this.spentUsd + this.reservedUsd + worstCaseUsd > this.maxUsd + 1e-12) {
      this.exceeded = true
      throw new BudgetExceededError(this.spentUsd, this.maxUsd, worstCaseUsd)
    }
    this.reservedUsd += worstCaseUsd
    return { worstCaseUsd }
  }

  /** Annulation exclusivement avant envoi. */
  release(reservation: Reservation): void {
    this.reservedUsd = Math.max(0, this.reservedUsd - reservation.worstCaseUsd)
  }

  /** Remplace la réservation par le coût réel peak ; sans usage connu, facture le pire cas. */
  settle(reservation: Reservation, usage?: ParsedUsage): void {
    this.reservedUsd = Math.max(0, this.reservedUsd - reservation.worstCaseUsd)
    let actual = reservation.worstCaseUsd
    if (usage !== undefined) {
      actual = (
        usage.cacheHitTokens * this.rates.cacheHitInput +
        usage.cacheMissTokens * this.rates.cacheMissInput +
        usage.completionTokens * this.rates.output
      ) / 1_000_000
    }
    this.spentUsd += actual
    this.requestsSettled += 1
  }
}

export function parseUsagePayload(payload: unknown): ParsedUsage | undefined {
  if (typeof payload !== 'object' || payload === null) return undefined
  const raw = (payload as { usage?: unknown }).usage
  if (typeof raw !== 'object' || raw === null) return undefined
  const record = raw as Record<string, unknown>
  const numberOrNull = (value: unknown): number | null =>
    typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
  const optionalOrUndefined = (value: unknown): number | null | undefined => {
    if (value === undefined) return undefined
    return numberOrNull(value)
  }
  // Format OpenAI / DeepSeek : prompt_tokens + completion_tokens.
  if (record.prompt_tokens !== undefined || record.completion_tokens !== undefined) {
    // Un usage incomplet (ex. `usage: {}`) ne doit jamais être facturé 0 : on retombe sur la réservation pessimiste.
    const promptTokens = numberOrNull(record.prompt_tokens)
    const completionTokens = numberOrNull(record.completion_tokens)
    if (promptTokens === null || completionTokens === null) return undefined
    let cacheHitTokens = 0
    if (record.prompt_cache_hit_tokens !== undefined) {
      const direct = numberOrNull(record.prompt_cache_hit_tokens)
      if (direct === null) return undefined
      cacheHitTokens = direct
    } else if (record.prompt_tokens_details !== undefined) {
      // Format OpenAI : prompt_tokens_details.cached_tokens ; invalide => pire cas.
      const details = record.prompt_tokens_details
      if (typeof details !== 'object' || details === null || Array.isArray(details)) return undefined
      const cachedRaw = (details as Record<string, unknown>).cached_tokens
      if (cachedRaw !== undefined) {
        const cached = numberOrNull(cachedRaw)
        if (cached === null) return undefined
        cacheHitTokens = cached
      }
    }
    if (cacheHitTokens > promptTokens) return undefined
    const cacheMissTokens = promptTokens - cacheHitTokens
    if (record.prompt_cache_miss_tokens !== undefined &&
        numberOrNull(record.prompt_cache_miss_tokens) !== cacheMissTokens) return undefined
    return { promptTokens, completionTokens, cacheHitTokens, cacheMissTokens }
  }
  // Format Anthropic natif : input_tokens + output_tokens + cache_read/cache_creation.
  if (record.input_tokens !== undefined || record.output_tokens !== undefined) {
    const inputTokens = numberOrNull(record.input_tokens)
    const outputTokens = numberOrNull(record.output_tokens)
    if (inputTokens === null || outputTokens === null) return undefined
    const cacheReadRaw = optionalOrUndefined(record.cache_read_input_tokens)
    const cacheCreationRaw = optionalOrUndefined(record.cache_creation_input_tokens)
    // Valeur présente mais invalide : jamais 0 silencieux, on retombe sur le pire cas.
    if (cacheReadRaw === null || cacheCreationRaw === null) return undefined
    const cacheRead = cacheReadRaw ?? 0
    const cacheCreation = cacheCreationRaw ?? 0
    const cacheMissTokens = inputTokens + cacheCreation
    return {
      promptTokens: cacheMissTokens + cacheRead,
      completionTokens: outputTokens,
      cacheHitTokens: cacheRead,
      cacheMissTokens,
    }
  }
  return undefined
}
