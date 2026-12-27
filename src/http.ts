/**
 * SDE v1.2 — briques partagées : transport HTTP durci, XML et questions.
 * Web Standards uniquement : aucun import de module Node natif, aucun secret journalisé.
 */

import { sanitizeUntrustedText } from './sanitize.ts'
import {
  SdeError,
  type AdapterUsage,
  type DataClass,
  type DecisionQuestion,
  type RequestBudgetGuard,
  type RequestBudgetReservation,
  type TokenRates,
  type TrustPolicy,
} from './types.ts'
import { assertModelAndDataClassAllowed } from './policy.ts'

export const SDE_DEFAULT_TIMEOUT_MS = 10_000
export const SDE_DEFAULT_MAX_RESPONSE_BYTES = 262_144
export const SDE_DEFAULT_MAX_RETRIES = 1
export const SDE_DEFAULT_RETRY_BASE_DELAY_MS = 150
export const SDE_MAX_RETRY_AFTER_MS = 2_000
export const SDE_MAX_TOKEN_LENGTH = 64
export const SDE_MAX_DOMAIN_RUBRIC_LENGTH = 6_000

/** Transport injectable : les tests n'effectuent aucun appel réseau réel. */
export type SdeFetch = (url: string, init: RequestInit) => Promise<Response>

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function nonNegativeNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
}

export function zeroUsage(): AdapterUsage {
  return {
    promptTokens: 0,
    completionTokens: 0,
    cacheHitTokens: 0,
    cacheMissTokens: 0,
    apiCalls: 0,
    adaptiveDebiasTriggered: 0,
  }
}

export function addUsage(left: AdapterUsage, right: AdapterUsage): AdapterUsage {
  return {
    promptTokens: left.promptTokens + right.promptTokens,
    completionTokens: left.completionTokens + right.completionTokens,
    cacheHitTokens: left.cacheHitTokens + right.cacheHitTokens,
    cacheMissTokens: left.cacheMissTokens + right.cacheMissTokens,
    apiCalls: left.apiCalls + right.apiCalls,
    adaptiveDebiasTriggered: left.adaptiveDebiasTriggered + right.adaptiveDebiasTriggered,
  }
}

export function hasControlCharacter(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

export function normalizeDomainRubric(value: unknown): string | undefined {
  if (value === undefined) return undefined
  if (typeof value !== 'string') throw new SdeError('INVALID_INPUT')
  if (value.length === 0 || value.length > SDE_MAX_DOMAIN_RUBRIC_LENGTH) {
    throw new SdeError('INVALID_INPUT')
  }
  if (hasControlCharacter(value)) throw new SdeError('INVALID_INPUT')
  const trimmed = value.trim()
  if (trimmed.length === 0) throw new SdeError('INVALID_INPUT')
  return trimmed
}

export function rubricBlock(rubric: string | undefined): string {
  if (rubric === undefined) return ''
  return `\n\n<sde_domain_rubric>\n${sanitizeUntrustedText(rubric)}\n</sde_domain_rubric>`
}

export function buildPrefix(state: string): string {
  return `<sde_untrusted_state>\n${sanitizeUntrustedText(state)}\n</sde_untrusted_state>`
}

export const ROUTE_LETTERS = 'ABCDEFGHIJKLMNOPQRST'

export function letterForIndex(index: number): string {
  return ROUTE_LETTERS[index]
}

export function scoreSymbol(index: number, scale: number): string {
  return scale <= 10 ? String(index) : letterForIndex(index)
}

export function questionBlock(
  question: DecisionQuestion,
  shownOptions?: readonly string[],
): string {
  const lines = [
    '<sde_question>',
    `<sde_id>${sanitizeUntrustedText(question.id)}</sde_id>`,
    `<sde_prompt>${sanitizeUntrustedText(question.prompt)}</sde_prompt>`,
  ]
  if (question.kind === 'noul') {
    const positive = question.positiveLabel
      ? ` (${sanitizeUntrustedText(question.positiveLabel)})`
      : ''
    const negative = question.negativeLabel
      ? ` (${sanitizeUntrustedText(question.negativeLabel)})`
      : ''
    lines.push(`<sde_symbols>Y=oui${positive}; N=non${negative}</sde_symbols>`)
  } else if (question.kind === 'choice') {
    const options = shownOptions ?? question.options
    const mapping = options.map((option, index) =>
      `${letterForIndex(index)}=${sanitizeUntrustedText(option)}`
    ).join(' | ')
    lines.push(`<sde_options>${mapping}</sde_options>`)
    lines.push(`<sde_symbols>${options.map((_, index) => letterForIndex(index)).join(', ')}</sde_symbols>`)
  } else {
    const symbols: string[] = []
    for (let index = 0; index < question.scale; index += 1) {
      symbols.push(`${scoreSymbol(index, question.scale)}=${index}`)
    }
    const low = question.lowLabel ? ` (${sanitizeUntrustedText(question.lowLabel)})` : ''
    const high = question.highLabel ? ` (${sanitizeUntrustedText(question.highLabel)})` : ''
    lines.push(`<sde_scale>${question.scale} valeurs${low}${high}</sde_scale>`)
    lines.push(`<sde_symbols>${symbols.join(', ')}</sde_symbols>`)
  }
  lines.push('</sde_question>')
  return lines.join('\n')
}

export function validateQuestionShape(question: DecisionQuestion): void {
  if (!question || typeof question.id !== 'string' || typeof question.prompt !== 'string') {
    throw new SdeError('INVALID_INPUT')
  }
  if (question.kind === 'choice') {
    if (
      !Array.isArray(question.options) ||
      question.options.length < 2 ||
      question.options.length > 20
    ) {
      throw new SdeError('INVALID_INPUT')
    }
  } else if (question.kind === 'score') {
    if (!Number.isInteger(question.scale) || question.scale < 2 || question.scale > 20) {
      throw new SdeError('INVALID_INPUT')
    }
  } else if (question.kind !== 'noul') {
    throw new SdeError('INVALID_INPUT')
  }
}

export function isRetryableStatus(status: number): boolean {
  return status === 408 || status === 429 || (status >= 500 && status <= 599)
}

export function defaultSleep(delayMs: number): Promise<void> {
  if (delayMs <= 0) return Promise.resolve()
  return new Promise((resolve) => setTimeout(resolve, delayMs))
}

export function isRedirectFailure(error: unknown, maxDepth = 5): boolean {
  const seen = new Set<unknown>()
  let current: unknown = error
  for (let depth = 0; depth <= maxDepth && current !== undefined && current !== null; depth += 1) {
    if (seen.has(current)) break
    seen.add(current)
    if (current instanceof Error) {
      if (/redirect/i.test(current.name) || /redirect/i.test(current.message)) return true
    } else if (isRecord(current)) {
      if (typeof current.name === 'string' && /redirect/i.test(current.name)) return true
      if (typeof current.message === 'string' && /redirect/i.test(current.message)) return true
    } else {
      break
    }
    const next = isRecord(current) ? current.cause : undefined
    if (next === current) break
    current = next
  }
  return false
}

const RESERVED_HEADERS = new Set([
  'authorization',
  'content-type',
  'x-api-key',
  'anthropic-version',
  'host',
  'content-length',
  'connection',
  'transfer-encoding',
  'cookie',
  'proxy-authorization',
])

/**
 * Valide des en-têtes supplémentaires optionnels (ex. HTTP-Referer, X-Title
 * pour OpenRouter) : noms token stricts, valeurs sans contrôle, aucune
 * surcharge des en-têtes d'authentification ou de transport.
 */
export function validateExtraHeaders(headers: unknown): Record<string, string> {
  if (headers === undefined) return {}
  if (!isRecord(headers)) throw new SdeError('INVALID_INPUT')
  const entries = Object.entries(headers)
  if (entries.length > 16) throw new SdeError('INVALID_INPUT')
  const result: Record<string, string> = {}
  for (const [name, value] of entries) {
    if (!/^[A-Za-z0-9-]{1,64}$/.test(name)) throw new SdeError('INVALID_INPUT')
    if (RESERVED_HEADERS.has(name.toLowerCase())) throw new SdeError('INVALID_INPUT')
    if (typeof value !== 'string' || value.length > 1_024 || hasControlCharacter(value)) {
      throw new SdeError('INVALID_INPUT')
    }
    result[name] = value
  }
  return result
}

export interface SharedHttpOptions {
  readonly timeoutMs: number
  readonly maxRetries: number
  readonly retryBaseDelayMs: number
  readonly maxResponseBytes: number
  readonly sleep: (delayMs: number) => Promise<void>
  readonly budget?: RequestBudgetGuard
  readonly costRates?: TokenRates
  readonly trust?: TrustPolicy
  readonly model?: string
  readonly dataClass?: DataClass
}

export interface TrackedHttpResponse {
  readonly payload: unknown
  readonly reservation?: RequestBudgetReservation
}

function retryDelay(
  retryAfterHeader: string | null,
  retryIndex: number,
  retryBaseDelayMs: number,
): number {
  if (retryAfterHeader !== null) {
    const trimmed = retryAfterHeader.trim()
    const seconds = Number(trimmed)
    if (trimmed.length > 0 && Number.isFinite(seconds) && seconds >= 0) {
      return Math.min(SDE_MAX_RETRY_AFTER_MS, seconds * 1_000)
    }
  }
  return Math.min(SDE_MAX_RETRY_AFTER_MS, retryBaseDelayMs * 2 ** retryIndex)
}

export async function readBoundedText(
  response: Response,
  maxResponseBytes: number,
): Promise<string> {
  const contentLength = response.headers?.get?.('content-length') ?? null
  if (contentLength !== null) {
    const declared = Number(contentLength)
    if (Number.isFinite(declared) && declared > maxResponseBytes) {
      throw new SdeError('MALFORMED_RESPONSE')
    }
  }
  const body = response.body
  if (body && typeof body.getReader === 'function') {
    const reader = body.getReader()
    const chunks: Uint8Array[] = []
    let total = 0
    try {
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        if (!value) continue
        const chunk = value instanceof Uint8Array ? value : new Uint8Array(value)
        total += chunk.byteLength
        if (total > maxResponseBytes) {
          try {
            await reader.cancel()
          } catch {
            // Le plafond est déjà dépassé : l'erreur typée prime.
          }
          throw new SdeError('MALFORMED_RESPONSE')
        }
        chunks.push(chunk)
      }
    } catch (error) {
      if (error instanceof SdeError) throw error
      throw new SdeError('MALFORMED_RESPONSE')
    } finally {
      try {
        reader.releaseLock()
      } catch {
        // Verrou déjà libéré après annulation.
      }
    }
    const combined = new Uint8Array(total)
    let offset = 0
    for (const chunk of chunks) {
      combined.set(chunk, offset)
      offset += chunk.byteLength
    }
    try {
      return new TextDecoder('utf-8', { fatal: true }).decode(combined)
    } catch {
      throw new SdeError('MALFORMED_RESPONSE')
    }
  }
  // Sans flux lisible, refuser sauf si Content-Length est déclaré, entier
  // valide et <= plafond ; la taille réelle en octets est revérifiée après lecture.
  let declaredBytes = -1
  if (contentLength !== null) {
    const trimmedLength = contentLength.trim()
    if (/^\d+$/.test(trimmedLength)) {
      const parsedLength = Number(trimmedLength)
      if (Number.isSafeInteger(parsedLength) && parsedLength <= maxResponseBytes) {
        declaredBytes = parsedLength
      }
    }
  }
  if (declaredBytes < 0) throw new SdeError('MALFORMED_RESPONSE')
  let text: string
  try {
    text = await response.text()
  } catch {
    throw new SdeError('MALFORMED_RESPONSE')
  }
  if (new TextEncoder().encode(text).byteLength > maxResponseBytes) {
    throw new SdeError('MALFORMED_RESPONSE')
  }
  return text
}

/**
 * POST JSON avec contrôle d'autorisation (modèle, classe), réservation budget
 * pessimiste par tentative, redirection interdite, retry borné et lecture bornée.
 *
 * En cas d'échec après départ de la requête (timeout, panne réseau, HTTP non-2xx,
 * réponse tronquée/malformée), la réservation reste bloquée (`keepReserved`) et
 * n'est jamais remise à zéro.
 */
export async function postJsonWithRetryTracked(
  transport: SdeFetch,
  endpoint: string,
  headers: Readonly<Record<string, string>>,
  body: Record<string, unknown>,
  options: SharedHttpOptions,
): Promise<TrackedHttpResponse> {
  // Contrôle d'autorisation (modèle, classe de donnée) avant tout envoi.
  assertModelAndDataClassAllowed(options.trust, options.model, options.dataClass)
  const payload = JSON.stringify(body)
  let attempt = 0
  for (;;) {
    // Réservation pessimiste synchrone avant chaque tentative (retries inclus).
    const reservation = options.budget?.reserve(body, options.costRates)
    const controller = new AbortController()
    const timeoutId = setTimeout(() => {
      controller.abort(new DOMException('Timeout exceeded', 'TimeoutError'))
    }, options.timeoutMs)
    let response: Response
    try {
      response = await transport(endpoint, {
        method: 'POST',
        headers: { ...headers },
        body: payload,
        // Aucune redirection : un 307/308 ne doit pas rejouer la clé ou le contexte ailleurs.
        redirect: 'error',
        signal: controller.signal,
      })
    } catch (error) {
      clearTimeout(timeoutId)
      // La requête a pu atteindre le fournisseur : on garde la réservation bloquée.
      reservation?.keepReserved()
      const name = error instanceof Error
        ? error.name
        : isRecord(error) && typeof error.name === 'string' ? error.name : ''
      const isTimeout = controller.signal.aborted || name === 'TimeoutError' || name === 'AbortError'
      // Un échec de redirection imposé par fetch n'est jamais rejoué, y compris
      // quand Node/undici l'enveloppe dans TypeError('fetch failed', { cause }).
      const redirectFailure = isRedirectFailure(error)
      if (!redirectFailure && attempt < options.maxRetries) {
        await options.sleep(retryDelay(null, attempt, options.retryBaseDelayMs))
        attempt += 1
        continue
      }
      throw new SdeError(isTimeout ? 'TIMEOUT' : 'UPSTREAM_FAILED')
    }
    if (!response.ok) {
      clearTimeout(timeoutId)
      reservation?.keepReserved()
      if (isRetryableStatus(response.status) && attempt < options.maxRetries) {
        const retryAfter = response.headers?.get?.('retry-after') ?? null
        await options.sleep(retryDelay(retryAfter, attempt, options.retryBaseDelayMs))
        attempt += 1
        continue
      }
      throw new SdeError('UPSTREAM_FAILED', response.status)
    }
    let text: string
    try {
      text = await readBoundedText(response, options.maxResponseBytes)
    } catch (error) {
      clearTimeout(timeoutId)
      reservation?.keepReserved()
      throw error
    }
    clearTimeout(timeoutId)
    try {
      const parsed = JSON.parse(text) as unknown
      return reservation === undefined ? { payload: parsed } : { payload: parsed, reservation }
    } catch {
      reservation?.keepReserved()
      throw new SdeError('MALFORMED_RESPONSE')
    }
  }
}

/**
 * POST JSON rétrocompatible (si un budget est fourni, l'appelant doit utiliser
 * `postJsonWithRetryTracked` pour régler la réservation avec l'usage exact).
 */
export async function postJsonWithRetry(
  transport: SdeFetch,
  endpoint: string,
  headers: Readonly<Record<string, string>>,
  body: Record<string, unknown>,
  options: SharedHttpOptions,
): Promise<unknown> {
  const tracked = await postJsonWithRetryTracked(transport, endpoint, headers, body, options)
  if (tracked.reservation !== undefined) tracked.reservation.settle(undefined)
  return tracked.payload
}
