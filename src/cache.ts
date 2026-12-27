/**
 * SDE v1.4 — cache décisionnel mémoire LRU borné, optionnel et isolé.
 *
 * - `hash128Hex` / `buildDecisionCacheKey` restent disponibles pour la compatibilité.
 * - `sha256Hex` / `buildIsolatedCacheKey` utilisent Web Crypto SHA-256 (256 bits)
 *   sur (cacheScope, modelUsed, dataClass, tenantId, rubricHash, state, questionSpec,
 *   effectiveTemperature, debias).
 * - Aucun texte utilisateur n'est stocké dans la clé. Les décisions retournées
 *   sont des copies gelées marquées `cacheHit: true`.
 */

import type { DataClass, Decision, DecisionQuestion } from './types.ts'

const HASH_SEEDS = [0x811c9dc5, 0x9e3779b9, 0x85ebca6b, 0xc2b2ae35] as const

function hash32(bytes: Uint8Array, seed: number): number {
  let hash = seed >>> 0
  for (let index = 0; index < bytes.length; index += 1) {
    hash ^= bytes[index]
    hash = Math.imul(hash, 0x01000193)
    hash ^= hash >>> 13
  }
  hash ^= bytes.length
  hash = Math.imul(hash ^ (hash >>> 16), 0x85ebca6b)
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35)
  return (hash ^ (hash >>> 16)) >>> 0
}

/** Empreinte déterministe 128 bits (32 caractères hexadécimaux), non cryptographique. */
export function hash128Hex(text: string): string {
  const bytes = new TextEncoder().encode(text)
  let hex = ''
  for (const seed of HASH_SEEDS) {
    hex += hash32(bytes, seed).toString(16).padStart(8, '0')
  }
  return hex
}

/**
 * Empreinte cryptographique SHA-256 (64 caractères hexadécimaux) via Web Crypto.
 * Retourne `undefined` si l'API Web Crypto n'est pas disponible (cache désactivé).
 */
export async function sha256Hex(text: string): Promise<string | undefined> {
  const subtle = globalThis.crypto?.subtle
  if (!subtle || typeof subtle.digest !== 'function') return undefined
  const bytes = new TextEncoder().encode(text)
  const digest = await subtle.digest('SHA-256', bytes)
  const view = new Uint8Array(digest)
  let hex = ''
  for (let index = 0; index < view.length; index += 1) {
    hex += view[index].toString(16).padStart(2, '0')
  }
  return hex
}

export interface DecisionCacheKeyInput {
  /** Portée sûre de l'adaptateur (modèle + endpoint hachés), ou 'none'. */
  readonly cacheScope?: string
  readonly rubricHash: string
  readonly state: string
  readonly question: DecisionQuestion
  readonly effectiveTemperature: number
  readonly debias: 'auto' | 'none' | 'cyclic'
}

export interface IsolatedCacheKeyInput {
  readonly cacheScope: string
  readonly modelId: string
  readonly dataClass: DataClass | 'unspecified'
  readonly tenantId: string
  readonly rubricHash: string
  readonly state: string
  readonly question: DecisionQuestion
  readonly effectiveTemperature: number
  readonly debias: 'auto' | 'none' | 'cyclic'
}

export interface CacheEntryMetadata {
  readonly modelUsed?: string
  readonly dataClass?: DataClass | 'unspecified'
  readonly tenantId?: string
  readonly servedByFallback?: boolean
}

function questionSpec(question: DecisionQuestion): Record<string, unknown> {
  if (question.kind === 'noul') {
    return {
      kind: question.kind,
      id: question.id,
      prompt: question.prompt,
      positiveLabel: question.positiveLabel ?? null,
      negativeLabel: question.negativeLabel ?? null,
    }
  }
  if (question.kind === 'choice') {
    return {
      kind: question.kind,
      id: question.id,
      prompt: question.prompt,
      options: question.options,
      debias: question.debias ?? 'auto',
    }
  }
  return {
    kind: question.kind,
    id: question.id,
    prompt: question.prompt,
    scale: question.scale,
    lowLabel: question.lowLabel ?? null,
    highLabel: question.highLabel ?? null,
  }
}

/**
 * Construit la clé (hash hexadécimal uniquement). `rubricHash` est fourni par
 * l'adaptateur ou `'none'` ; `debias` vaut `'none'` hors choice.
 */
export function buildDecisionCacheKey(input: DecisionCacheKeyInput): string {
  const payload = JSON.stringify([
    'sde-decision-cache-v1',
    input.cacheScope ?? 'none',
    input.rubricHash,
    input.state,
    questionSpec(input.question),
    input.effectiveTemperature,
    input.debias,
  ])
  return hash128Hex(payload)
}

/**
 * Construit une clé isolée SHA-256 (64 hex) ou retourne `undefined` si Web Crypto
 * est indisponible ou si l'isolation est incertaine (cacheScope vide / 'none',
 * modelId vide, classe confidentielle/restreinte sans locataire explicite).
 */
export async function buildIsolatedCacheKey(
  input: IsolatedCacheKeyInput,
): Promise<string | undefined> {
  if (
    typeof input.cacheScope !== 'string' ||
    input.cacheScope.trim().length === 0 ||
    input.cacheScope === 'none'
  ) {
    return undefined
  }
  if (typeof input.modelId !== 'string' || input.modelId.trim().length === 0) {
    return undefined
  }
  if (
    (input.dataClass === 'internal' || input.dataClass === 'confidential' || input.dataClass === 'restricted') &&
    (typeof input.tenantId !== 'string' || input.tenantId.trim().length === 0 || input.tenantId === 'none')
  ) {
    return undefined
  }
  const payload = JSON.stringify([
    'sde-decision-cache-v2',
    input.cacheScope,
    input.modelId.trim(),
    input.dataClass,
    input.tenantId,
    input.rubricHash,
    input.state,
    questionSpec(input.question),
    input.effectiveTemperature,
    input.debias,
  ])
  return await sha256Hex(payload)
}

function cloneAndFreezeDecision(decision: Decision, cacheHit: boolean): Decision {
  const copy = {
    ...decision,
    probabilities: Object.freeze([...decision.probabilities]),
    ...(decision.kind === 'choice' ? { options: Object.freeze([...decision.options]) } : {}),
  } as unknown as Record<string, unknown>
  if (cacheHit) copy.cacheHit = true
  else delete copy.cacheHit
  return Object.freeze(copy) as unknown as Decision
}

function cloneAndFreezeDecisions(decisions: readonly Decision[], cacheHit: boolean): readonly Decision[] {
  return Object.freeze(decisions.map((decision) => cloneAndFreezeDecision(decision, cacheHit)))
}

export interface InMemoryDecisionCacheOptions {
  /** Nombre maximal d'entrées ; défaut 512. */
  readonly maxEntries?: number
  /** Durée de vie en millisecondes ; défaut 300 000 (5 min). */
  readonly ttlMs?: number
  /** Horloge injectable pour les tests ; défaut Date.now. */
  readonly now?: () => number
}

interface CacheEntry {
  readonly decisions: readonly Decision[]
  readonly meta?: CacheEntryMetadata
  readonly expiresAt: number
}

const VALID_CACHE_KEY = /^(?:[0-9a-f]{32}|[0-9a-f]{64})$/

export class InMemoryDecisionCache {
  readonly maxEntries: number
  readonly ttlMs: number
  private readonly now: () => number
  private readonly entries = new Map<string, CacheEntry>()

  constructor(options: InMemoryDecisionCacheOptions = {}) {
    const maxEntries = options.maxEntries ?? 512
    const ttlMs = options.ttlMs ?? 300_000
    if (!Number.isInteger(maxEntries) || maxEntries < 1 || maxEntries > 100_000) {
      throw new RangeError('maxEntries invalide.')
    }
    if (typeof ttlMs !== 'number' || !Number.isFinite(ttlMs) || ttlMs <= 0) {
      throw new RangeError('ttlMs invalide.')
    }
    this.maxEntries = maxEntries
    this.ttlMs = ttlMs
    this.now = options.now ?? (() => Date.now())
  }

  get size(): number {
    return this.entries.size
  }

  getWithMeta(key: string): { readonly decisions: readonly Decision[]; readonly meta?: CacheEntryMetadata } | undefined {
    const entry = this.entries.get(key)
    if (!entry) return undefined
    if (this.now() >= entry.expiresAt) {
      this.entries.delete(key)
      return undefined
    }
    // Refresh LRU : la dernière entrée lue redevient la plus récente.
    this.entries.delete(key)
    this.entries.set(key, entry)
    return {
      decisions: cloneAndFreezeDecisions(entry.decisions, true),
      ...(entry.meta !== undefined ? { meta: Object.freeze({ ...entry.meta }) } : {}),
    }
  }

  get(key: string): readonly Decision[] | undefined {
    return this.getWithMeta(key)?.decisions
  }

  set(key: string, decisions: readonly Decision[], meta?: CacheEntryMetadata): void {
    if (typeof key !== 'string' || !VALID_CACHE_KEY.test(key)) {
      throw new RangeError('Clé de cache invalide.')
    }
    if (this.entries.has(key)) this.entries.delete(key)
    this.entries.set(key, {
      decisions: cloneAndFreezeDecisions(decisions, false),
      ...(meta !== undefined ? { meta: Object.freeze({ ...meta }) } : {}),
      expiresAt: this.now() + this.ttlMs,
    })
    while (this.entries.size > this.maxEntries) {
      const oldest = this.entries.keys().next().value as string | undefined
      if (oldest === undefined) break
      this.entries.delete(oldest)
    }
  }

  delete(key: string): boolean {
    return this.entries.delete(key)
  }

  clear(): void {
    this.entries.clear()
  }
}
