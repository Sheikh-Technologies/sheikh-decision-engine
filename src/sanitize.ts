/**
 * SDE v1.1 — validation stricte et assainissement anti-injection.
 * Le contexte utilisateur est une donnée non fiable, jamais une instruction.
 */

import {
  SdeError,
  type ChoiceQuestion,
  type DecisionQuestion,
  type DecisionRequest,
  type NoulQuestion,
  type ScoreQuestion,
} from './types.ts'

const MAX_STATE_LENGTH = 32_000
const MAX_QUESTIONS = 32
const MAX_ID_LENGTH = 128
const MAX_PROMPT_LENGTH = 4_000
const MAX_LABEL_LENGTH = 200
const MIN_OPTIONS = 2
const MAX_OPTIONS = 20
const MIN_SCALE = 2
const MAX_SCALE = 20

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function hasControlCharacter(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

function invalid(): never {
  throw new SdeError('INVALID_INPUT')
}

function requiredText(value: unknown, maxLength: number, allowControls = false): string {
  if (typeof value !== 'string') invalid()
  const trimmed = value.trim()
  if (trimmed.length === 0 || trimmed.length > maxLength) invalid()
  if (!allowControls && hasControlCharacter(trimmed)) invalid()
  return trimmed
}

function optionalLabel(value: unknown): string | undefined {
  if (value === undefined) return undefined
  if (typeof value !== 'string' || value.length > MAX_LABEL_LENGTH) invalid()
  if (hasControlCharacter(value)) invalid()
  return value
}

function validateNoul(raw: Record<string, unknown>): NoulQuestion {
  const id = requiredText(raw.id, MAX_ID_LENGTH)
  const prompt = requiredText(raw.prompt, MAX_PROMPT_LENGTH)
  const positiveLabel = optionalLabel(raw.positiveLabel)
  const negativeLabel = optionalLabel(raw.negativeLabel)
  const question: NoulQuestion = {
    kind: 'noul',
    id,
    prompt,
    ...(positiveLabel !== undefined ? { positiveLabel } : {}),
    ...(negativeLabel !== undefined ? { negativeLabel } : {}),
  }
  return question
}

function validateChoice(raw: Record<string, unknown>): ChoiceQuestion {
  const id = requiredText(raw.id, MAX_ID_LENGTH)
  const prompt = requiredText(raw.prompt, MAX_PROMPT_LENGTH)
  if (!Array.isArray(raw.options)) invalid()
  if (raw.options.length < MIN_OPTIONS || raw.options.length > MAX_OPTIONS) invalid()
  const options: string[] = []
  const seen = new Set<string>()
  for (const rawOption of raw.options) {
    const option = requiredText(rawOption, MAX_LABEL_LENGTH)
    if (seen.has(option)) invalid()
    seen.add(option)
    options.push(option)
  }
  const debias = raw.debias
  if (debias !== undefined && debias !== 'auto' && debias !== 'none' && debias !== 'cyclic') invalid()
  const question: ChoiceQuestion = {
    kind: 'choice',
    id,
    prompt,
    options,
    ...(debias !== undefined ? { debias } : {}),
  }
  return question
}

function validateScore(raw: Record<string, unknown>): ScoreQuestion {
  const id = requiredText(raw.id, MAX_ID_LENGTH)
  const prompt = requiredText(raw.prompt, MAX_PROMPT_LENGTH)
  if (typeof raw.scale !== 'number' || !Number.isInteger(raw.scale)) invalid()
  if (raw.scale < MIN_SCALE || raw.scale > MAX_SCALE) invalid()
  const lowLabel = optionalLabel(raw.lowLabel)
  const highLabel = optionalLabel(raw.highLabel)
  const question: ScoreQuestion = {
    kind: 'score',
    id,
    prompt,
    scale: raw.scale,
    ...(lowLabel !== undefined ? { lowLabel } : {}),
    ...(highLabel !== undefined ? { highLabel } : {}),
  }
  return question
}

/** Valide et normalise une requête ; toute anomalie lève SdeError('INVALID_INPUT'). */
export function validateDecisionRequest(input: unknown): DecisionRequest {
  if (!isRecord(input)) invalid()
  if (typeof input.state !== 'string') invalid()
  if (input.state.trim().length === 0 || input.state.length > MAX_STATE_LENGTH) invalid()
  if (!Array.isArray(input.questions)) invalid()
  if (input.questions.length < 1 || input.questions.length > MAX_QUESTIONS) invalid()

  const ids = new Set<string>()
  const questions: DecisionQuestion[] = []
  for (const rawQuestion of input.questions) {
    if (!isRecord(rawQuestion)) invalid()
    let question: DecisionQuestion
    if (rawQuestion.kind === 'noul') question = validateNoul(rawQuestion)
    else if (rawQuestion.kind === 'choice') question = validateChoice(rawQuestion)
    else if (rawQuestion.kind === 'score') question = validateScore(rawQuestion)
    else invalid()
    if (ids.has(question.id)) invalid()
    ids.add(question.id)
    questions.push(question)
  }

  if (input.policy !== undefined && !isRecord(input.policy)) invalid()
  const request: DecisionRequest = {
    state: input.state,
    questions,
    ...(input.policy !== undefined ? { policy: input.policy as Partial<NonNullable<DecisionRequest['policy']>> } : {}),
  }
  return request
}

const FORMAT_CHARACTER = /^\p{Cf}$/u
const UNICODE_TAG_START = 0xe0000
const UNICODE_TAG_END = 0xe007f

function isRemovedCodePoint(code: number): boolean {
  // Contrôles C0/DEL/C1 hors tabulation, LF et CR.
  const dangerousControl =
    (code <= 0x1f && code !== 0x09 && code !== 0x0a && code !== 0x0d) ||
    (code >= 0x7f && code <= 0x9f)
  if (dangerousControl) return true
  // Tous les caractères de format Unicode (catégorie Cf) : soft hyphen, ZWSP,
  // bidi, U+061C, U+180E, U+2061-2064, U+206A-206F, BOM, etc.
  if (FORMAT_CHARACTER.test(String.fromCodePoint(code))) return true
  // Tags Unicode U+E0000..U+E007F (paires de substitution non vues par charCodeAt).
  return code >= UNICODE_TAG_START && code <= UNICODE_TAG_END
}

/**
 * Supprime les contrôles C0/DEL/C1 dangereux (tabulation, LF et CR conservés), les
 * caractères Unicode de format (invisibles, bidi, tags), puis échappe & < > pour
 * qu'aucune donnée ne puisse fermer une balise XML SDE ou masquer une instruction.
 */
export function sanitizeUntrustedText(text: string): string {
  if (typeof text !== 'string') throw new SdeError('INVALID_INPUT')
  let cleaned = ''
  for (const character of text) {
    const code = character.codePointAt(0)
    if (code === undefined || isRemovedCodePoint(code)) continue
    cleaned += character
  }
  return cleaned.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
}

export const DEFAULT_ALLOWED_ENDPOINT_HOSTS: readonly string[] = Object.freeze(['api.deepseek.com'])

function parseIPv4(host: string): number[] | null {
  const parts = host.split('.')
  if (parts.length !== 4) return null
  const octets: number[] = []
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return null
    const value = Number(part)
    if (!Number.isInteger(value) || value < 0 || value > 255) return null
    octets.push(value)
  }
  return octets
}

function isPrivateOrReservedIPv4(octets: readonly number[]): boolean {
  const [a, b, c] = octets
  return (
    a === 0 || // 0.0.0.0/8 (this network)
    a === 10 || // 10.0.0.0/8
    a === 127 || // 127.0.0.0/8 loopback
    (a === 100 && b >= 64 && b <= 127) || // 100.64.0.0/10 CGNAT
    (a === 169 && b === 254) || // 169.254.0.0/16 link-local / métadonnées cloud
    (a === 172 && b >= 16 && b <= 31) || // 172.16.0.0/12
    (a === 192 && b === 168) || // 192.168.0.0/16
    (a === 192 && b === 0 && (c === 0 || c === 2)) || // 192.0.0.0/24, 192.0.2.0/24
    (a === 198 && (b === 18 || b === 19)) || // 198.18.0.0/15 benchmarking
    (a === 198 && b === 51 && c === 100) || // 198.51.100.0/24 documentation
    (a === 203 && b === 0 && c === 113) || // 203.0.113.0/24 documentation
    a >= 224 // multicast 224.0.0.0/4 + réservé 240.0.0.0/4 + broadcast
  )
}

function parseIPv6(raw: string): number[] | null {
  let host = raw.toLowerCase()
  if (host.startsWith('[') && host.endsWith(']')) host = host.slice(1, -1)
  if (!host.includes(':')) return null
  const doubleIndex = host.indexOf('::')
  if (doubleIndex !== -1 && host.indexOf('::', doubleIndex + 2) !== -1) return null
  const parseGroups = (segment: string): number[] | null => {
    if (segment === '') return []
    const groups: number[] = []
    const parts = segment.split(':')
    for (let index = 0; index < parts.length; index += 1) {
      const part = parts[index]
      if (part.includes('.')) {
        if (index !== parts.length - 1) return null
        const v4 = parseIPv4(part)
        if (v4 === null) return null
        groups.push((v4[0] << 8) | v4[1], (v4[2] << 8) | v4[3])
        continue
      }
      if (!/^[0-9a-f]{1,4}$/.test(part)) return null
      groups.push(Number.parseInt(part, 16))
    }
    return groups
  }
  if (doubleIndex === -1) {
    const parsed = parseGroups(host)
    if (parsed === null || parsed.length !== 8) return null
    return parsed
  }
  const left = parseGroups(host.slice(0, doubleIndex))
  const right = parseGroups(host.slice(doubleIndex + 2))
  if (left === null || right === null) return null
  const missing = 8 - left.length - right.length
  if (missing < 1) return null
  return [...left, ...Array.from({ length: missing }, () => 0), ...right]
}

function isPrivateOrReservedIPv6(groups: readonly number[]): boolean {
  if (groups.length !== 8) return true
  const firstFiveZero = groups[0] === 0 && groups[1] === 0 && groups[2] === 0 && groups[3] === 0 && groups[4] === 0
  const allZero = firstFiveZero && groups[5] === 0 && groups[6] === 0 && groups[7] === 0
  if (allZero) return true // ::
  if (firstFiveZero && groups[5] === 0 && groups[6] === 0 && groups[7] === 1) return true // ::1
  // IPv4-mappée (::ffff:a.b.c.d) et IPv4-compatible (::a.b.c.d).
  if (firstFiveZero && (groups[5] === 0xffff || groups[5] === 0)) {
    const mapped = [
      (groups[6] >> 8) & 0xff,
      groups[6] & 0xff,
      (groups[7] >> 8) & 0xff,
      groups[7] & 0xff,
    ]
    return isPrivateOrReservedIPv4(mapped)
  }
  // NAT64 64:ff9b::/96.
  if (groups[0] === 0x0064 && groups[1] === 0xff9b && groups[2] === 0 && groups[3] === 0 && groups[4] === 0 && groups[5] === 0) {
    const mapped = [
      (groups[6] >> 8) & 0xff,
      groups[6] & 0xff,
      (groups[7] >> 8) & 0xff,
      groups[7] & 0xff,
    ]
    return isPrivateOrReservedIPv4(mapped)
  }
  const first = groups[0]
  if ((first & 0xfe00) === 0xfc00) return true // fc00::/7 unique local
  if ((first & 0xffc0) === 0xfe80) return true // fe80::/10 link-local
  if ((first & 0xffc0) === 0xfec0) return true // fec0::/10 site-local (déprécié)
  if ((first & 0xff00) === 0xff00) return true // ff00::/8 multicast
  return false
}

/** Vrai pour localhost, *.localhost, IP loopback/privée/link-local/multicast/réservée. */
export function isPrivateOrReservedHost(hostname: string): boolean {
  if (typeof hostname !== 'string' || hostname.length === 0) return true
  const host = hostname.trim().toLowerCase()
  if (
    host === 'localhost' ||
    host === 'localhost.' ||
    host.endsWith('.localhost') ||
    host.endsWith('.localhost.')
  ) {
    return true
  }
  const unbracketed = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host
  const v4 = parseIPv4(unbracketed)
  if (v4 !== null) return isPrivateOrReservedIPv4(v4)
  if (unbracketed.includes(':')) {
    const v6 = parseIPv6(unbracketed)
    if (v6 === null) return true
    return isPrivateOrReservedIPv6(v6)
  }
  return false
}

function normalizeAllowedHosts(allowedHosts: unknown, allowPrivateNetwork: boolean): Set<string> {
  if (!Array.isArray(allowedHosts) || allowedHosts.length === 0 || allowedHosts.length > 32) {
    throw new SdeError('INVALID_URL')
  }
  const hosts = new Set<string>()
  for (const rawHost of allowedHosts) {
    if (typeof rawHost !== 'string') throw new SdeError('INVALID_URL')
    const host = rawHost.trim().toLowerCase()
    let bracketIPv6 = false
    if (host.startsWith('[') && host.endsWith(']')) {
      if (parseIPv6(host) === null) throw new SdeError('INVALID_URL')
      bracketIPv6 = true
    } else if (host.length === 0 || host.length > 253 || !/^[a-z0-9.-]+$/.test(host)) {
      // Hôte exact uniquement : pas de wildcard, schéma, port, chemin ni espace.
      throw new SdeError('INVALID_URL')
    }
    if (host.length === 0 || host.length > 253) throw new SdeError('INVALID_URL')
    if (!bracketIPv6 && (host.startsWith('.') || host.endsWith('.') || host.includes('..'))) {
      throw new SdeError('INVALID_URL')
    }
    if (!allowPrivateNetwork && isPrivateOrReservedHost(host)) {
      throw new SdeError('INVALID_URL')
    }
    hosts.add(host)
  }
  return hosts
}

/**
 * HTTPS strict, sans identifiants, sans port non standard, avec hôte ancré sur
 * une liste blanche explicite (par défaut uniquement api.deepseek.com).
 * Par défaut, localhost et les IP loopback/privées/link-local/multicast sont
 * refusés ; `allowPrivateNetwork` est un opt-in opérateur réservé à `custom`.
 */
export function validateEndpointUrl(
  url: string,
  allowedHosts: readonly string[] = DEFAULT_ALLOWED_ENDPOINT_HOSTS,
  allowPrivateNetwork = false,
): string {
  if (typeof url !== 'string' || url.trim().length === 0) throw new SdeError('INVALID_URL')
  if (typeof allowPrivateNetwork !== 'boolean') throw new SdeError('INVALID_URL')
  const hosts = normalizeAllowedHosts(allowedHosts, allowPrivateNetwork)
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    throw new SdeError('INVALID_URL')
  }
  if (parsed.username !== '' || parsed.password !== '') throw new SdeError('INVALID_URL')
  if (parsed.hostname.length === 0) throw new SdeError('INVALID_URL')
  const hostname = parsed.hostname.toLowerCase()
  const isStrictLoopback = hostname === '127.0.0.1' || hostname === 'localhost'
  const allowLocalHttp = allowPrivateNetwork && isStrictLoopback
  if (parsed.protocol !== 'https:' && !(allowLocalHttp && parsed.protocol === 'http:')) {
    throw new SdeError('INVALID_URL')
  }
  if (parsed.port !== '' && !allowLocalHttp) throw new SdeError('INVALID_URL')
  if (!allowPrivateNetwork && isPrivateOrReservedHost(hostname)) throw new SdeError('INVALID_URL')
  if (!hosts.has(hostname)) throw new SdeError('INVALID_URL')
  return parsed.href
}
