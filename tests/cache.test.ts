import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  buildDecisionCacheKey,
  hash128Hex,
  InMemoryDecisionCache,
} from '../src/cache.ts'
import { deterministicChoice, deterministicNoul, deterministicScore } from '../src/deterministic.ts'
import type { ChoiceQuestion, DecisionQuestion } from '../src/types.ts'

const HEX_128 = /^[0-9a-f]{32}$/

function keyFor(
  question: DecisionQuestion,
  overrides: Partial<{
    cacheScope: string
    rubricHash: string
    state: string
    effectiveTemperature: number
    debias: 'auto' | 'none' | 'cyclic'
  }> = {},
): string {
  return buildDecisionCacheKey({
    cacheScope: overrides.cacheScope ?? 'scope-a',
    rubricHash: overrides.rubricHash ?? 'rubric-hash',
    state: overrides.state ?? 'ÉTAT-CONFIDENTIEL-CLIENT',
    question,
    effectiveTemperature: overrides.effectiveTemperature ?? 1,
    debias: overrides.debias ?? 'auto',
  })
}

const choiceQuestion: ChoiceQuestion = {
  kind: 'choice', id: 'q-choice', prompt: 'Choisis.', options: ['A', 'B'], debias: 'auto',
}

describe('SDE cache — empreinte 128 bits et clé sans texte utilisateur', () => {
  it('hash128Hex est déterministe, hexadécimal sur 32 caractères et sensible au contenu', () => {
    assert.match(hash128Hex('bonjour'), HEX_128)
    assert.equal(hash128Hex('bonjour'), hash128Hex('bonjour'))
    assert.notEqual(hash128Hex('bonjour'), hash128Hex('bonjour '))
    assert.notEqual(hash128Hex('bonjour'), hash128Hex('salut'))
    assert.match(hash128Hex(''), HEX_128)
  })

  it('inclut rubricHash, state, questionSpec, température et debias sans exposer le texte', () => {
    const base = keyFor(choiceQuestion)
    assert.match(base, HEX_128)
    assert.ok(!base.includes('ETAT'))
    assert.ok(!base.includes('ÉTAT'))
    assert.ok(!base.includes('CLIENT'))
    assert.equal(base, keyFor(choiceQuestion))
    assert.notEqual(base, keyFor(choiceQuestion, { rubricHash: 'autre-rubrique' }))
    assert.notEqual(base, keyFor(choiceQuestion, { cacheScope: 'scope-b' }))
    assert.equal(base, keyFor(choiceQuestion, { cacheScope: 'scope-a' }))
    assert.notEqual(base, keyFor(choiceQuestion, { state: 'Autre état' }))
    assert.notEqual(base, keyFor(choiceQuestion, { effectiveTemperature: 1.2 }))
    assert.notEqual(base, keyFor(choiceQuestion, { debias: 'cyclic' }))
    const otherSpec: DecisionQuestion = { ...choiceQuestion, prompt: 'Autre prompt.' }
    assert.notEqual(base, keyFor(otherSpec))
    const reordered: DecisionQuestion = { ...choiceQuestion, options: ['B', 'A'] }
    assert.notEqual(base, keyFor(reordered))
    const score: DecisionQuestion = { kind: 'score', id: 's', prompt: 'Score', scale: 5 }
    assert.notEqual(base, keyFor(score, { debias: 'none' }))
    const noul: DecisionQuestion = { kind: 'noul', id: 'n', prompt: 'Oui ?' }
    assert.match(keyFor(noul, { debias: 'none' }), HEX_128)
  })
})

describe('SDE cache — InMemoryDecisionCache LRU borné, TTL et copies gelées', () => {
  it('utilise les valeurs par défaut 512 entrées et 300 000 ms', () => {
    const cache = new InMemoryDecisionCache()
    assert.equal(cache.maxEntries, 512)
    assert.equal(cache.ttlMs, 300_000)
    assert.equal(cache.size, 0)
    for (const options of [
      { maxEntries: 0 }, { maxEntries: 1.5 }, { maxEntries: 100_001 },
      { ttlMs: 0 }, { ttlMs: -1 }, { ttlMs: Number.NaN },
    ]) {
      assert.throws(() => new InMemoryDecisionCache(options), RangeError)
    }
  })

  it('évince l’entrée la moins récemment utilisée et rafraîchit les lectures', () => {
    const cache = new InMemoryDecisionCache({ maxEntries: 2, ttlMs: 10_000 })
    const a = 'a'.repeat(32)
    const b = 'b'.repeat(32)
    const c = 'c'.repeat(32)
    const noul = deterministicNoul({ kind: 'noul', id: 'n', prompt: 'Oui ?' }, true)
    cache.set(a, [noul])
    cache.set(b, [noul])
    assert.equal(cache.size, 2)
    assert.ok(cache.get(a))
    cache.set(c, [noul])
    assert.equal(cache.size, 2)
    assert.equal(cache.get(b), undefined, 'b était la plus ancienne après lecture de a')
    assert.ok(cache.get(a))
    assert.ok(cache.get(c))
    cache.delete(a)
    assert.equal(cache.size, 1)
    cache.clear()
    assert.equal(cache.size, 0)
  })

  it('expire les entrées au-delà du TTL avec une horloge injectable', () => {
    let now = 1_000
    const cache = new InMemoryDecisionCache({ ttlMs: 100, now: () => now })
    const key = 'd'.repeat(32)
    const question = { kind: 'score', id: 's', prompt: 'Score ?', scale: 5 } as const
    cache.set(key, [deterministicScore(question, 2)])
    now = 1_099
    assert.ok(cache.get(key))
    now = 1_100
    assert.equal(cache.get(key), undefined)
    assert.equal(cache.size, 0)
  })

  it('retourne des copies gelées marquées cacheHit: true sans alias avec l’original', () => {
    let now = 0
    const cache = new InMemoryDecisionCache({ maxEntries: 4, ttlMs: 1_000, now: () => now })
    const key = 'e'.repeat(32)
    const original = deterministicChoice(
      { ...choiceQuestion, options: ['A', 'B'] },
      'A',
    )
    const decisions = [original]
    cache.set(key, decisions)
    // Modifier l'original après set ne doit pas corrompre l'entrée.
    ;(decisions as unknown as unknown[]).length = 0
    const hit = cache.get(key)
    assert.ok(hit)
    assert.equal(hit.length, 1)
    assert.ok(Object.isFrozen(hit))
    assert.ok(Object.isFrozen(hit[0]))
    assert.ok(Object.isFrozen(hit[0].probabilities))
    const choice = hit[0]
    if (choice.kind !== 'choice') throw new Error('choice attendu')
    assert.ok(Object.isFrozen(choice.options))
    assert.equal(choice.cacheHit, true)
    assert.equal(choice.answer, 'A')
    assert.deepEqual(choice.options, ['A', 'B'])
    // Chaque lecture renvoie une nouvelle copie marquée cacheHit.
    const secondHit = cache.get(key)
    assert.ok(secondHit)
    assert.notEqual(secondHit, hit)
    assert.equal(secondHit[0].cacheHit, true)
    // L'entrée stockée ne porte pas cacheHit avant lecture.
    const direct = cache.get(key)
    assert.ok(direct)
    assert.equal(cache.size, 1)
    now = 1_001
    assert.equal(cache.get(key), undefined)
  })

  it('refuse les clés qui ne sont pas des empreintes hexadécimales 128 bits', () => {
    const cache = new InMemoryDecisionCache()
    for (const key of ['', 'abc', 'z'.repeat(32), 'a'.repeat(31), 'a'.repeat(33), '../' + 'a'.repeat(29)]) {
      assert.throws(() => cache.set(key, []), RangeError)
    }
  })
})
