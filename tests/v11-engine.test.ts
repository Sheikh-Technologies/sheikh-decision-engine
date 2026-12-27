import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { InMemoryDecisionCache } from '../src/cache.ts'
import { deterministicChoice } from '../src/deterministic.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import {
  choiceConfidence,
  entropyBand,
  marginAndRatio,
  normalizedEntropy,
  noulConfidence,
  scoreStats,
} from '../src/math.ts'
import { effectiveTemperature, evaluatePolicy, resolvePolicy } from '../src/policy.ts'
import {
  DEFAULT_POLICY,
  SdeError,
  type AdapterBatchResult,
  type AdapterContext,
  type AdapterUsage,
  type ChoiceDecision,
  type ChoiceQuestion,
  type Decision,
  type DecisionAdapter,
  type DecisionQuestion,
  type DecisionPolicy,
  type NoulDecision,
  type ScoreDecision,
  type SdeErrorCode,
} from '../src/types.ts'
import { captureError } from './helpers.ts'

function isCode(code: SdeErrorCode): (error: unknown) => boolean {
  return (error) => error instanceof SdeError && error.code === code
}

function adapterUsage(overrides: Partial<AdapterUsage> = {}): AdapterUsage {
  return {
    promptTokens: 100, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 100,
    apiCalls: 1, adaptiveDebiasTriggered: 0,
    ...overrides,
  }
}

class FakeAdapter implements DecisionAdapter {
  readonly cacheScope = 'fake-isolated-scope'
  calls = 0
  lastContext: AdapterContext | undefined
  readonly receivedIds: string[][] = []
  private readonly handler: (
    questions: readonly DecisionQuestion[],
    context: AdapterContext,
  ) => AdapterBatchResult | Promise<AdapterBatchResult>

  constructor(handler: (questions: readonly DecisionQuestion[], context: AdapterContext) => AdapterBatchResult | Promise<AdapterBatchResult>) {
    this.handler = handler
  }

  async decide(questions: readonly DecisionQuestion[], context: AdapterContext): Promise<AdapterBatchResult> {
    this.calls += 1
    this.lastContext = context
    this.receivedIds.push(questions.map((question) => question.id))
    return await this.handler(questions, context)
  }
}

const choiceQuestion: ChoiceQuestion = {
  kind: 'choice', id: 'c', prompt: 'Choix ?', options: ['A', 'B', 'C'], debias: 'none',
}

function validChoice(probs: number[] = [0.7, 0.2, 0.1], source: Decision['source'] = 'deepseek_logprobs'): ChoiceDecision {
  const entropy = normalizedEntropy(probs)
  const extremes = marginAndRatio(probs)
  const rawConfidence = choiceConfidence(probs)
  return {
    kind: 'choice', id: 'c', prompt: choiceQuestion.prompt, options: [...choiceQuestion.options],
    answer: choiceQuestion.options[probs.indexOf(Math.max(...probs))],
    probabilities: probs, confidence: source === 'deepseek_fallback_json' ? Math.min(rawConfidence, 0.55) : rawConfidence,
    normalizedEntropy: entropy, entropyBand: entropyBand(entropy), margin: extremes.margin,
    ratio: extremes.ratio, coveredMass: 1, source, recommendation: 'escalate', adaptiveDebiasTriggered: false,
  }
}

function validScore(probs: number[] = [0, 0.1, 0.7, 0.2, 0]): ScoreDecision {
  const stats = scoreStats(probs)
  const entropy = normalizedEntropy(probs)
  const extremes = marginAndRatio(probs)
  return {
    kind: 'score', id: 's', prompt: 'Score ?', scale: 5, score: stats.mean, mad: stats.mad,
    roundedScore: Math.round(stats.mean), probabilities: probs, confidence: stats.confidence,
    normalizedEntropy: entropy, entropyBand: entropyBand(entropy), margin: extremes.margin,
    ratio: extremes.ratio, coveredMass: 1, source: 'deepseek_logprobs', recommendation: 'escalate',
  }
}

function validNoul(probs: number[] = [0.8, 0.2]): NoulDecision {
  const entropy = normalizedEntropy(probs)
  const extremes = marginAndRatio(probs)
  return {
    kind: 'noul', id: 'n', prompt: 'Oui ?', answer: probs[0] >= 0.5, probabilities: [probs[0], probs[1]],
    confidence: noulConfidence(probs[0]), normalizedEntropy: entropy, entropyBand: entropyBand(entropy),
    margin: extremes.margin, ratio: extremes.ratio, coveredMass: 1, source: 'deepseek_logprobs',
    recommendation: 'accept',
  }
}

const relaxedPolicy = { minConfidence: 0.5, maxNormalizedEntropy: 0.85, minMargin: 0.1, minCoveredMass: 0.5 }

describe('SDE v1.1 — politique strictement fail-closed et températures granulaires', () => {
  it('evaluatePolicy refuse NaN, Infinity et bornes invalides avec INVALID_METRICS', () => {
    const base = { confidence: 0.9, normalizedEntropy: 0.1, margin: 0.5, coveredMass: 1 }
    const invalidValues: unknown[] = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0.01, 1.01, '0.9', undefined, null]
    for (const field of ['confidence', 'normalizedEntropy', 'margin', 'coveredMass'] as const) {
      for (const value of invalidValues) {
        const metrics = { ...base, [field]: value } as unknown as typeof base
        assert.deepEqual(
          evaluatePolicy(metrics, resolvePolicy()),
          { recommendation: 'escalate', abstainReason: 'INVALID_METRICS' },
          `${field}=${String(value)}`,
        )
        assert.deepEqual(
          evaluatePolicy(metrics, resolvePolicy({ escalateOnUncertain: false })),
          { recommendation: 'abstain', abstainReason: 'INVALID_METRICS' },
          `${field}=${String(value)} en mode abstention`,
        )
      }
    }
    assert.equal(evaluatePolicy(null as unknown as typeof base, resolvePolicy()).recommendation, 'escalate')
    assert.equal(evaluatePolicy(undefined as unknown as typeof base, resolvePolicy()).recommendation, 'escalate')
    assert.deepEqual(evaluatePolicy(base, resolvePolicy()), { recommendation: 'accept' })

    // Appel direct avec une politique dont un seuil n'est pas fini ou hors bornes : fail-closed.
    const valid = resolvePolicy()
    for (const badPolicy of [
      { ...valid, minConfidence: Number.NaN },
      { ...valid, maxNormalizedEntropy: Number.POSITIVE_INFINITY },
      { ...valid, minCoveredMass: Number.NEGATIVE_INFINITY },
      { ...valid, minMargin: Number.NaN },
      { ...valid, minConfidence: -0.1 },
      { ...valid, escalateOnUncertain: 'oui' },
      undefined,
      null,
    ]) {
      assert.deepEqual(
        evaluatePolicy(base, badPolicy as unknown as DecisionPolicy),
        { recommendation: 'escalate', abstainReason: 'INVALID_METRICS' },
        JSON.stringify(badPolicy),
      )
    }
    assert.deepEqual(
      evaluatePolicy(base, { ...valid, minConfidence: Number.NaN, escalateOnUncertain: false }),
      { recommendation: 'abstain', abstainReason: 'INVALID_METRICS' },
    )
  })

  it('temperatureByKind et temperatureByQuestionId respectent la priorité et les bornes', () => {
    const policy = resolvePolicy({
      temperature: 1,
      temperatureByKind: { noul: 0.5, score: 1.5 },
      temperatureByQuestionId: { critique: 4 },
    })
    assert.equal(effectiveTemperature(policy, 'critique', 'noul'), 4)
    assert.equal(effectiveTemperature(policy, 'autre', 'noul'), 0.5)
    assert.equal(effectiveTemperature(policy, 'autre', 'score'), 1.5)
    assert.equal(effectiveTemperature(policy, 'autre', 'choice'), 1)
    const merged = resolvePolicy(policy, { temperatureByKind: { choice: 2 }, temperature: 1.2 })
    assert.equal(effectiveTemperature(merged, 'x', 'noul'), 0.5)
    assert.equal(effectiveTemperature(merged, 'x', 'choice'), 2)
    assert.equal(effectiveTemperature(merged, 'x', 'score'), 1.5)
    assert.equal(effectiveTemperature(merged, 'absent', 'noul'), 0.5)
    assert.equal(resolvePolicy().temperature, DEFAULT_POLICY.temperature)
    assert.equal(resolvePolicy({ temperature: 1.2 }).temperature, 1.2)
  })

  it('rejette les cartes de températures invalides (type, clé, bornes)', async () => {
    const invalidPolicies: Array<Partial<DecisionPolicy>> = [
      { temperatureByKind: null as unknown as Partial<Record<'noul', number>> },
      { temperatureByKind: [] as unknown as Partial<Record<'noul', number>> },
      { temperatureByKind: { inconnu: 1 } as unknown as Partial<Record<'noul', number>> },
      { temperatureByKind: { noul: 0 } },
      { temperatureByKind: { noul: Number.NaN } },
      { temperatureByKind: { noul: 10.1 } },
      { temperatureByQuestionId: null as unknown as Record<string, number> },
      { temperatureByQuestionId: { '': 1 } },
      { temperatureByQuestionId: { '   ': 1 } },
      { temperatureByQuestionId: { 'a\u0007': 1 } },
      { temperatureByQuestionId: { ['x'.repeat(129)]: 1 } },
      { temperatureByQuestionId: { q: 0 } },
      { temperatureByQuestionId: { q: Number.POSITIVE_INFINITY } },
      { temperatureByQuestionId: { q: 11 } },
    ]
    for (const policy of invalidPolicies) {
      const engine = new SheikhDecisionEngine({ policy })
      await assert.rejects(
        engine.decide({ state: 'État', questions: [{ kind: 'noul', id: 'n', prompt: 'Oui ?' }] }),
        isCode('INVALID_INPUT'),
      )
    }
  })
})

describe('SDE v1.1 — recalcul indépendant des métriques et provenance', () => {
  it('rejette toute métrique, réponse ou score incohérent avec probabilities (tolérance 1e-9)', async () => {
    const tamperChoice: Array<(decision: ChoiceDecision) => ChoiceDecision> = [
      (d) => ({ ...d, confidence: d.confidence + 0.01 }),
      (d) => ({ ...d, normalizedEntropy: d.normalizedEntropy + 0.01 }),
      (d) => ({ ...d, margin: d.margin + 0.01 }),
      (d) => ({ ...d, ratio: d.ratio + 0.01 }),
      (d) => ({ ...d, entropyBand: d.entropyBand === 'clear' ? 'uncertain' : 'clear' }),
      (d) => ({ ...d, answer: d.answer === 'A' ? 'B' : 'A' }),
      (d) => ({ ...d, options: ['A', 'B', 'X'] }),
      (d) => ({ ...d, probabilities: [0.7, 0.2, 0.100001] }),
      (d) => ({ ...d, coveredMass: Number.NaN }),
      (d) => ({ ...d, source: 'deterministic' }),
      (d) => ({ ...d, adaptiveDebiasTriggered: 'oui' as unknown as boolean }),
    ]
    for (const tamper of tamperChoice) {
      const adapter = new FakeAdapter(() => ({
        decisions: [tamper(validChoice())],
        usage: adapterUsage(),
      }))
      const engine = new SheikhDecisionEngine({ adapter })
      const error = await captureError(engine.decide({ state: 'État', questions: [choiceQuestion] }))
      assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE')
    }

    const tamperScore: Array<(decision: ScoreDecision) => ScoreDecision> = [
      (d) => ({ ...d, score: d.score + 0.01 }),
      (d) => ({ ...d, mad: d.mad + 0.01 }),
      (d) => ({ ...d, roundedScore: d.roundedScore === 2 ? 3 : 2 }),
      (d) => ({ ...d, confidence: d.confidence + 0.01 }),
    ]
    for (const tamper of tamperScore) {
      const adapter = new FakeAdapter(() => ({ decisions: [tamper(validScore())], usage: adapterUsage() }))
      const engine = new SheikhDecisionEngine({ adapter })
      const error = await captureError(engine.decide({
        state: 'État',
        questions: [{ kind: 'score', id: 's', prompt: 'Score ?', scale: 5 }],
      }))
      assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE')
    }

    const wrongNoul: NoulDecision = { ...validNoul(), answer: false, confidence: 0.6 }
    const noulAdapter = new FakeAdapter(() => ({ decisions: [wrongNoul], usage: adapterUsage() }))
    const noulError = await captureError(
      new SheikhDecisionEngine({ adapter: noulAdapter }).decide({
        state: 'État', questions: [{ kind: 'noul', id: 'n', prompt: 'Oui ?' }],
      }),
    )
    assert.equal((noulError as { code?: string }).code, 'MALFORMED_RESPONSE')

    // Tolérance 1e-9 : une dérive inférieure est acceptée et normalisée.
    const closeAdapter = new FakeAdapter(() => ({
      decisions: [{ ...validChoice(), confidence: validChoice().confidence + 5e-10 }],
      usage: adapterUsage(),
    }))
    const ok = await new SheikhDecisionEngine({ adapter: closeAdapter }).decide({
      state: 'État', questions: [choiceQuestion],
    })
    assert.equal(ok.decisions[0].confidence, validChoice().confidence)
  })

  it('vérifie le plafond 0,55 du repli JSON et accepte la provenance abstain sans logprobs', async () => {
    const oneHot = [0, 1, 0]
    const fallback = validChoice(oneHot, 'deepseek_fallback_json')
    assert.equal(fallback.confidence, 0.55)
    const validAdapter = new FakeAdapter(() => ({ decisions: [fallback], usage: adapterUsage() }))
    const engine = new SheikhDecisionEngine({ adapter: validAdapter, policy: relaxedPolicy })
    const accepted = await engine.decide({ state: 'État', questions: [choiceQuestion] })
    assert.equal(accepted.decisions[0].source, 'deepseek_fallback_json')
    assert.equal(accepted.decisions[0].confidence, 0.55)
    assert.equal(accepted.decisions[0].recommendation, 'accept')
    assert.equal(accepted.decisions[0].abstainReason, undefined)

    const tooHigh = new FakeAdapter(() => ({
      decisions: [{ ...fallback, confidence: 0.6 }],
      usage: adapterUsage(),
    }))
    const highError = await captureError(
      new SheikhDecisionEngine({ adapter: tooHigh, policy: relaxedPolicy }).decide({
        state: 'État', questions: [choiceQuestion],
      }),
    )
    assert.equal((highError as { code?: string }).code, 'MALFORMED_RESPONSE')

    const abstain: ChoiceDecision = {
      ...validChoice([1 / 3, 1 / 3, 1 / 3], 'deepseek_abstain_no_logprobs'),
      answer: 'A', coveredMass: 0, confidence: 0,
      normalizedEntropy: 1, entropyBand: 'very_uncertain', margin: 0, ratio: 1,
    }
    const abstainAdapter = new FakeAdapter(() => ({ decisions: [abstain], usage: adapterUsage() }))
    const abstained = await new SheikhDecisionEngine({ adapter: abstainAdapter }).decide({
      state: 'État', questions: [choiceQuestion],
    })
    assert.equal(abstained.decisions[0].source, 'deepseek_abstain_no_logprobs')
    assert.equal(abstained.decisions[0].recommendation, 'abstain')
    assert.equal(abstained.decisions[0].abstainReason, 'LOW_COVERED_MASS')
  })

  it('applique la même validation complète aux règles déterministes', async () => {
    const base = deterministicChoice(choiceQuestion, 'A')
    for (const tampered of [
      { ...base, confidence: 0.5 },
      { ...base, ratio: 1 },
      { ...base, normalizedEntropy: Number.NaN },
      { ...base, coveredMass: 1.1 },
      { ...base, answer: 'B', confidence: 0.5 },
      { ...base, kind: 'noul' },
    ]) {
      const engine = new SheikhDecisionEngine({
        deterministicRules: [() => tampered as unknown as Decision],
      })
      const error = await captureError(engine.decide({
        state: 'État', questions: [choiceQuestion],
      }))
      assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE')
    }
    const validEngine = new SheikhDecisionEngine({ deterministicRules: [() => base] })
    const ok = await validEngine.decide({ state: 'État', questions: [choiceQuestion] })
    assert.equal(ok.decisions[0].recommendation, 'accept')
    assert.equal(ok.usage.deterministicHits, 1)
    assert.equal(ok.usage.apiCalls, 0)
  })
})

describe('SDE v1.1 — cache décisionnel LRU intégré au moteur', () => {
  it('retourne cacheHit:true, zéro appel API et recompute la politique sur hit', async () => {
    const cache = new InMemoryDecisionCache({ maxEntries: 16, ttlMs: 60_000 })
    const adapter = new FakeAdapter(() => ({
      decisions: [validChoice()],
      usage: adapterUsage({ apiCalls: 1, adaptiveDebiasTriggered: 0, promptTokens: 10, cacheMissTokens: 10, completionTokens: 1 }),
    }))
    const relaxed = new SheikhDecisionEngine({ adapter, cache, policy: relaxedPolicy })
    const request = { state: 'État caché', questions: [choiceQuestion] }
    const first = await relaxed.decide(request)
    assert.equal(adapter.calls, 1)
    assert.equal(first.decisions[0].cacheHit, undefined)
    assert.equal(first.usage.apiCalls, 1)
    assert.equal(first.usage.cacheHits, 0)

    const second = await relaxed.decide(request)
    assert.equal(adapter.calls, 1, 'aucun nouvel appel réseau sur hit')
    assert.equal(second.decisions[0].cacheHit, true)
    assert.equal(second.usage.apiCalls, 0)
    assert.equal(second.usage.cacheHits, 1)
    assert.equal(second.usage.estimatedCostUsdOffPeak, 0)
    assert.equal(second.usage.estimatedCostUsdPeak, 0)
    assert.equal(second.decisions[0].recommendation, 'accept')

    // Même clé (seuils non inclus dans la clé) : la politique plus stricte est réappliquée.
    const strict = new SheikhDecisionEngine({
      adapter, cache, policy: { ...relaxedPolicy, minConfidence: 0.99 },
    })
    const third = await strict.decide(request)
    assert.equal(adapter.calls, 1)
    assert.equal(third.decisions[0].cacheHit, true)
    assert.equal(third.decisions[0].recommendation, 'escalate')
    assert.equal(third.decisions[0].abstainReason, 'LOW_CONFIDENCE')
  })

  it('sépare les entrées par état, température effective, debias et rubrique', async () => {
    const cache = new InMemoryDecisionCache()
    const adapter = new FakeAdapter((questions) => ({
      decisions: questions.map((question) => (
        question.kind === 'choice' ? validChoice([0.7, 0.2, 0.1]) : validNoul()
      )),
      usage: adapterUsage(),
    }))
    const engine = new SheikhDecisionEngine({ adapter, cache, policy: relaxedPolicy })
    const q = choiceQuestion
    await engine.decide({ state: 'État A', questions: [q] })
    await engine.decide({ state: 'État B', questions: [q] })
    assert.equal(adapter.calls, 2, 'état différent')
    await engine.decide({ state: 'État A', questions: [q], policy: { temperature: 1.5 } })
    assert.equal(adapter.calls, 3, 'température différente')
    await engine.decide({ state: 'État A', questions: [{ ...q, debias: 'auto' }] })
    assert.equal(adapter.calls, 4, 'debias différent')
    await engine.decide({ state: 'État A', questions: [q] })
    assert.equal(adapter.calls, 4, 'entrée d’origine toujours en cache')
  })

  it('ne met en cache que les questions envoyées à l’adaptateur et fusionne les hits partiels', async () => {
    const cache = new InMemoryDecisionCache()
    const adapter = new FakeAdapter((questions) => ({
      decisions: questions.map((question) => (
        question.kind === 'choice' ? validChoice([0.7, 0.2, 0.1]) : validNoul()
      )),
      usage: adapterUsage({ apiCalls: questions.length }),
    }))
    const engine = new SheikhDecisionEngine({ adapter, cache, policy: relaxedPolicy })
    const localNoul: DecisionQuestion = { kind: 'noul', id: 'local', prompt: 'Local ?' }
    const choiceQ: DecisionQuestion = { ...choiceQuestion, id: 'c' }
    const otherNoul: DecisionQuestion = { kind: 'noul', id: 'n', prompt: 'Oui ?' }
    const ruleEngine = new SheikhDecisionEngine({
      adapter,
      cache,
      policy: relaxedPolicy,
      deterministicRules: [(question) => question.id === 'local' ? { ...validNoul([1, 0]), source: 'deterministic', id: 'local', prompt: question.prompt } : null],
    })
    // Première requête : seule la question choice est mise en cache.
    const first = await ruleEngine.decide({ state: 'État mixte', questions: [localNoul, choiceQ] })
    assert.equal(adapter.calls, 1)
    assert.deepEqual(adapter.receivedIds[0], ['c'])
    assert.equal(first.usage.deterministicHits, 1)
    assert.equal(first.usage.cacheHits, 0)

    // Deuxième requête : choice vient du cache, la nouvelle noul part à l'adaptateur.
    const second = await ruleEngine.decide({ state: 'État mixte', questions: [localNoul, choiceQ, otherNoul] })
    assert.equal(adapter.calls, 2)
    assert.deepEqual(adapter.receivedIds[1], ['n'])
    assert.equal(second.usage.deterministicHits, 1)
    assert.equal(second.usage.cacheHits, 1)
    assert.equal(second.usage.apiCalls, 1)
    assert.equal(second.decisions[0].source, 'deterministic')
    assert.equal(second.decisions[0].cacheHit, undefined)
    assert.equal(second.decisions[1].cacheHit, true)
    assert.equal(second.decisions[2].cacheHit, undefined)
    assert.deepEqual(second.decisions.map((decision) => decision.id), ['local', 'c', 'n'])

    // Réponse entièrement en cache : aucun appel, adaptateur inchangé.
    const third = await engine.decide({ state: 'État mixte', questions: [choiceQ] })
    assert.equal(third.usage.apiCalls, 0)
    assert.equal(third.usage.cacheHits, 1)
    assert.equal(adapter.calls, 2)
  })

  it('propage adaptiveDebiasTriggered de l’adaptateur dans SdeUsageSummary', async () => {
    const adapter = new FakeAdapter(() => ({
      decisions: [{ ...validChoice(), adaptiveDebiasTriggered: true }],
      usage: adapterUsage({ apiCalls: 2, adaptiveDebiasTriggered: 1 }),
    }))
    const engine = new SheikhDecisionEngine({ adapter, policy: relaxedPolicy })
    const response = await engine.decide({ state: 'État', questions: [choiceQuestion] })
    assert.equal(response.usage.adaptiveDebiasTriggered, 1)
    assert.equal((response.decisions[0] as ChoiceDecision).adaptiveDebiasTriggered, true)
    assert.equal(response.policy.temperature, DEFAULT_POLICY.temperature)
    assert.equal(typeof resolvePolicy().temperatureByKind, 'object')
  })

  it('accepte un adaptateur tiers sans adaptiveDebiasTriggered en le comptant à 0', async () => {
    const legacyUsage = {
      promptTokens: 10, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 10, apiCalls: 1,
    } as unknown as AdapterUsage
    const adapter = new FakeAdapter(() => ({
      decisions: [validChoice()],
      usage: legacyUsage,
    }))
    const engine = new SheikhDecisionEngine({ adapter, policy: relaxedPolicy })
    const response = await engine.decide({ state: 'État', questions: [choiceQuestion] })
    assert.equal(response.usage.adaptiveDebiasTriggered, 0)
    assert.equal(response.decisions[0].recommendation, 'accept')
  })

  it('scope le cache par modèle et endpoint : aucune décision croisée sur cache partagé', async () => {
    const cache = new InMemoryDecisionCache()
    let callsA = 0
    let callsB = 0
    const adapterA = {
      rubricHash: 'same-rubric-hash',
      cacheScope: 'scope-model-endpoint-a',
      decide: async (): Promise<AdapterBatchResult> => {
        callsA += 1
        return { decisions: [validChoice([0.7, 0.2, 0.1])], usage: adapterUsage() }
      },
    }
    const adapterB = {
      rubricHash: 'same-rubric-hash',
      cacheScope: 'scope-model-endpoint-b',
      decide: async (): Promise<AdapterBatchResult> => {
        callsB += 1
        return { decisions: [validChoice([0.2, 0.7, 0.1])], usage: adapterUsage() }
      },
    }
    const request = { state: 'Même état', questions: [choiceQuestion] }
    const engineA = new SheikhDecisionEngine({ adapter: adapterA, cache, policy: relaxedPolicy })
    const engineB = new SheikhDecisionEngine({ adapter: adapterB, cache, policy: relaxedPolicy })
    const firstA = await engineA.decide(request)
    const firstB = await engineB.decide(request)
    assert.equal(callsA, 1)
    assert.equal(callsB, 1)
    assert.equal(firstB.decisions[0].cacheHit, undefined, 'aucun hit croisé depuis un autre modèle/endpoint')
    assert.equal((firstB.decisions[0] as ChoiceDecision).answer, 'B')
    assert.equal((firstA.decisions[0] as ChoiceDecision).answer, 'A')
    const secondA = await engineA.decide(request)
    assert.equal(secondA.decisions[0].cacheHit, true)
    assert.equal((secondA.decisions[0] as ChoiceDecision).answer, 'A')
    assert.equal(callsA, 1)
    assert.equal(callsB, 1)
  })
})
