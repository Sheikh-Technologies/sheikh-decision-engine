import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  createDeterministicRule,
  deterministicChoice,
  deterministicNoul,
  deterministicScore,
} from '../src/deterministic.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import {
  choiceConfidence,
  entropyBand,
  marginAndRatio,
  normalizedEntropy,
  noulConfidence,
} from '../src/math.ts'
import { evaluatePolicy, resolvePolicy } from '../src/policy.ts'
import {
  DEFAULT_POLICY,
  SdeError,
  type AdapterBatchResult,
  type AdapterContext,
  type ChoiceDecision,
  type ChoiceQuestion,
  type Decision,
  type DecisionAdapter,
  type DecisionQuestion,
  type NoulDecision,
  type SdeErrorCode,
  type SdeUsageSummary,
} from '../src/types.ts'
import { captureError, close } from './helpers.ts'

function isCode(code: SdeErrorCode): (error: unknown) => boolean {
  return (error) => error instanceof SdeError && error.code === code
}

function usage(overrides: Partial<SdeUsageSummary> = {}): SdeUsageSummary {
  return {
    promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0,
    apiCalls: 0, deterministicHits: 0, cacheHits: 0, adaptiveDebiasTriggered: 0,
    estimatedCostUsdOffPeak: 0, estimatedCostUsdPeak: 0,
    costStatus: 'zero_local', reservedCostUsd: 0, lostAttempts: 0,
    ...overrides,
  }
}

class FakeAdapter implements DecisionAdapter {
  readonly calls: Array<{ questions: readonly DecisionQuestion[]; context: AdapterContext }> = []
  private readonly handler: (
    questions: readonly DecisionQuestion[],
    context: AdapterContext,
  ) => Promise<AdapterBatchResult> | AdapterBatchResult

  constructor(
    handler: (questions: readonly DecisionQuestion[], context: AdapterContext) => Promise<AdapterBatchResult> | AdapterBatchResult,
  ) {
    this.handler = handler
  }

  async decide(questions: readonly DecisionQuestion[], context: AdapterContext): Promise<AdapterBatchResult> {
    this.calls.push({ questions, context })
    return await this.handler(questions, context)
  }
}

function choiceDecision(question: ChoiceQuestion, probabilities: number[], source: Decision['source'] = 'deepseek_logprobs'): ChoiceDecision {
  const entropy = normalizedEntropy(probabilities)
  const extremes = marginAndRatio(probabilities)
  const index = probabilities.indexOf(Math.max(...probabilities))
  return {
    kind: 'choice', id: question.id, prompt: question.prompt, options: [...question.options],
    answer: question.options[index], probabilities, confidence: choiceConfidence(probabilities),
    normalizedEntropy: entropy, entropyBand: entropyBand(entropy), margin: extremes.margin,
    ratio: extremes.ratio, coveredMass: 1, source, recommendation: 'abstain', abstainReason: 'LOW_MARGIN',
  }
}

function noulDecisionFrom(question: DecisionQuestion, probabilities: number[]): NoulDecision {
  const entropy = normalizedEntropy(probabilities)
  const extremes = marginAndRatio(probabilities)
  return {
    kind: 'noul', id: question.id, prompt: question.prompt, probabilities: [probabilities[0], probabilities[1]],
    answer: probabilities[0] >= 0.5, confidence: noulConfidence(probabilities[0]),
    normalizedEntropy: entropy, entropyBand: entropyBand(entropy), margin: extremes.margin,
    ratio: extremes.ratio, coveredMass: 1, source: 'deepseek_logprobs', recommendation: 'accept',
  }
}

const relaxed = { minConfidence: 0.5, maxNormalizedEntropy: 0.85, minMargin: 0.1, minCoveredMass: 0.5 }

describe('SDE engine — Étage 0, fusion et usage', () => {
  it('résout les trois primitives en Étage 0 sans appeler l’adaptateur', async () => {
    const adapter = new FakeAdapter(() => {
      throw new Error('l’adaptateur ne doit jamais être appelé')
    })
    const rule = createDeterministicRule(
      () => true,
      (question) => question.kind === 'noul' ? true : question.kind === 'choice' ? 'B' : 3,
    )
    const engine = new SheikhDecisionEngine({ adapter, deterministicRules: [rule] })
    const response = await engine.decide({
      state: 'Salut',
      questions: [
        { kind: 'noul', id: 'n', prompt: 'Question ?' },
        { kind: 'choice', id: 'c', prompt: 'Choix ?', options: ['A', 'B'] },
        { kind: 'score', id: 's', prompt: 'Score ?', scale: 5 },
      ],
    })
    assert.equal(adapter.calls.length, 0)
    assert.deepEqual(response.decisions.map((decision) => decision.source), ['deterministic', 'deterministic', 'deterministic'])
    assert.deepEqual(response.decisions.map((decision) => decision.recommendation), ['accept', 'accept', 'accept'])
    for (const decision of response.decisions) {
      assert.equal(decision.confidence, 1)
      assert.equal(decision.normalizedEntropy, 0)
      assert.equal(decision.entropyBand, 'clear')
      assert.equal(decision.coveredMass, 1)
      assert.equal(decision.abstainReason, undefined)
    }
    assert.equal(response.decisions[0].kind === 'noul' ? response.decisions[0].answer : null, true)
    assert.equal(response.decisions[1].kind === 'choice' ? response.decisions[1].answer : null, 'B')
    assert.equal(response.decisions[2].kind === 'score' ? response.decisions[2].roundedScore : null, 3)
    assert.deepEqual(response.usage, usage({ deterministicHits: 3 }))
    assert.deepEqual(response.policy, DEFAULT_POLICY)
    assert.ok(Number.isFinite(response.latencyMs) && response.latencyMs >= 0)
  })

  it('n’envoie que les questions restantes, préserve l’ordre et calcule les coûts officiels', async () => {
    const q1: DecisionQuestion = { kind: 'noul', id: 'q1', prompt: 'Local ?' }
    const q2: DecisionQuestion = { kind: 'choice', id: 'q2', prompt: 'Domaine ?', options: ['Alpha', 'Beta', 'Gamma'] }
    const q3: DecisionQuestion = { kind: 'noul', id: 'q3', prompt: 'Injection ?' }
    const q4: DecisionQuestion = { kind: 'score', id: 'q4', prompt: 'Complexité ?', scale: 5 }
    const questions: DecisionQuestion[] = [q1, q2, q3, q4]
    const adapter = new FakeAdapter((received, context) => {
      assert.deepEqual(received.map((question) => question.id), ['q2', 'q3'])
      assert.equal(context.state, 'État mixte')
      assert.equal(context.policy.minConfidence, 0.5)
      return {
        decisions: [
          choiceDecision(q2, [0.7, 0.2, 0.1]), // recommandation 'abstain' volontairement périmée
          noulDecisionFrom(q3, [0.8, 0.2]),
        ],
        usage: {
          promptTokens: 2_000_000, completionTokens: 1_000_000,
          cacheHitTokens: 1_000_000, cacheMissTokens: 1_000_000, apiCalls: 2, adaptiveDebiasTriggered: 0,
        },
      }
    })
    const engine = new SheikhDecisionEngine({
      adapter,
      policy: relaxed,
      deterministicRules: [
        createDeterministicRule(
          (question) => question.id === 'q1',
          (question) => question.kind === 'noul' ? deterministicNoul(question, true).answer : false,
        ),
        createDeterministicRule(
          (question) => question.id === 'q4',
          (question) => question.kind === 'score' ? deterministicScore(question, 2).roundedScore : 0,
        ),
      ],
    })
    const response = await engine.decide({ state: 'État mixte', questions })
    assert.equal(adapter.calls.length, 1)
    assert.deepEqual(response.decisions.map((decision) => decision.id), ['q1', 'q2', 'q3', 'q4'])
    assert.deepEqual(response.decisions.map((decision) => decision.source), [
      'deterministic', 'deepseek_logprobs', 'deepseek_logprobs', 'deterministic',
    ])
    const second = response.decisions[1]
    assert.equal(second.recommendation, 'accept')
    assert.equal(second.abstainReason, undefined)
    assert.equal(second.kind === 'choice' ? second.answer : null, 'Alpha')
    // q1 déterministe + q2/q3 acceptés + q4 déterministe.
    assert.deepEqual(response.decisions.map((decision) => decision.recommendation), ['accept', 'accept', 'accept', 'accept'])
    assert.deepEqual(response.usage, usage({
      promptTokens: 2_000_000,
      completionTokens: 1_000_000,
      cacheHitTokens: 1_000_000,
      cacheMissTokens: 1_000_000,
      apiCalls: 2,
      deterministicHits: 2,
      cacheHits: 0,
      adaptiveDebiasTriggered: 0,
      // Off-peak : 1M*0,003 + 1M*0,15 + 1M*0,60 = 0,753 $ ; peak : 1M*0,006 + 1M*0,30 + 1M*1,20 = 1,506 $.
      estimatedCostUsdOffPeak: 0.753,
      estimatedCostUsdPeak: 1.506,
      costStatus: 'known',
      reservedCostUsd: 0,
      lostAttempts: 0,
    }))
  })

  it('applique la politique de la requête avant celle du moteur et recalcule la recommandation', async () => {
    const q2: ChoiceQuestion = { kind: 'choice', id: 'q2', prompt: 'Domaine ?', options: ['Alpha', 'Beta', 'Gamma'] }
    const adapter = new FakeAdapter(() => ({
      decisions: [choiceDecision(q2, [0.7, 0.2, 0.1])],
      usage: { promptTokens: 10, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 10, apiCalls: 1, adaptiveDebiasTriggered: 0 },
    }))
    const engine = new SheikhDecisionEngine({ adapter, policy: relaxed })
    const response = await engine.decide({
      state: 'État',
      questions: [q2],
      policy: { minConfidence: 0.9 },
    })
    assert.equal(response.policy.minConfidence, 0.9)
    close(response.decisions[0].confidence, 0.55, 1e-12)
    assert.equal(response.decisions[0].recommendation, 'escalate')
    assert.equal(response.decisions[0].abstainReason, 'LOW_CONFIDENCE')
    assert.equal(adapter.calls[0].context.policy.minConfidence, 0.9)
  })

  it('sans adaptateur configuré, l’Étage 0 fonctionne et le reste lève NOT_CONFIGURED', async () => {
    const engine = new SheikhDecisionEngine({
      deterministicRules: [createDeterministicRule((question) => question.id === 'local', () => true)],
    })
    const local = await engine.decide({
      state: 'Bonjour',
      questions: [{ kind: 'noul', id: 'local', prompt: 'Salutation ?' }],
    })
    assert.equal(local.usage.deterministicHits, 1)
    const error = await captureError(engine.decide({
      state: 'Question en ligne',
      questions: [{ kind: 'noul', id: 'online', prompt: 'Faut-il appeler l’API ?' }],
    }))
    assert.equal(error.code, 'NOT_CONFIGURED')
  })
})

describe('SDE engine — politique fail-closed et validation défensive', () => {
  it('applique les seuils dans l’ordre et bascule escalate/abstain', () => {
    const base = { confidence: 0.9, normalizedEntropy: 0.1, margin: 0.5, coveredMass: 1 }
    const policy = resolvePolicy()
    assert.deepEqual(evaluatePolicy(base, policy), { recommendation: 'accept' })
    assert.deepEqual(evaluatePolicy({ ...base, coveredMass: 0.49 }, policy), { recommendation: 'escalate', abstainReason: 'LOW_COVERED_MASS' })
    assert.deepEqual(evaluatePolicy({ ...base, confidence: 0.59 }, policy), { recommendation: 'escalate', abstainReason: 'LOW_CONFIDENCE' })
    assert.deepEqual(evaluatePolicy({ ...base, normalizedEntropy: 0.51 }, policy), { recommendation: 'escalate', abstainReason: 'HIGH_ENTROPY' })
    assert.deepEqual(evaluatePolicy({ ...base, margin: 0.14 }, policy), { recommendation: 'escalate', abstainReason: 'LOW_MARGIN' })
    assert.deepEqual(
      evaluatePolicy({ ...base, coveredMass: 0, confidence: 0 }, policy),
      { recommendation: 'escalate', abstainReason: 'LOW_COVERED_MASS' },
    )
    const abstainPolicy = resolvePolicy({ escalateOnUncertain: false })
    assert.deepEqual(
      evaluatePolicy({ ...base, margin: 0.14 }, abstainPolicy),
      { recommendation: 'abstain', abstainReason: 'LOW_MARGIN' },
    )
  })

  it('rejette les politiques invalides et les requêtes invalides', async () => {
    const engine = new SheikhDecisionEngine()
    const validQuestion: DecisionQuestion = { kind: 'noul', id: 'n', prompt: 'Question ?' }
    await assert.rejects(
      engine.decide({ state: '   ', questions: [validQuestion] }),
      isCode('INVALID_INPUT'),
    )
    for (const policy of [
      { temperature: 0 },
      { temperature: 11 },
      { minConfidence: 1.1 },
      { maxNormalizedEntropy: -0.1 },
      { minCoveredMass: 2 },
      { minMargin: Number.NaN },
      { escalateOnUncertain: 'oui' as unknown as boolean },
    ]) {
      const invalidEngine = new SheikhDecisionEngine({ policy })
      await assert.rejects(
        invalidEngine.decide({ state: 'État', questions: [validQuestion] }),
        isCode('INVALID_INPUT'),
      )
    }
  })

  it('refuse toute sortie d’adaptateur incohérente (id, kind, count, métriques, probabilités, usage)', async () => {
    const question: ChoiceQuestion = { kind: 'choice', id: 'c', prompt: 'Choix', options: ['A', 'B'] }
    const valid: ChoiceDecision = { ...choiceDecision(question, [0.7, 0.3]), recommendation: 'accept' }
    const invalidUsages = [
      { promptTokens: -1, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 0, adaptiveDebiasTriggered: 0 },
      { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1.5, adaptiveDebiasTriggered: 0 },
      { promptTokens: Number.NaN, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 },
    ]
    const cases: Array<{ decisions: Decision[]; usage: unknown }> = [
      { decisions: [{ ...valid, id: 'autre' }], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [{ ...valid, kind: 'noul' } as unknown as Decision], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [{ ...valid, confidence: Number.NaN }], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [{ ...valid, coveredMass: 1.2 }], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [{ ...valid, probabilities: [0.9, 0.3] }], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [{ ...valid, source: 'deterministic' }], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 } },
      { decisions: [valid], usage: invalidUsages[0] },
      { decisions: [valid], usage: invalidUsages[1] },
      { decisions: [valid], usage: invalidUsages[2] },
    ]
    for (const [index, testCase] of cases.entries()) {
      const adapter = new FakeAdapter(() => testCase as unknown as AdapterBatchResult)
      const engine = new SheikhDecisionEngine({ adapter })
      const error = await captureError(engine.decide({ state: 'État', questions: [question] }))
      assert.equal(error.code, 'MALFORMED_RESPONSE', `cas ${index}`)
    }
    // Cas valide de contrôle : la recommandation 'accept' de l'adaptateur est ignorée
    // et la politique par défaut escalade une confiance de 0,50.
    const lowConfidence = new FakeAdapter(() => ({
      decisions: [choiceDecision(question, [0.6, 0.4])],
      usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 1, adaptiveDebiasTriggered: 0 },
    }))
    const engine = new SheikhDecisionEngine({ adapter: lowConfidence })
    const response = await engine.decide({ state: 'État', questions: [question] })
    assert.equal(response.decisions[0].recommendation, 'escalate')
    assert.equal(response.decisions[0].abstainReason, 'LOW_CONFIDENCE')
  })

  it('encapsule les erreurs brutes d’un adaptateur sans laisser fuiter leur message', async () => {
    const question: DecisionQuestion = { kind: 'noul', id: 'n', prompt: 'Question ?' }
    const secret = 'SECRET-CLIENT-DANS-LE-MESSAGE'
    const raw = new SheikhDecisionEngine({
      adapter: new FakeAdapter(() => {
        throw new Error(secret)
      }),
    })
    const rawError = await captureError(raw.decide({ state: 'État', questions: [question] }))
    assert.equal(rawError.code, 'UPSTREAM_FAILED')
    assert.ok(!rawError.message.includes(secret))

    const typed = new SheikhDecisionEngine({
      adapter: new FakeAdapter(() => {
        throw new SdeError('TIMEOUT')
      }),
    })
    const typedError = await captureError(typed.decide({ state: 'État', questions: [question] }))
    assert.equal(typedError.code, 'TIMEOUT')
  })

  it('une règle déterministe qui renvoie une décision incohérente échoue fermé', async () => {
    const engine = new SheikhDecisionEngine({
      deterministicRules: [() => deterministicChoice(
        { kind: 'choice', id: 'autre', prompt: 'Autre', options: ['A', 'B'] }, 'A',
      )],
    })
    const error = await captureError(engine.decide({
      state: 'État',
      questions: [{ kind: 'noul', id: 'n', prompt: 'Question ?' }],
    }))
    assert.equal(error.code, 'MALFORMED_RESPONSE')
    close(resolvePolicy().minConfidence, 0.6)
  })
})
