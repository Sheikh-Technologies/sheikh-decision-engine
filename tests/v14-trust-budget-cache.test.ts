import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { AnthropicAdapter } from '../src/anthropic-adapter.ts'
import {
  extractMaxOutputTokens,
  formatFrenchCostLabel,
  PessimisticBudgetGuard,
} from '../src/budget.ts'
import { buildIsolatedCacheKey, InMemoryDecisionCache } from '../src/cache.ts'
import { DeepSeekAdapter } from '../src/deepseek-adapter.ts'
import { deterministicChoice } from '../src/deterministic.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import { FailoverDecisionAdapter, NON_FAILOVER_CODES } from '../src/failover-adapter.ts'
import { createDecisionEngine } from '../src/factory.ts'
import {
  OPENAI_COMPATIBLE_PRESETS,
  OpenAICompatibleAdapter,
  RETIRED_OPENAI_MODELS,
} from '../src/openai-compatible-adapter.ts'
import { resolvePolicy } from '../src/policy.ts'
import {
  OPENAI_MODEL_RATES,
  SdeError,
  type DecisionAdapter,
  type DecisionQuestion,
  type TrustPolicy,
} from '../src/types.ts'
import { captureError, close, parseBody, responseWithLogprobs } from './helpers.ts'

const ln = (v: number): number => Math.log(v)
const YES_NO = [['Y', ln(0.95)], ['N', ln(0.05)]] as const
const CHOICE_AB = [['A', ln(0.95)], ['B', ln(0.05)]] as const

const noulQ = (id = 'n'): DecisionQuestion => ({ kind: 'noul', id, prompt: 'Oui ?' })
const choiceQ = (id = 'c', options: readonly string[] = ['A', 'B']): DecisionQuestion => ({
  kind: 'choice', id, prompt: 'Choisis.', options, debias: 'none',
})

function isCode(code: string): (error: unknown) => boolean {
  return (error: unknown) => error instanceof SdeError && error.code === code
}

function responseWithoutUsage(top: readonly (readonly [string, number])[] = YES_NO): Response {
  return new Response(JSON.stringify({
    choices: [{
      message: { role: 'assistant', content: '' },
      logprobs: {
        content: [{
          token: top[0][0],
          logprob: top[0][1],
          top_logprobs: top.map(([token, logprob]) => ({ token, logprob })),
        }],
      },
    }],
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })
}

describe('SDE v1.4 — profil OpenAI officiel (gpt-6-luna) et aucun tarif hérité', () => {
  it('utilise gpt-6-luna, max_completion_tokens, reasoning_effort: none et omet temperature/stop/n par défaut', async () => {
    assert.equal(OPENAI_COMPATIBLE_PRESETS.openai.defaultModel, 'gpt-6-luna')
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'test-key',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return responseWithLogprobs(CHOICE_AB)
      },
    })
    assert.equal(adapter.model, 'gpt-6-luna')
    assert.deepEqual(adapter.costRates, OPENAI_MODEL_RATES['gpt-6-luna'])
    assert.equal(adapter.modelProfile?.maxTokensField, 'max_completion_tokens')
    assert.equal(adapter.modelProfile?.supportsLogprobs, 'unverified')

    await adapter.decide([choiceQ()], { state: 'Dossier simple', policy: resolvePolicy() })
    const body = bodies[0]
    assert.equal(body.model, 'gpt-6-luna')
    assert.equal(body.max_completion_tokens, 1)
    assert.equal('max_tokens' in body, false)
    assert.equal(body.reasoning_effort, 'none')
    assert.equal('temperature' in body, false)
    assert.equal('stop' in body, false)
    assert.equal('n' in body, false)
    assert.equal(body.logprobs, true)
    assert.equal(body.top_logprobs, 20)
    assert.equal(body.stream, false)
  })

  it('batch multi et fallback JSON OpenAI utilisent max_completion_tokens', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'test-key',
      batchMode: 'multi',
      fallbackMode: 'json',
      fetch: async (_url, init) => {
        const b = parseBody(init)
        bodies.push(b)
        if (bodies.length === 1) return responseWithLogprobs(null)
        return new Response(JSON.stringify({
          choices: [{ message: { content: '{"answer":"Y"}' } }],
          usage: { prompt_tokens: 10, completion_tokens: 2 },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      },
    })
    await adapter.decide([noulQ('q1'), noulQ('q2')], { state: 'Test batch', policy: resolvePolicy() })
    assert.equal(bodies[0].max_completion_tokens, 16)
    assert.equal('max_tokens' in bodies[0], false)
    // Fallback JSON pour q1 utilise aussi max_completion_tokens: 48.
    const fallbackBody = bodies.find((b) => 'response_format' in b)
    assert.ok(fallbackBody)
    assert.equal(fallbackBody.max_completion_tokens, 48)
    assert.equal('max_tokens' in fallbackBody, false)
    assert.equal('temperature' in fallbackBody, false)
  })

  it('refuse les modèles OpenAI retirés (gpt-5-nano, gpt-4.1-nano, gpt-5, o3)', () => {
    for (const model of ['gpt-5-nano', 'gpt-4.1-nano', 'gpt-5', 'o3']) {
      assert.equal(RETIRED_OPENAI_MODELS.has(model), true)
      assert.throws(
        () => new OpenAICompatibleAdapter({ provider: 'openai', apiKey: 'k', model }),
        isCode('MODEL_FORBIDDEN'),
        model,
      )
    }
  })

  it('n’hérite jamais les tarifs d’un modèle différent (OpenAI, DeepSeek, Anthropic, Kimi)', async () => {
    const unknownOpenai = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      model: 'gpt-future-unknown',
    })
    assert.equal(unknownOpenai.costRates, undefined)

    const sol = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      model: 'gpt-6.2-sol',
      samplingTemperature: 0.7,
      fetch: async (_url, init) => {
        const body = parseBody(init)
        assert.equal('temperature' in body, false, 'gpt-6.2-sol ne doit pas recevoir temperature')
        return responseWithLogprobs(YES_NO)
      },
    })
    assert.deepEqual(sol.costRates, OPENAI_MODEL_RATES['gpt-6.2-sol'])
    await sol.decide([noulQ()], { state: 's', policy: resolvePolicy() })

    const otherDs = new DeepSeekAdapter({ apiKey: 'k', model: 'deepseek-autre' })
    assert.equal(otherDs.costRates, undefined)

    const otherAnthropic = new AnthropicAdapter({ apiKey: 'k', model: 'claude-autre' })
    assert.equal(otherAnthropic.costRates, undefined)

    const otherKimi = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', model: 'kimi-autre' })
    assert.equal(otherKimi.costRates, undefined)

    // Sans plafond, un modèle sans tarif retourne costStatus: 'unknown' et null (jamais 0 USD).
    const unknownEngine = createDecisionEngine({
      provider: 'openrouter',
      apiKey: 'k',
      model: 'vendor/unknown-model',
      fetch: async () => responseWithLogprobs(YES_NO),
    })
    const res = await unknownEngine.decide({ state: 'Texte', questions: [noulQ()] })
    assert.equal(res.usage.costStatus, 'unknown')
    assert.equal(res.usage.estimatedCostUsdPeak, null)
    assert.equal(res.usage.estimatedCostUsdOffPeak, null)
  })
})

describe('SDE v1.4 — budget pessimiste commun, réponse perdue, concurrence et refus sans bascule', () => {
  it('lit max_completion_tokens ou max_tokens et bloque tarif inconnu sous plafond avec 0 appel réseau', async () => {
    assert.equal(extractMaxOutputTokens({ max_completion_tokens: 42 }), 42)
    assert.equal(extractMaxOutputTokens({ max_tokens: 17, max_completion_tokens: 9 }), 9)
    assert.equal(extractMaxOutputTokens({}), null)

    const guard = new PessimisticBudgetGuard({ maxUsd: 0.01 })
    assert.throws(() => guard.reserve({ max_completion_tokens: 10 }, undefined), isCode('COST_UNKNOWN'))
    assert.equal(guard.unknownCostSeen, true)
    assert.equal(guard.attempts, 0)

    let calls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      model: 'gpt-future-no-rate',
      apiKey: 'k',
      maxCostUsd: 0.05,
      fetch: async () => {
        calls += 1
        return responseWithLogprobs(YES_NO)
      },
    })
    const error = await captureError(engine.decide({ state: 'Dossier', questions: [noulQ()] }))
    assert.equal((error as SdeError).code, 'COST_UNKNOWN')
    assert.equal(calls, 0)
  })

  it('garde la réservation bloquée sur timeout/erreur/réponse sans usage et bloque retry ou secours hors budget', async () => {
    assert.ok(NON_FAILOVER_CODES.has('BUDGET_EXCEEDED'))
    assert.ok(NON_FAILOVER_CODES.has('COST_UNKNOWN'))
    assert.ok(NON_FAILOVER_CODES.has('MODEL_FORBIDDEN'))
    assert.ok(NON_FAILOVER_CODES.has('DATA_CLASS_FORBIDDEN'))

    // 1. Timeout primaire suivi d'un secours plus cher : la réservation primaire reste bloquée.
    let primaryCalls = 0
    let secondaryCalls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k1',
      timeoutMs: 15,
      maxRetries: 0,
      maxCostUsd: 0.0005,
      fetch: async (_url, init) => {
        primaryCalls += 1
        return await new Promise<Response>((_resolve, reject) => {
          init.signal?.addEventListener('abort', () => reject(init.signal?.reason))
        })
      },
      fallbacks: [{
        provider: 'anthropic',
        apiKey: 'k2',
        maxRetries: 0,
        fetch: async () => {
          secondaryCalls += 1
          throw new Error('ne doit pas être appelé hors budget')
        },
      }],
    })
    const error = await captureError(engine.decide({ state: 'x'.repeat(200), questions: [noulQ()] }))
    assert.equal((error as SdeError).code, 'BUDGET_EXCEEDED')
    assert.equal(primaryCalls, 1)
    assert.equal(secondaryCalls, 0)

    // 2. Réponse HTTP 200 sans objet usage : réservation conservée (lostAttempts === 1, costStatus === 'reserved').
    const noUsageEngine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k',
      maxCostUsd: 0.1,
      fetch: async () => responseWithoutUsage(CHOICE_AB),
    })
    const res = await noUsageEngine.decide({ state: 'Texte court', questions: [choiceQ()] })
    assert.equal(res.usage.costStatus, 'reserved')
    assert.equal(res.usage.lostAttempts, 1)
    assert.ok(res.usage.reservedCostUsd > 0)
    assert.ok((res.usage.estimatedCostUsdPeak ?? 0) >= res.usage.reservedCostUsd)
    assert.ok(formatFrenchCostLabel('reserved', res.usage.estimatedCostUsdPeak, res.usage.reservedCostUsd).includes('réservé'))
  })

  it('empêche tout dépassement sous concurrence (maxConcurrency > 1)', async () => {
    let calls = 0
    // Coût pire cas d'une requête gpt-6-luna ~ (2800 octets)*0.125/1M ≈ 0.00035 USD.
    // Un plafond de 0.00045 USD ne doit autoriser qu'un seul appel sur 4 questions concurrentes.
    const adapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      warmUpPrefixCache: false,
      maxConcurrency: 4,
      maxRetries: 0,
      fetch: async () => {
        calls += 1
        await new Promise((r) => setTimeout(r, 15))
        return responseWithLogprobs(YES_NO)
      },
    })
    const engine = new SheikhDecisionEngine({ adapter, maxCostUsd: 0.00045 })
    const err = await captureError(engine.decide({
      state: 'A',
      questions: [noulQ('q1'), noulQ('q2'), noulQ('q3'), noulQ('q4')],
    }))
    assert.equal((err as SdeError).code, 'BUDGET_EXCEEDED')
    assert.equal(calls, 1, 'une seule tentative réservée de façon synchrone avant await')
  })
})

describe('SDE v1.4 — politique de confiance, cache isolé et API simple française', () => {
  it('bloque modèle ou classe interdits avant envoi et interdit la bascule sur refus', async () => {
    const trust: TrustPolicy = {
      allowedModels: ['gpt-6-luna', 'deepseek-flash'],
      allowedDataClassesByModel: {
        'gpt-6-luna': ['public', 'internal'],
        'deepseek-flash': ['public'],
      },
      defaultDataClass: 'internal',
    }
    let primaryCalls = 0
    let fallbackCalls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k1',
      maxRetries: 0,
      trust,
      fetch: async () => {
        primaryCalls += 1
        return new Response('down', { status: 503 })
      },
      fallbacks: [{
        provider: 'deepseek',
        apiKey: 'k2',
        maxRetries: 0,
        fetch: async () => {
          fallbackCalls += 1
          return responseWithLogprobs(YES_NO)
        },
      }],
    })
    // internal autorisé sur gpt-6-luna (échec 503), mais interdit sur deepseek-flash => DATA_CLASS_FORBIDDEN sans appel secondaire.
    const err = await captureError(engine.decide({ state: 'Interne', questions: [noulQ()], dataClass: 'internal' }))
    assert.equal((err as SdeError).code, 'DATA_CLASS_FORBIDDEN')
    assert.equal(primaryCalls, 1)
    assert.equal(fallbackCalls, 0)

    // Donnée restreinte sans TrustPolicy explicite => refus fail-closed.
    const noTrust = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k1',
      fetch: async () => { throw new Error('ne doit pas être appelé') },
    })
    const restrictedErr = await captureError(noTrust.decide({
      state: 'Confidentiel',
      questions: [noulQ()],
      dataClass: 'restricted',
    }))
    assert.equal((restrictedErr as SdeError).code, 'DATA_CLASS_FORBIDDEN')

    // Modèle absent de allowedModels => MODEL_FORBIDDEN avant envoi.
    const badModel = createDecisionEngine({
      provider: 'kimi',
      apiKey: 'k1',
      trust,
      fetch: async () => { throw new Error('ne doit pas être appelé') },
    })
    const modelErr = await captureError(badModel.decide({
      state: 'Public',
      questions: [noulQ()],
      dataClass: 'internal',
    }))
    assert.equal((modelErr as SdeError).code, 'MODEL_FORBIDDEN')
  })

  it('isole le cache par classe/locataire et le désactive sur isolation incertaine ou failover', async () => {
    const keyPublic = await buildIsolatedCacheKey({
      cacheScope: 's1', modelId: 'gpt-6-luna', dataClass: 'public', tenantId: 't1',
      rubricHash: 'r', state: 'DOC', question: choiceQ(), effectiveTemperature: 1, debias: 'none',
    })
    const keyInternal = await buildIsolatedCacheKey({
      cacheScope: 's1', modelId: 'gpt-6-luna', dataClass: 'internal', tenantId: 't1',
      rubricHash: 'r', state: 'DOC', question: choiceQ(), effectiveTemperature: 1, debias: 'none',
    })
    assert.ok(keyPublic && /^[0-9a-f]{64}$/.test(keyPublic))
    assert.notEqual(keyPublic, keyInternal)
    assert.equal(await buildIsolatedCacheKey({
      cacheScope: 'none', modelId: 'gpt-6-luna', dataClass: 'public', tenantId: 't1',
      rubricHash: 'r', state: 'DOC', question: choiceQ(), effectiveTemperature: 1, debias: 'none',
    }), undefined)
    assert.equal(await buildIsolatedCacheKey({
      cacheScope: 's1', modelId: 'gpt-6-luna', dataClass: 'confidential', tenantId: 'none',
      rubricHash: 'r', state: 'DOC', question: choiceQ(), effectiveTemperature: 1, debias: 'none',
    }), undefined)

    const cache = new InMemoryDecisionCache()
    let calls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k',
      cache,
      fetch: async () => {
        calls += 1
        return responseWithLogprobs(CHOICE_AB)
      },
    })
    await engine.decide({ state: 'Même texte', questions: [choiceQ()], dataClass: 'public', tenantId: 't1' })
    await engine.decide({ state: 'Même texte', questions: [choiceQ()], dataClass: 'internal', tenantId: 't1' })
    await engine.decide({ state: 'Même texte', questions: [choiceQ()], dataClass: 'internal', tenantId: 't2' })
    assert.equal(calls, 3, 'zéro hit croisé entre classes ou locataires')

    // Confidential sans tenantId => cache désactivé (2 appels).
    await engine.decide({ state: 'Secret', questions: [choiceQ()], dataClass: 'confidential' })
    await engine.decide({ state: 'Secret', questions: [choiceQ()], dataClass: 'confidential' })
    assert.equal(calls, 5, 'cache désactivé si confidential sans tenantId')

    // FailoverDecisionAdapter désactive le cache (cacheIsolated = false).
    let foCalls = 0
    const foEngine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k1',
      cache: new InMemoryDecisionCache(),
      fetch: async () => {
        foCalls += 1
        return responseWithLogprobs(CHOICE_AB)
      },
      fallbacks: [{
        provider: 'deepseek',
        apiKey: 'k2',
        fetch: async () => responseWithLogprobs(CHOICE_AB),
      }],
    })
    await foEngine.decide({ state: 'Failover', questions: [choiceQ()], dataClass: 'public', tenantId: 't1' })
    await foEngine.decide({ state: 'Failover', questions: [choiceQ()], dataClass: 'public', tenantId: 't1' })
    assert.equal(foCalls, 2, 'cache désactivé sur FailoverDecisionAdapter')

    // Vérifie la propriété sur la classe.
    const rawFailover = new FailoverDecisionAdapter({
      adapters: [{ decide: async () => ({ decisions: [], usage: { promptTokens: 0, completionTokens: 0, cacheHitTokens: 0, cacheMissTokens: 0, apiCalls: 0, adaptiveDebiasTriggered: 0 } }) } satisfies DecisionAdapter],
    })
    assert.equal(rawFailover.cacheIsolated, false)
  })

  it('decideSimple : résultat français actionnable, règle locale zero_local et sensible toujours À vérifier', async () => {
    const localRule = (q: DecisionQuestion, state: string) => (
      q.kind === 'choice' && state.includes('FACTURE')
        ? deterministicChoice(q, 'Comptabilité')
        : null
    )
    let apiCalls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k',
      deterministicRules: [localRule],
      policy: { minConfidence: 0.5, maxNormalizedEntropy: 0.6, minMargin: 0.1, minCoveredMass: 0.5 },
      fetch: async () => {
        apiCalls += 1
        return responseWithLogprobs(CHOICE_AB)
      },
    })

    // 1. Local déterministe + risque standard => retenu, coût zero_local.
    const localRes = await engine.decideSimple({
      dossier: 'FACTURE #42',
      choix: ['Comptabilité', 'Support'],
      risque: 'standard',
    })
    assert.equal(localRes.statut, 'retenu')
    assert.equal(localRes.label, 'Décision retenue')
    assert.equal(localRes.choix, 'Comptabilité')
    assert.equal(localRes.appels, 0)
    assert.equal(localRes.coutStatut, 'zero_local')
    assert.equal(localRes.coutEstimeUsd, 0)
    assert.ok(localRes.coutLabel.includes('règle locale'))
    assert.equal(apiCalls, 0)

    // 2. Local déterministe MAIS risque sensible => TOUJOURS À vérifier.
    const sensitiveLocal = await engine.decideSimple({
      dossier: 'FACTURE #42',
      choix: ['Comptabilité', 'Support'],
      risque: 'sensible',
    })
    assert.equal(sensitiveLocal.statut, 'a_verifier')
    assert.equal(sensitiveLocal.label, 'À vérifier')
    assert.equal(sensitiveLocal.decision.abstainReason, 'SENSITIVE_RISK')
    assert.notEqual(sensitiveLocal.decision.recommendation, 'accept')

    // 3. Modèle en ligne + risque standard sous plafond => retenu avec coût connu et budget restant.
    const onlineStandard = await engine.decideSimple({
      dossier: 'Demande client ordinaire',
      choix: ['A', 'B'],
      risque: 'standard',
      debias: 'none',
      maxCostUsd: 0.01,
    })
    assert.equal(onlineStandard.statut, 'retenu')
    assert.equal(onlineStandard.coutStatut, 'known')
    assert.equal(onlineStandard.appels, 1)
    assert.ok((onlineStandard.budgetRestantUsd ?? 0) > 0)
    assert.ok((onlineStandard.budgetRestantUsd ?? 1) < 0.01)
    close(onlineStandard.coutEstimeUsd ?? 0, (100 * 0.125 + 1 * 0.5) / 1_000_000, 1e-6)
  })
})

it('une demande ne peut ni augmenter le plafond ni déclasser les données', async () => {
  let calls = 0
  const engine = createDecisionEngine({provider:'openai',apiKey:'demo',maxCostUsd:0.000001,
    defaultDataClass:'public', trust:{defaultDataClass:'internal',allowedModels:['gpt-6-luna'],allowedDataClassesByModel:{'gpt-6-luna':['internal']}}, fetch: async () => { calls++; return responseWithLogprobs(YES_NO) }})
  const request = {state:'Test',questions:[noulQ()],maxCostUsd:1}
  await assert.rejects(engine.decide(request),isCode('BUDGET_EXCEEDED'))
  await assert.rejects(engine.decide({...request,dataClass:'public'}),isCode('DATA_CLASS_FORBIDDEN'))
  assert.equal(calls,0)
})

it('compte tous les jetons malgré un compteur incohérent et ne mélange pas les tarifs', async () => {
  const engine = createDecisionEngine({
    provider: 'openai', apiKey: 'demo', maxCostUsd: 0.1,
    fetch: async () => responseWithLogprobs(YES_NO, { usage: {
      prompt_tokens: 1000, completion_tokens: 1, prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: 0,
    }}),
    fallbacks: [{ provider: 'anthropic', apiKey: 'demo', fetch: async () => { throw Error('secours inattendu') } }],
  })
  const { usage } = await engine.decide({ state: 'Test', questions: [noulQ()] })
  assert.equal(usage.cacheMissTokens, 1000)
  assert.equal(usage.estimatedCostUsdPeak, 0.0001255)
  assert.equal(usage.estimatedCostUsdOffPeak, null)
})

it('désactive le cache interne sans client et contrôle le modèle retourné', async () => {
  const adapter = new OpenAICompatibleAdapter({
    provider: 'openai', apiKey: 'demo', fetch: async () => responseWithLogprobs(YES_NO),
  })
  const trust = { allowedModels: [adapter.model], allowedDataClassesByModel: { [adapter.model]: ['internal'] } } as const
  const engine = new SheikhDecisionEngine({ adapter, trust, cache: new InMemoryDecisionCache() })
  const input = { state: 'Test', questions: [noulQ()], dataClass: 'internal' } as const
  await engine.decide(input)
  assert.equal((await engine.decide(input)).usage.cacheHits, 0)
  const other = { model: adapter.model, decide: async () => ({
    ...await adapter.decide([noulQ()], { state: 'Test', policy: resolvePolicy() }), modelUsed: 'autre',
  }) }
  await assert.rejects(new SheikhDecisionEngine({ adapter: other, trust }).decide(input), isCode('MODEL_FORBIDDEN'))
})
