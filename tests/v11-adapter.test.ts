import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  DEEPSEEK_DEFAULT_MAX_RETRIES,
  DEEPSEEK_DEFAULT_MAX_RESPONSE_BYTES,
  DEEPSEEK_DEFAULT_RETRY_BASE_DELAY_MS,
  DEEPSEEK_MAX_RETRY_AFTER_MS,
  DeepSeekAdapter,
  FALLBACK_SYSTEM_PROMPT,
  SYSTEM_PROMPT,
  type DeepSeekFetch,
} from '../src/deepseek-adapter.ts'
import { temperatureSoftmax } from '../src/math.ts'
import { resolvePolicy } from '../src/policy.ts'
import type { DecisionPolicy, DecisionQuestion } from '../src/types.ts'
import {
  captureError,
  close,
  messagesOf,
  parseBody,
  responseJsonContent,
  responseWithLogprobs,
  type TopEntry,
} from './helpers.ts'

function ln(value: number): number {
  return Math.log(value)
}

function ctx(policy: Partial<DecisionPolicy> | DecisionPolicy = {}) {
  return { state: 'État de test', policy: resolvePolicy(policy) }
}

const noul = (id = 'n'): DecisionQuestion => ({ kind: 'noul', id, prompt: 'Oui ?' })

function logsOfTop(top: readonly TopEntry[]): number[] {
  return top.map(([, logprob]) => logprob)
}

const ACCEPT_TOP: readonly TopEntry[] = [['Y', ln(0.97)], ['N', ln(0.03)]]

describe('SDE v1.1 — debias auto, rubrique KV et températures granulaires', () => {
  it('debias auto clair : un seul appel, adaptiveDebiasTriggered=false', async () => {
    let calls = 0
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      fetch: async (_url, init) => {
        calls += 1
        bodies.push(parseBody(init))
        return responseWithLogprobs([['A', ln(0.97)], ['B', ln(0.015)], ['C', ln(0.01)], ['D', ln(0.005)]])
      },
    })
    const question: DecisionQuestion = {
      kind: 'choice', id: 'auto-clear', prompt: 'Choisis.', options: ['A', 'B', 'C', 'D'], debias: 'auto',
    }
    const result = await adapter.decide([question], ctx())
    assert.equal(calls, 1)
    assert.equal(result.usage.apiCalls, 1)
    assert.equal(result.decisions[0].kind, 'choice')
    if (result.decisions[0].kind !== 'choice') throw new Error('choice attendu')
    assert.equal(result.decisions[0].answer, 'A')
    assert.equal(result.decisions[0].adaptiveDebiasTriggered, false)
    assert.ok(result.decisions[0].normalizedEntropy < 0.16)
    assert.ok(result.decisions[0].confidence >= 0.85)
    assert.ok(result.decisions[0].coveredMass >= 0.85)
    assert.ok(messagesOf(bodies[0])[2].content.includes('<sde_options>A=A | B=B | C=C | D=D</sde_options>'))
  })

  it('debias auto incertain : second passage cyclique automatique, réaligné et compté', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      fetch: async (_url, init) => {
        const body = parseBody(init)
        bodies.push(body)
        if (bodies.length === 1) return responseWithLogprobs([['A', ln(0.6)], ['B', ln(0.4)]])
        return responseWithLogprobs([['A', ln(0.7)], ['B', ln(0.3)]])
      },
    })
    const question: DecisionQuestion = {
      kind: 'choice', id: 'auto-grey', prompt: 'Choisis.', options: ['A', 'B', 'C', 'D'],
    }
    const result = await adapter.decide([question], ctx({ minConfidence: 0.2, maxNormalizedEntropy: 1, minMargin: 0 }))
    assert.equal(bodies.length, 2)
    assert.equal(result.usage.apiCalls, 2)
    assert.equal(result.usage.adaptiveDebiasTriggered, 1)
    assert.ok(messagesOf(bodies[0])[2].content.includes('<sde_options>A=A | B=B | C=C | D=D</sde_options>'))
    assert.ok(messagesOf(bodies[1])[2].content.includes('<sde_options>A=C | B=D | C=A | D=B</sde_options>'))
    const decision = result.decisions[0]
    if (decision.kind !== 'choice') throw new Error('choice attendu')
    assert.equal(decision.adaptiveDebiasTriggered, true)
    assert.deepEqual(decision.options, ['A', 'B', 'C', 'D'])
    assert.equal(decision.answer, 'C')
    close(decision.probabilities[0], 0.3)
    close(decision.probabilities[1], 0.2)
    close(decision.probabilities[2], 0.35)
    close(decision.probabilities[3], 0.15)
  })

  it('debias none reste sur un seul passage même en zone grise', async () => {
    let calls = 0
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      fetch: async () => {
        calls += 1
        return responseWithLogprobs([['A', ln(0.5)], ['B', ln(0.5)]])
      },
    })
    const question: DecisionQuestion = {
      kind: 'choice', id: 'none', prompt: 'Choisis.', options: ['A', 'B'], debias: 'none',
    }
    const result = await adapter.decide([question], ctx())
    assert.equal(calls, 1)
    assert.equal(result.usage.adaptiveDebiasTriggered, 0)
    if (result.decisions[0].kind === 'choice') assert.equal(result.decisions[0].adaptiveDebiasTriggered, false)
  })

  it('domainRubric est intégré au prompt système constant, au repli JSON et au rubricHash', async () => {
    const rubric = 'RUBRIQUE MÉTIER DE CONFIANCE : distingue les routes avec prudence.'
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      domainRubric: rubric,
      fallbackMode: 'json',
      fetch: async (_url, init) => {
        const body = parseBody(init)
        bodies.push(body)
        return bodies.length % 2 === 1
          ? responseWithLogprobs(null)
          : responseJsonContent('{"answer":"Y"}')
      },
    })
    assert.match(adapter.rubricHash, /^[0-9a-f]{32}$/)
    const noRubric = new DeepSeekAdapter({ apiKey: 'test-key' })
    assert.notEqual(adapter.rubricHash, noRubric.rubricHash)
    const result = await adapter.decide([noul('r1'), noul('r2')], ctx({ minConfidence: 0.5, maxNormalizedEntropy: 1, minMargin: 0 }))
    assert.equal(result.decisions.length, 2)
    assert.equal(bodies.length, 4)
    const primarySystem = messagesOf(bodies[0])[0].content
    assert.ok(primarySystem.startsWith(SYSTEM_PROMPT))
    assert.ok(primarySystem.includes('<sde_domain_rubric>'))
    assert.ok(primarySystem.includes(rubric))
    assert.equal(messagesOf(bodies[2])[0].content, primarySystem)
    const fallbackSystem = messagesOf(bodies[1])[0].content
    assert.ok(fallbackSystem.startsWith(FALLBACK_SYSTEM_PROMPT))
    assert.ok(fallbackSystem.includes(rubric))
    assert.equal(messagesOf(bodies[3])[0].content, fallbackSystem)
    assert.equal(result.decisions[0].source, 'deepseek_fallback_json')
    assert.equal(result.usage.apiCalls, 4)
  })

  it('domainRubric invalide (type, vide, contrôle, > 6000) -> INVALID_INPUT', () => {
    for (const domainRubric of ['', '   ', 'a'.repeat(6_001), 'ligne 1\nligne 2', 'contrôle\u0007', 42 as unknown as string]) {
      assert.throws(
        () => new DeepSeekAdapter({ apiKey: 'test-key', domainRubric }),
        (error: unknown) => (error as { code?: string }).code === 'INVALID_INPUT',
      )
    }
    const max = new DeepSeekAdapter({ apiKey: 'test-key', domainRubric: 'a'.repeat(6_000) })
    assert.match(max.rubricHash, /^[0-9a-f]{32}$/)
  })

  it('applique temperatureByQuestionId > temperatureByKind > temperature dans l’adaptateur', async () => {
    const top: TopEntry[] = [['Y', ln(0.8)], ['N', ln(0.2)]]
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      fetch: async () => responseWithLogprobs(top),
    })
    const policy = resolvePolicy({
      temperature: 1,
      temperatureByKind: { noul: 0.5, choice: 2, score: 1.5 },
      temperatureByQuestionId: { 'q-hot': 4 },
    })
    const context = { state: 'État', policy }
    const byKind = await adapter.decide([noul('q-kind')], context)
    close(byKind.decisions[0].probabilities[0], temperatureSoftmax(logsOfTop(top), 0.5)[0], 1e-12)
    const byId = await adapter.decide([noul('q-hot')], context)
    close(byId.decisions[0].probabilities[0], temperatureSoftmax(logsOfTop(top), 4)[0], 1e-12)
  })
})

describe('SDE v1.1 — retry borné et sûr', () => {
  it('utilise par défaut maxRetries=1, retryBaseDelayMs=150 et maxResponseBytes=262144', () => {
    assert.equal(DEEPSEEK_DEFAULT_MAX_RETRIES, 1)
    assert.equal(DEEPSEEK_DEFAULT_RETRY_BASE_DELAY_MS, 150)
    assert.equal(DEEPSEEK_DEFAULT_MAX_RESPONSE_BYTES, 262_144)
    assert.equal(DEEPSEEK_MAX_RETRY_AFTER_MS, 2_000)
  })

  it('retry 429 avec Retry-After numérique puis réussit', async () => {
    const delays: number[] = []
    let calls = 0
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 1,
      retryBaseDelayMs: 150,
      sleep: async (ms) => { delays.push(ms) },
      fetch: async () => {
        calls += 1
        if (calls === 1) return new Response('busy', { status: 429, headers: { 'retry-after': '1.5' } })
        return responseWithLogprobs(ACCEPT_TOP)
      },
    })
    const result = await adapter.decide([noul()], ctx())
    assert.equal(calls, 2)
    assert.deepEqual(delays, [1_500])
    assert.equal(result.usage.apiCalls, 1)
    assert.equal(result.decisions[0].recommendation, 'accept')
  })

  it('plafonne Retry-After à 2 000 ms et applique un backoff exponentiel borné', async () => {
    const delays: number[] = []
    let calls = 0
    const capped = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 1,
      retryBaseDelayMs: 150,
      sleep: async (ms) => { delays.push(ms) },
      fetch: async () => {
        calls += 1
        if (calls === 1) return new Response('busy', { status: 503, headers: { 'retry-after': '10' } })
        return responseWithLogprobs([['Y', ln(0.8)], ['N', ln(0.2)]])
      },
    })
    await capped.decide([noul()], ctx())
    assert.deepEqual(delays, [2_000])

    delays.length = 0
    calls = 0
    const backoff = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 2,
      retryBaseDelayMs: 150,
      sleep: async (ms) => { delays.push(ms) },
      fetch: async () => {
        calls += 1
        if (calls === 1) return new Response('timeout', { status: 408 })
        if (calls === 2) return new Response('boom', { status: 500 })
        return responseWithLogprobs([['Y', ln(0.8)], ['N', ln(0.2)]])
      },
    })
    await backoff.decide([noul()], ctx())
    assert.deepEqual(delays, [150, 300])
  })

  it('retry les erreurs réseau transitoires puis échoue proprement après la borne', async () => {
    const delays: number[] = []
    let calls = 0
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 2,
      retryBaseDelayMs: 150,
      sleep: async (ms) => { delays.push(ms) },
      fetch: async () => {
        calls += 1
        if (calls < 3) throw new TypeError('network reset')
        return responseWithLogprobs([['Y', ln(0.8)], ['N', ln(0.2)]])
      },
    })
    const recovered = await adapter.decide([noul()], ctx())
    assert.equal(calls, 3)
    assert.deepEqual(delays, [150, 300])
    assert.equal(recovered.usage.apiCalls, 1)

    delays.length = 0
    calls = 0
    const exhausted = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 1,
      retryBaseDelayMs: 0,
      sleep: async (ms) => { delays.push(ms) },
      fetch: async () => new Response('boom', { status: 500 }),
    })
    const error = await captureError(exhausted.decide([noul()], ctx()))
    assert.equal((error as { code?: string }).code, 'UPSTREAM_FAILED')
    assert.equal((error as { status?: number }).status, 500)
    assert.equal(delays.length, 1)
  })

  it('ne retry JAMAIS 400, 401, 403, 404, 422, 302 ni une redirection', async () => {
    for (const status of [302, 400, 401, 403, 404, 422]) {
      let calls = 0
      let slept = 0
      const adapter = new DeepSeekAdapter({
        apiKey: 'test-key',
        maxRetries: 3,
        sleep: async () => { slept += 1 },
        fetch: async () => {
          calls += 1
          return new Response('refus', { status })
        },
      })
      const error = await captureError(adapter.decide([noul()], ctx()))
      assert.equal((error as { code?: string }).code, 'UPSTREAM_FAILED', `status ${status}`)
      assert.equal(calls, 1, `status ${status} ne doit pas être rejoué`)
      assert.equal(slept, 0)
    }
    let redirectCalls = 0
    let slept = 0
    const redirectAdapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 3,
      sleep: async () => { slept += 1 },
      fetch: async () => {
        redirectCalls += 1
        const error = new TypeError('unexpected redirect')
        throw error
      },
    })
    const redirectError = await captureError(redirectAdapter.decide([noul()], ctx()))
    assert.equal((redirectError as { code?: string }).code, 'UPSTREAM_FAILED')
    assert.equal(redirectCalls, 1)
    assert.equal(slept, 0)

    // Node 24 / undici enveloppe la redirection dans TypeError('fetch failed', { cause }).
    for (const cause of [
      new Error('unexpected redirect'),
      new TypeError('fetch failed', { cause: new Error('unexpected redirect') }),
    ]) {
      let wrappedCalls = 0
      let wrappedSlept = 0
      const wrappedAdapter = new DeepSeekAdapter({
        apiKey: 'test-key',
        maxRetries: 3,
        sleep: async () => { wrappedSlept += 1 },
        fetch: async () => {
          wrappedCalls += 1
          throw new TypeError('fetch failed', { cause })
        },
      })
      const wrappedError = await captureError(wrappedAdapter.decide([noul()], ctx()))
      assert.equal((wrappedError as { code?: string }).code, 'UPSTREAM_FAILED')
      assert.equal(wrappedCalls, 1, 'une redirection enveloppée ne doit jamais être rejouée')
      assert.equal(wrappedSlept, 0)
    }
  })
})

describe('SDE v1.1 — ancrage SSRF, réponse bornée et tokens bornés', () => {
  it('refuse un endpoint personnalisé sans allowedHosts explicite, puis l’accepte avec liste blanche', async () => {
    let calls = 0
    let calledUrl = ''
    const fetchFake: DeepSeekFetch = async (url) => {
      calls += 1
      calledUrl = url
      return responseWithLogprobs(ACCEPT_TOP)
    }
    const refused = new DeepSeekAdapter({
      apiKey: 'test-key', endpoint: 'https://gateway.interne.example/chat/completions', fetch: fetchFake,
    })
    const error = await captureError(refused.decide([noul()], ctx()))
    assert.equal((error as { code?: string }).code, 'INVALID_URL')
    assert.equal(calls, 0)

    const allowed = new DeepSeekAdapter({
      apiKey: 'test-key',
      endpoint: 'https://gateway.interne.example/chat/completions',
      allowedHosts: ['gateway.interne.example'],
      fetch: fetchFake,
    })
    const result = await allowed.decide([noul()], ctx())
    assert.equal(calls, 1)
    assert.equal(calledUrl, 'https://gateway.interne.example/chat/completions')
    assert.equal(result.decisions[0].recommendation, 'accept')
  })

  it('rejette un corps de réponse au-delà de maxResponseBytes (flux et fallback texte)', async () => {
    const hugeBody = JSON.stringify({
      choices: [{ message: { content: 'Y' } }],
      padding: 'x'.repeat(300),
    })
    let streamCalls = 0
    const streamed = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxResponseBytes: 120,
      fetch: async () => {
        streamCalls += 1
        return new Response(hugeBody, { status: 200, headers: { 'Content-Type': 'application/json' } })
      },
    })
    const streamError = await captureError(streamed.decide([noul()], ctx()))
    assert.equal((streamError as { code?: string }).code, 'MALFORMED_RESPONSE')
    assert.equal(streamCalls, 1)

    let textCalls = 0
    const noStream = {
      ok: true, status: 200, body: null, headers: new Headers(),
      text: async () => hugeBody,
    } as unknown as Response
    const fallbackAdapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxResponseBytes: 120,
      maxRetries: 0,
      fetch: async () => {
        textCalls += 1
        return noStream
      },
    })
    const textError = await captureError(fallbackAdapter.decide([noul()], ctx()))
    assert.equal((textError as { code?: string }).code, 'MALFORMED_RESPONSE')
    assert.equal(textCalls, 1)

    let contentLengthCalls = 0
    const declared = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxResponseBytes: 50,
      maxRetries: 0,
      fetch: async () => {
        contentLengthCalls += 1
        return new Response('{"choices":[]}', { status: 200, headers: { 'content-length': '999' } })
      },
    })
    const declaredError = await captureError(declared.decide([noul()], ctx()))
    assert.equal((declaredError as { code?: string }).code, 'MALFORMED_RESPONSE')
    assert.equal(contentLengthCalls, 1)
  })

  it('accepte une réponse sous la borne et rejette un token top_logprobs de plus de 64 caractères', async () => {
    const underLimit = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxResponseBytes: 1_000,
      fetch: async () => responseWithLogprobs(ACCEPT_TOP),
    })
    assert.equal((await underLimit.decide([noul()], ctx())).decisions[0].recommendation, 'accept')

    const longToken = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 0,
      fetch: async () => responseWithLogprobs([['Y'.repeat(65), ln(0.8)], ['N', ln(0.2)]]),
    })
    const error = await captureError(longToken.decide([noul()], ctx()))
    assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE')
  })

  it('applique la même validation complète de policy en appel direct hors moteur', async () => {
    let calls = 0
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      fetch: async () => {
        calls += 1
        return responseWithLogprobs(ACCEPT_TOP)
      },
    })
    const valid = await adapter.decide([noul()], { state: 'État', policy: {} as DecisionPolicy })
    assert.equal(valid.decisions[0].recommendation, 'accept')
    calls = 0
    for (const policy of [
      { minConfidence: Number.NaN },
      { maxNormalizedEntropy: 1.2 },
      { minCoveredMass: -1 },
      { temperature: 0 },
      { temperatureByKind: { choice: 0 } },
      { temperatureByQuestionId: { q: Number.POSITIVE_INFINITY } },
      { escalateOnUncertain: 'oui' },
      [] as unknown as Partial<DecisionPolicy>,
      null as unknown as Partial<DecisionPolicy>,
    ]) {
      const error = await captureError(
        adapter.decide([noul()], { state: 'État', policy: policy as unknown as DecisionPolicy }),
      )
      assert.equal((error as { code?: string }).code, 'INVALID_INPUT')
    }
    assert.equal(calls, 0)
  })
})
