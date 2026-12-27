import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  OPENAI_COMPATIBLE_PRESETS,
  OpenAICompatibleAdapter,
} from '../src/openai-compatible-adapter.ts'
import { AnthropicAdapter } from '../src/anthropic-adapter.ts'
import { DEEPSEEK_ENDPOINT, DeepSeekAdapter } from '../src/deepseek-adapter.ts'
import { SDE_FACTORY_PRESETS, createDecisionEngine } from '../src/factory.ts'
import { InMemoryDecisionCache, hash128Hex } from '../src/cache.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import { readBoundedText } from '../src/http.ts'
import { choiceConfidence, entropyBand, marginAndRatio, normalizedEntropy } from '../src/math.ts'
import { isPrivateOrReservedHost, validateEndpointUrl } from '../src/sanitize.ts'
import { resolvePolicy } from '../src/policy.ts'
import {
  SdeError,
  type AdapterBatchResult,
  type AdapterUsage,
  type ChoiceDecision,
  type Decision,
  type DecisionAdapter,
  type DecisionPolicy,
  type DecisionQuestion,
} from '../src/types.ts'
import { parseCliArgs, apiKeyEnvForProvider } from '../bench/live-budget.ts'
import { runLiveCli } from '../bench/run-bench.ts'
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

const ctx = (policy: Partial<DecisionPolicy> = {}) => ({
  state: 'État de test fournisseur',
  policy: resolvePolicy(policy),
})

const noul = (id = 'n'): DecisionQuestion => ({ kind: 'noul', id, prompt: 'Oui ?' })
const choice = (id = 'c', options = ['A', 'B', 'C'], debias?: 'auto' | 'none' | 'cyclic'): DecisionQuestion => ({
  kind: 'choice', id, prompt: 'Choisis.', options, ...(debias !== undefined ? { debias } : {}),
})
const score = (id = 's', scale = 5): DecisionQuestion => ({ kind: 'score', id, prompt: 'Score ?', scale })

const YES_NO: readonly TopEntry[] = [['Y', ln(0.9)], ['N', ln(0.1)]]

describe('SDE v1.2 — OpenAICompatibleAdapter : présets et Mode A logprobs', () => {
  it('présets Kimi et OpenAI : endpoint, modèle, logprobs 20 et provenance openai_compatible', async () => {
    for (const [provider, expectedUrl, expectedModel] of [
      ['kimi', 'https://api.moonshot.ai/v1/chat/completions', 'kimi-k3.1-pro'],
      ['openai', 'https://api.openai.com/v1/chat/completions', 'gpt-6-luna'],
    ] as const) {
      let url = ''
      let init: RequestInit | undefined
      const adapter = new OpenAICompatibleAdapter({
        provider,
        apiKey: 'test-key',
        fetch: async (calledUrl, calledInit) => {
          url = calledUrl
          init = calledInit
          return responseWithLogprobs(YES_NO)
        },
      })
      assert.equal(adapter.provider, provider)
      assert.equal(adapter.model, expectedModel)
      const result = await adapter.decide([noul()], ctx())
      assert.equal(url, expectedUrl)
      assert.equal(init?.method, 'POST')
      assert.equal(init?.redirect, 'error')
      const headers = init?.headers as Record<string, string>
      assert.equal(headers.Authorization, 'Bearer test-key')
      assert.equal(headers['Content-Type'], 'application/json')
      const body = parseBody(init)
      assert.equal(body.model, expectedModel)
      assert.equal(body.logprobs, true)
      assert.equal(body.top_logprobs, 20)
      assert.equal(body.stream, false)
      if (provider === 'openai') {
        assert.equal(body.max_completion_tokens, 1)
        assert.equal('max_tokens' in body, false)
        assert.equal(body.reasoning_effort, 'none')
        assert.equal('temperature' in body, false)
      } else {
        assert.equal(body.temperature, 1)
        assert.equal(body.max_tokens, 1)
      }
      assert.equal('thinking' in body, false)
      assert.equal(messagesOf(body).length, 3)
      assert.equal(result.decisions[0].source, 'openai_compatible_logprobs')
      assert.equal(result.decisions[0].kind === 'noul' ? result.decisions[0].answer : null, true)
    }
  })

  it('préset DeepSeek : thinking désactivé et modèle surchargeable', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new OpenAICompatibleAdapter({
      provider: 'deepseek',
      apiKey: 'k',
      model: 'deepseek-custom',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return responseWithLogprobs(YES_NO)
      },
    })
    await adapter.decide([noul()], ctx())
    assert.equal(bodies[0].model, 'deepseek-custom')
    assert.deepEqual(bodies[0].thinking, { type: 'disabled' })
    assert.equal(bodies[0].logprobs, true)
    assert.equal(bodies[0].top_logprobs, 20)
  })

  it('OpenRouter : en-têtes HTTP-Referer et X-Title validés sans contrôles', async () => {
    let headers: Record<string, string> = {}
    const adapter = new OpenAICompatibleAdapter({
      provider: 'openrouter',
      apiKey: 'or-key',
      model: 'openai/gpt-4.1-mini',
      headers: { 'HTTP-Referer': 'https://sde.example.test', 'X-Title': 'SDE Tests' },
      fetch: async (_url, init) => {
        headers = init.headers as Record<string, string>
        return responseWithLogprobs(YES_NO)
      },
    })
    await adapter.decide([noul()], ctx())
    assert.equal(headers.Authorization, 'Bearer or-key')
    assert.equal(headers['HTTP-Referer'], 'https://sde.example.test')
    assert.equal(headers['X-Title'], 'SDE Tests')

    for (const badHeaders of [
      { 'X-Title': 'ligne\r\ninjectée' },
      { 'X-Title': 'tab\there' },
      { Authorization: 'Bearer surcharge' },
      { 'Bad Header': 'valeur' },
      { 'X-Title': 'a'.repeat(1_025) },
      [] as unknown as Record<string, string>,
    ]) {
      assert.throws(
        () => new OpenAICompatibleAdapter({
          provider: 'openrouter', apiKey: 'k', model: 'm', headers: badHeaders,
        }),
        (error: unknown) => error instanceof SdeError && error.code === 'INVALID_INPUT',
      )
    }
    // Un modèle reste obligatoire pour les présets sans défaut (OpenRouter).
    assert.throws(
      () => new OpenAICompatibleAdapter({ provider: 'openrouter', apiKey: 'k' }),
      (error: unknown) => error instanceof SdeError && error.code === 'INVALID_INPUT',
    )
  })

  it('custom (vLLM) : endpoint HTTPS requis, hôte ancré et SSRF refusé', async () => {
    let calledUrl = ''
    const adapter = new OpenAICompatibleAdapter({
      provider: 'custom',
      apiKey: 'vllm-key',
      endpoint: 'https://llm.interne.example/v1/chat/completions',
      model: 'qwen3-32b',
      fetch: async (url) => {
        calledUrl = url
        return responseWithLogprobs(YES_NO)
      },
    })
    const result = await adapter.decide([noul()], ctx())
    assert.equal(calledUrl, 'https://llm.interne.example/v1/chat/completions')
    assert.equal(result.decisions[0].source, 'openai_compatible_logprobs')

    for (const [options, code] of [
      [{ provider: 'custom', apiKey: 'k', model: 'm' }, 'INVALID_URL'],
      [{ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'http://llm.interne.example/v1' }, 'INVALID_URL'],
      [{ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'https://user:pass@llm.interne.example/v1' }, 'INVALID_URL'],
      [{ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'https://llm.interne.example:8443/v1' }, 'INVALID_URL'],
      [{ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'https://llm.interne.example/v1', allowedHosts: ['autre.example'] }, 'INVALID_URL'],
      [{ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'https://llm.interne.example/v1', allowedHosts: ['*.interne.example'] }, 'INVALID_URL'],
      [{ provider: 'openai', apiKey: 'k', model: 'm', endpoint: 'https://evil.example/v1/chat/completions' }, 'INVALID_URL'],
      [{ provider: 'openai', apiKey: 'k', model: 'm', endpoint: 'https://api.openai.com.evil.example/v1' }, 'INVALID_URL'],
    ] as const) {
      let calls = 0
      const error = await captureError(async () => {
        const bad = new OpenAICompatibleAdapter({
          ...options,
          fetch: async () => {
            calls += 1
            return responseWithLogprobs(YES_NO)
          },
        })
        await bad.decide([noul()], ctx())
      })
      assert.equal((error as { code?: string }).code, code, JSON.stringify(options))
      assert.equal(calls, 0, 'aucun appel réseau sur endpoint refusé')
    }
  })

  it('custom accepte un hôte explicitement autorisé (proxy privé)', async () => {
    const adapter = new OpenAICompatibleAdapter({
      provider: 'custom',
      apiKey: 'k',
      endpoint: 'https://gateway.interne.example/v1/chat/completions',
      model: 'modele-prive',
      allowedHosts: ['gateway.interne.example'],
      fetch: async () => responseWithLogprobs(YES_NO),
    })
    const result = await adapter.decide([noul()], ctx())
    assert.equal(result.decisions[0].source, 'openai_compatible_logprobs')

    for (const provider of ['together', 'fireworks', 'mistral'] as const) {
      assert.equal(OPENAI_COMPATIBLE_PRESETS[provider].allowedHosts.length, 1)
      assert.equal(new OpenAICompatibleAdapter({ provider, apiKey: 'k', model: 'm' }).model, 'm')
    }
  })

  it('Mode A : choice, score, repli JSON et abstention sans logprobs', async () => {
    const choiceAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs([['A', ln(0.8)], ['B', ln(0.2)]]),
    })
    const choiceResult = await choiceAdapter.decide(
      [choice('c', ['A', 'B'], 'none')],
      ctx({ minConfidence: 0.3 }),
    )
    assert.equal(choiceResult.decisions[0].kind, 'choice')
    assert.equal(choiceResult.decisions[0].kind === 'choice' ? choiceResult.decisions[0].answer : null, 'A')
    assert.equal(choiceResult.decisions[0].source, 'openai_compatible_logprobs')
    close(choiceResult.decisions[0].confidence, 0.6)

    const scoreAdapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs([['2', ln(0.8)], ['1', ln(0.2)]]),
    })
    const scoreResult = await scoreAdapter.decide([score('s', 5)], ctx())
    assert.equal(scoreResult.decisions[0].kind, 'score')
    assert.equal(scoreResult.decisions[0].kind === 'score' ? scoreResult.decisions[0].roundedScore : null, 2)
    assert.equal(scoreResult.decisions[0].source, 'openai_compatible_logprobs')

    const fallbackAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fallbackMode: 'json',
      fetch: async () => responseJsonContent('{"answer":"B"}'),
    })
    const fallbackResult = await fallbackAdapter.decide(
      [choice('c', ['A', 'B'], 'none')],
      ctx(),
    )
    assert.equal(fallbackResult.decisions[0].source, 'openai_compatible_fallback_json')
    assert.ok(fallbackResult.decisions[0].confidence <= 0.55 + 1e-9)
    assert.equal(fallbackResult.decisions[0].recommendation, 'escalate')

    const abstainAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs(null),
    })
    const abstainResult = await abstainAdapter.decide([noul()], ctx())
    assert.equal(abstainResult.decisions[0].source, 'openai_compatible_abstain_no_logprobs')
    assert.equal(abstainResult.decisions[0].coveredMass, 0)
    assert.equal(abstainResult.decisions[0].recommendation, 'abstain')
  })

  it('cacheScope est distinct par fournisseur, modèle et endpoint', () => {
    const kimi = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k' })
    const openai = new OpenAICompatibleAdapter({ provider: 'openai', apiKey: 'k' })
    const deepseek = new OpenAICompatibleAdapter({ provider: 'deepseek', apiKey: 'k' })
    const kimiCustom = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', model: 'kimi-autre' })
    const all = [kimi.cacheScope, openai.cacheScope, deepseek.cacheScope, kimiCustom.cacheScope]
    for (const scope of all) assert.match(scope, /^[0-9a-f]{32}$/)
    assert.equal(new Set(all).size, all.length)
    assert.equal(kimi.cacheScope, new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'autre-cle' }).cacheScope)
  })

  it('redirect Node 24 enveloppé, retry borné et réponse bornée à 262 144 octets', async () => {
    let redirectCalls = 0
    let redirectSlept = 0
    const redirectAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      maxRetries: 3,
      sleep: async () => { redirectSlept += 1 },
      fetch: async () => {
        redirectCalls += 1
        throw new TypeError('fetch failed', { cause: new Error('unexpected redirect') })
      },
    })
    const redirectError = await captureError(redirectAdapter.decide([noul()], ctx()))
    assert.equal((redirectError as { code?: string }).code, 'UPSTREAM_FAILED')
    assert.equal(redirectCalls, 1)
    assert.equal(redirectSlept, 0)

    let retryCalls = 0
    const slept: number[] = []
    const retryAdapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      maxRetries: 1,
      sleep: async (ms) => { slept.push(ms) },
      fetch: async (_url, _init) => {
        retryCalls += 1
        if (retryCalls === 1) return new Response('rate', { status: 429, headers: { 'retry-after': '0.2' } })
        return responseWithLogprobs(YES_NO)
      },
    })
    const retryResult = await retryAdapter.decide([noul()], ctx())
    assert.equal(retryCalls, 2)
    assert.deepEqual(slept, [200])
    assert.equal(retryResult.usage.apiCalls, 1)
    assert.equal(retryResult.usage.promptTokens, 100)

    for (const status of [400, 401, 403, 404, 422]) {
      let calls = 0
      const noRetry = new OpenAICompatibleAdapter({
        provider: 'kimi', apiKey: 'k', maxRetries: 3,
        fetch: async () => { calls += 1; return new Response('non', { status }) },
      })
      const error = await captureError(noRetry.decide([noul()], ctx()))
      assert.equal((error as { code?: string }).code, 'UPSTREAM_FAILED')
      assert.equal(calls, 1)
    }

    const tooBig = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => new Response('x'.repeat(262_145), { status: 200 }),
    })
    const bigError = await captureError(tooBig.decide([noul()], ctx()))
    assert.equal((bigError as { code?: string }).code, 'MALFORMED_RESPONSE')
  })
})

describe('SDE v1.2 — createDecisionEngine : façade, presets, cache et validation', () => {
  const kimiOkFetch = async (_url: string, init: RequestInit) => {
    const body = parseBody(init)
    const text = messagesOf(body)[2].content
    const optionsMatch = /<sde_options>([^<]+)<\/sde_options>/.exec(text)
    if (optionsMatch) {
      // Choisit la clé affichée qui correspond à l'option originale « A »,
      // y compris lors de la seconde passe permutée (debias cyclic strict).
      const entries: TopEntry[] = optionsMatch[1].split(' | ').map((pair) => {
        const separator = pair.indexOf('=')
        const key = pair.slice(0, separator)
        const label = pair.slice(separator + 1)
        return [key, label === 'A' ? ln(0.97) : ln(0.015)] as const
      })
      return responseWithLogprobs(entries)
    }
    if (text.includes('<sde_scale>')) {
      return responseWithLogprobs([['2', ln(0.97)], ['1', ln(0.015)], ['3', ln(0.015)]])
    }
    return responseWithLogprobs([['Y', ln(0.97)], ['N', ln(0.03)]])
  }

  it('expose les 3 presets strict, balanced et fast avec leurs seuils et debias', async () => {
    assert.deepEqual(Object.keys(SDE_FACTORY_PRESETS).sort(), ['balanced', 'fast', 'strict'])
    assert.equal(SDE_FACTORY_PRESETS.strict.debias, 'cyclic')
    assert.equal(SDE_FACTORY_PRESETS.balanced.debias, 'auto')
    assert.equal(SDE_FACTORY_PRESETS.fast.debias, 'none')
    assert.ok(SDE_FACTORY_PRESETS.strict.policy.minConfidence > SDE_FACTORY_PRESETS.balanced.policy.minConfidence)
    assert.ok(SDE_FACTORY_PRESETS.balanced.policy.minConfidence > SDE_FACTORY_PRESETS.fast.policy.minConfidence)

    const request = { state: 'État preset', questions: [choice('c', ['A', 'B', 'C'])] }
    for (const [preset, expectedCalls] of [['strict', 2], ['balanced', 1], ['fast', 1]] as const) {
      let calls = 0
      const engine = createDecisionEngine({
        provider: 'kimi',
        apiKey: 'k',
        preset,
        fetch: async (url, init) => {
          calls += 1
          return await kimiOkFetch(url, init)
        },
      })
      const response = await engine.decide(request)
      assert.equal(calls, expectedCalls, `preset ${preset}`)
      assert.equal(response.policy.minConfidence, SDE_FACTORY_PRESETS[preset].policy.minConfidence)
      assert.equal(response.decisions[0].recommendation, 'accept')
      if (preset === 'strict') {
        assert.equal((response.decisions[0] as ChoiceDecision).adaptiveDebiasTriggered, false)
      }
    }
  })

  it('applique les overrides policy et debias au-dessus du preset', async () => {
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'k',
      preset: 'strict',
      debias: 'none',
      policy: { minConfidence: 0.99, temperature: 1.2 },
      fetch: kimiOkFetch,
    })
    const response = await engine.decide({ state: 'État overrides', questions: [choice('c', ['A', 'B', 'C'])] })
    assert.equal(response.policy.minConfidence, 0.99)
    assert.equal(response.policy.temperature, 1.2)
    assert.equal(response.policy.maxNormalizedEntropy, SDE_FACTORY_PRESETS.strict.policy.maxNormalizedEntropy)
    assert.equal(response.decisions[0].recommendation, 'escalate')
    assert.equal(response.decisions[0].abstainReason, 'LOW_CONFIDENCE')
    assert.equal(response.usage.apiCalls, 1)
  })

  it('active le cache par booléen true ou instance, et jamais par false', async () => {
    const request = { state: 'État cache', questions: [noul('q')] }
    let calls = 0
    const countingFetch = async (_url: string, _init: RequestInit) => {
      calls += 1
      return responseWithLogprobs(YES_NO)
    }
    const withBool = createDecisionEngine({ provider: 'kimi', apiKey: 'k', cache: true, fetch: countingFetch })
    const first = await withBool.decide(request)
    const second = await withBool.decide(request)
    assert.equal(calls, 1)
    assert.equal(first.decisions[0].cacheHit, undefined)
    assert.equal(second.decisions[0].cacheHit, true)
    assert.equal(second.usage.cacheHits, 1)

    calls = 0
    const cache = new InMemoryDecisionCache({ maxEntries: 8, ttlMs: 60_000 })
    const withInstance = createDecisionEngine({ provider: 'kimi', apiKey: 'k', cache, fetch: countingFetch })
    await withInstance.decide(request)
    assert.equal(cache.size, 1)
    await withInstance.decide(request)
    assert.equal(calls, 1)

    calls = 0
    const noCache = createDecisionEngine({ provider: 'kimi', apiKey: 'k', cache: false, fetch: countingFetch })
    await noCache.decide(request)
    await noCache.decide(request)
    assert.equal(calls, 2)
  })

  it('scope le cache entre fournisseurs différents sur une instance partagée', async () => {
    const cache = new InMemoryDecisionCache()
    let calls = 0
    const makeFetch = (answer: 'A' | 'B') => async (_url: string, init: RequestInit) => {
      calls += 1
      const body = parseBody(init)
      const text = messagesOf(body)[2].content
      if (text.includes('<sde_options>')) {
        return responseWithLogprobs(
          answer === 'A' ? [['A', ln(0.9)], ['B', ln(0.1)]] : [['B', ln(0.9)], ['A', ln(0.1)]],
        )
      }
      return responseWithLogprobs(YES_NO)
    }
    const kimiEngine = createDecisionEngine({
      provider: 'kimi', apiKey: 'k', cache, policy: { minConfidence: 0.3 }, fetch: makeFetch('A'),
    })
    const openaiEngine = createDecisionEngine({
      provider: 'openai', apiKey: 'k', cache, policy: { minConfidence: 0.3 }, fetch: makeFetch('B'),
    })
    const request = { state: 'État partagé', questions: [choice('c', ['A', 'B'], 'none')] }
    const a = await kimiEngine.decide(request)
    const b = await openaiEngine.decide(request)
    assert.equal(calls, 2)
    assert.equal(b.decisions[0].cacheHit, undefined)
    assert.equal((a.decisions[0] as ChoiceDecision).answer, 'A')
    assert.equal((b.decisions[0] as ChoiceDecision).answer, 'B')
    const aAgain = await kimiEngine.decide(request)
    assert.equal(aAgain.decisions[0].cacheHit, true)
    assert.equal(calls, 2)
  })

  it('valide strictement les options de la façade', () => {
    const base = { provider: 'kimi' as const, apiKey: 'k' }
    for (const [options, code] of [
      [null, 'INVALID_INPUT'],
      [{ ...base, provider: 'unknown_provider' }, 'INVALID_INPUT'],
      [{ ...base, apiKey: '   ' }, 'INVALID_INPUT'],
      [{ ...base, apiKey: 42 }, 'INVALID_INPUT'],
      [{ ...base, preset: 'turbo' }, 'INVALID_INPUT'],
      [{ ...base, debias: 'random' }, 'INVALID_INPUT'],
      [{ ...base, policy: [] }, 'INVALID_INPUT'],
      [{ ...base, policy: { minConfidence: 2 } }, 'INVALID_INPUT'],
      [{ ...base, cache: 'oui' }, 'INVALID_INPUT'],
      [{ ...base, deterministicRules: 'non' }, 'INVALID_INPUT'],
      [{ ...base, provider: 'anthropic', headers: { 'X-Title': 'x' } }, 'INVALID_INPUT'],
      [{ ...base, provider: 'custom' }, 'INVALID_URL'],
      [{ ...base, provider: 'custom', endpoint: 'https://llm.interne.example/v1' }, 'INVALID_INPUT'],
      [{ ...base, provider: 'custom', endpoint: 'http://llm.interne.example/v1', model: 'm' }, 'INVALID_URL'],
      [{ ...base, provider: 'openrouter' }, 'INVALID_INPUT'],
    ] as const) {
      assert.throws(
        () => createDecisionEngine(options as never),
        (error: unknown) => error instanceof SdeError && error.code === code,
        JSON.stringify(options),
      )
    }
  })
})

describe('SDE v1.2 — CLI --provider et refus sans clé (aucun appel réseau)', () => {
  it('parse --provider pour les 4 fournisseurs et associe la bonne variable d’environnement', () => {
    assert.equal(parseCliArgs(['--live', '--provider=kimi']).provider, 'kimi')
    assert.equal(parseCliArgs(['--live', '--provider', 'anthropic']).provider, 'anthropic')
    assert.equal(apiKeyEnvForProvider('deepseek'), 'DEEPSEEK_API_KEY')
    assert.equal(apiKeyEnvForProvider('kimi'), 'MOONSHOT_API_KEY')
    assert.equal(apiKeyEnvForProvider('openai'), 'OPENAI_API_KEY')
    assert.equal(apiKeyEnvForProvider('anthropic'), 'ANTHROPIC_API_KEY')
    assert.throws(() => parseCliArgs(['--live', '--provider=inconnu']), RangeError)
  })

  it('runLiveCli refuse sans clé du fournisseur, code 1, sans appel réseau', async () => {
    const originalFetch = globalThis.fetch
    const originalExit = process.exitCode
    const originalError = console.error
    const originalLog = console.log
    const saved: Record<string, string | undefined> = {}
    const envNames = ['DEEPSEEK_API_KEY', 'MOONSHOT_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY']
    for (const name of envNames) {
      saved[name] = process.env[name]
      delete process.env[name]
    }
    let networkCalls = 0
    const logs: string[] = []
    const errors: string[] = []
    globalThis.fetch = (async () => {
      networkCalls += 1
      throw new Error('réseau interdit')
    }) as typeof fetch
    console.error = (...args: unknown[]) => { errors.push(args.map(String).join(' ')) }
    console.log = (...args: unknown[]) => { logs.push(args.map(String).join(' ')) }
    try {
      for (const [provider, envName] of [
        ['deepseek', 'DEEPSEEK_API_KEY'],
        ['kimi', 'MOONSHOT_API_KEY'],
        ['openai', 'OPENAI_API_KEY'],
        ['anthropic', 'ANTHROPIC_API_KEY'],
      ] as const) {
        process.exitCode = undefined
        errors.length = 0
        logs.length = 0
        await runLiveCli({ live: true, suite: 'all', maxUsd: 0.10, provider })
        assert.equal(process.exitCode, 1)
        assert.equal(logs.length, 0)
        assert.ok(errors.join(' ').includes(envName), `${provider} mentionne ${envName}`)
      }
    } finally {
      console.error = originalError
      console.log = originalLog
      globalThis.fetch = originalFetch
      for (const name of envNames) {
        if (saved[name] === undefined) delete process.env[name]
        else process.env[name] = saved[name]
      }
      process.exitCode = originalExit
    }
    assert.equal(networkCalls, 0)
  })
})


describe('SDE v1.2 — durcissement : cacheScope, SSRF privé, fail-closed, lecture bornée et coûts', () => {
  const isCode = (code: string) => (error: unknown) => error instanceof SdeError && error.code === code

  it('distingue cacheScope DeepSeekAdapter strict et OpenAICompatibleAdapter deepseek', () => {
    const strict = new DeepSeekAdapter({ apiKey: 'k' })
    const compatible = new OpenAICompatibleAdapter({ provider: 'deepseek', apiKey: 'k' })
    assert.equal(strict.cacheScope, hash128Hex(`deepseek-strict\ndeepseek-flash\n${DEEPSEEK_ENDPOINT}`))
    assert.equal(compatible.cacheScope, hash128Hex(`openai-compatible:deepseek\ndeepseek-flash\n${DEEPSEEK_ENDPOINT}`))
    assert.notEqual(strict.cacheScope, compatible.cacheScope)
  })

  it('SSRF custom : refuse loopback/privé/métadonnées par défaut et valide dès le constructeur', async () => {
    const blockedEndpoints = [
      'https://127.0.0.1/v1/chat/completions',
      'https://localhost/v1/chat/completions',
      'https://sub.localhost/v1/chat/completions',
      'https://169.254.169.254/latest/meta-data',
      'https://10.0.0.1/v1/chat/completions',
      'https://172.16.0.1/v1/chat/completions',
      'https://192.168.1.10/v1/chat/completions',
      'https://0.0.0.0/v1/chat/completions',
      'https://2130706433/v1/chat/completions',
      'https://0x7f.0.0.1/v1/chat/completions',
      'https://0177.0.0.1/v1/chat/completions',
      'https://[::1]/v1/chat/completions',
      'https://[::ffff:127.0.0.1]/v1/chat/completions',
      'https://[fc00::1]/v1/chat/completions',
      'https://[fe80::1]/v1/chat/completions',
      'https://[ff02::1]/v1/chat/completions',
    ]
    for (const endpoint of blockedEndpoints) {
      let calls = 0
      assert.throws(
        () => new OpenAICompatibleAdapter({
          provider: 'custom',
          apiKey: 'k',
          model: 'm',
          endpoint,
          fetch: async () => {
            calls += 1
            return responseWithLogprobs(YES_NO)
          },
        }),
        isCode('INVALID_URL'),
        endpoint,
      )
      assert.equal(calls, 0)
    }
    for (const endpoint of [
      'https://127.0.0.1/v1',
      'https://localhost/v1',
      'https://169.254.169.254/v1',
      'https://10.0.0.1/v1',
      'https://[::1]/v1',
      'https://[::ffff:127.0.0.1]/v1',
    ]) {
      assert.throws(() => validateEndpointUrl(endpoint, [new URL(endpoint).hostname]), isCode('INVALID_URL'))
      assert.equal(
        validateEndpointUrl(endpoint, [new URL(endpoint).hostname], true),
        new URL(endpoint).href,
      )
    }
    assert.equal(isPrivateOrReservedHost('127.0.0.1'), true)
    assert.equal(isPrivateOrReservedHost('169.254.169.254'), true)
    assert.equal(isPrivateOrReservedHost('llm.interne.example'), false)

    // Chaque endpoint privé est accepté uniquement avec l'opt-in explicite custom.
    for (const endpoint of [
      'https://127.0.0.1/v1',
      'https://localhost/v1',
      'https://169.254.169.254/v1',
      'https://10.0.0.1/v1',
      'https://[::1]/v1',
      'https://[::ffff:127.0.0.1]/v1',
    ]) {
      const adapter = new OpenAICompatibleAdapter({
        provider: 'custom',
        apiKey: 'k',
        model: 'm',
        endpoint,
        allowPrivateNetwork: true,
        fetch: async () => responseWithLogprobs(YES_NO),
      })
      const result = await adapter.decide([noul()], ctx())
      assert.equal(result.decisions[0].source, 'openai_compatible_logprobs', endpoint)
    }

    // Opt-in interdit hors custom, y compris via la façade.
    assert.throws(
      () => new OpenAICompatibleAdapter({ provider: 'openai', apiKey: 'k', model: 'm', allowPrivateNetwork: true }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => createDecisionEngine({ provider: 'kimi', apiKey: 'k', allowPrivateNetwork: true }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => createDecisionEngine({ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'https://127.0.0.1/v1' }),
      isCode('INVALID_URL'),
    )
    const privateEngine = createDecisionEngine({
      provider: 'custom',
      apiKey: 'k',
      model: 'm',
      endpoint: 'https://127.0.0.1/v1',
      allowPrivateNetwork: true,
      fetch: async () => responseWithLogprobs(YES_NO),
    })
    assert.equal(privateEngine instanceof SheikhDecisionEngine, true)

    // Fail-fast constructeur pour OpenAICompatibleAdapter et AnthropicAdapter.
    assert.throws(
      () => new OpenAICompatibleAdapter({ provider: 'custom', apiKey: 'k', model: 'm', endpoint: 'http://llm.interne.example/v1' }),
      isCode('INVALID_URL'),
    )
    assert.throws(
      () => new AnthropicAdapter({ apiKey: 'k', endpoint: 'http://api.anthropic.com/v1/messages' }),
      isCode('INVALID_URL'),
    )
    assert.throws(
      () => new AnthropicAdapter({ apiKey: 'k', endpoint: 'https://evil.example/v1/messages', allowedHosts: ['api.anthropic.com'] }),
      isCode('INVALID_URL'),
    )
  })

  it('openai_compatible_abstain_no_logprobs n’est jamais accepté, même avec politique permissive', async () => {
    const permissive = { minCoveredMass: 0, minConfidence: 0, maxNormalizedEntropy: 1, minMargin: 0 }
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs(null),
    })
    const engine = new SheikhDecisionEngine({ adapter, policy: permissive })
    const response = await engine.decide({
      state: 'État permissif',
      questions: [choice('c', ['A', 'B'], 'none')],
    })
    assert.equal(response.decisions[0].source, 'openai_compatible_abstain_no_logprobs')
    assert.equal(response.decisions[0].recommendation, 'abstain')
    assert.equal(response.decisions[0].abstainReason, 'LOW_COVERED_MASS')
    assert.notEqual(response.decisions[0].recommendation, 'accept')

    const probabilities = [0.9, 0.1]
    const entropy = normalizedEntropy(probabilities)
    const extremes = marginAndRatio(probabilities)
    const forged: Decision = {
      kind: 'choice',
      id: 'c',
      prompt: 'Choisis.',
      source: 'openai_compatible_abstain_no_logprobs',
      probabilities,
      options: ['A', 'B'],
      answer: 'A',
      adaptiveDebiasTriggered: false,
      confidence: choiceConfidence(probabilities),
      normalizedEntropy: entropy,
      entropyBand: entropyBand(entropy),
      margin: extremes.margin,
      ratio: extremes.ratio,
      coveredMass: 0,
      recommendation: 'accept',
    }
    const usage: AdapterUsage = {
      promptTokens: 1, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 1,
      apiCalls: 1, adaptiveDebiasTriggered: 0,
    }
    const forgedAdapter: DecisionAdapter = {
      decide: async (): Promise<AdapterBatchResult> => ({ decisions: [forged], usage }),
    }
    const forgedEngine = new SheikhDecisionEngine({ adapter: forgedAdapter, policy: permissive })
    const error = await captureError(forgedEngine.decide({
      state: 'État forgé',
      questions: [choice('c', ['A', 'B'], 'none')],
    }))
    assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE')
  })

  it('readBoundedText sans flux exige un Content-Length valide et vérifie la taille réelle', async () => {
    const fakeResponse = (contentLength: string | null, text: string): Response => ({
      headers: new Headers(contentLength === null ? {} : { 'content-length': contentLength }),
      body: null,
      text: async () => text,
    } as unknown as Response)
    for (const contentLength of [null, '', 'abc', '-1', '2.5']) {
      const error = await captureError(readBoundedText(fakeResponse(contentLength, 'ok'), 10))
      assert.equal((error as { code?: string }).code, 'MALFORMED_RESPONSE', String(contentLength))
    }
    const tooDeclared = await captureError(readBoundedText(fakeResponse('11', 'ok'), 10))
    assert.equal((tooDeclared as { code?: string }).code, 'MALFORMED_RESPONSE')
    const tooActual = await captureError(readBoundedText(fakeResponse('5', '12345678901'), 10))
    assert.equal((tooActual as { code?: string }).code, 'MALFORMED_RESPONSE')
    assert.equal(await readBoundedText(fakeResponse('2', 'ok'), 10), 'ok')
  })

  it('les estimations de coût du moteur suivent le fournisseur, sans tarif DeepSeek silencieux', async () => {
    const kimiAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs(YES_NO),
    })
    const kimiResponse = await new SheikhDecisionEngine({ adapter: kimiAdapter }).decide({
      state: 'État coût Kimi',
      questions: [noul('q')],
    })
    assert.equal(kimiResponse.usage.promptTokens, 100)
    // Kimi conservateur : 100*1,0 $/M + 1*4,0 $/M = 0,000104 $ (pas 0,0000312 $ DeepSeek).
    close(kimiResponse.usage.estimatedCostUsdPeak ?? NaN, 0.000104)
    close(kimiResponse.usage.estimatedCostUsdOffPeak ?? NaN, 0.000104)

    const customAdapter = new OpenAICompatibleAdapter({
      provider: 'custom',
      apiKey: 'k',
      model: 'm',
      endpoint: 'https://llm.interne.example/v1/chat/completions',
      fetch: async () => responseWithLogprobs(YES_NO),
    })
    const customResponse = await new SheikhDecisionEngine({ adapter: customAdapter }).decide({
      state: 'État coût custom',
      questions: [noul('q')],
    })
    assert.equal(customResponse.usage.costStatus, 'unknown')
    assert.equal(customResponse.usage.estimatedCostUsdPeak, null)
    assert.equal(customResponse.usage.estimatedCostUsdOffPeak, null)
  })
})
