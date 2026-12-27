import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  ANTHROPIC_DEFAULT_MAX_SINGLE_PASS_CONFIDENCE,
  ANTHROPIC_MODEL,
  AnthropicAdapter,
} from '../src/anthropic-adapter.ts'
import { DEEPSEEK_MODEL, DeepSeekAdapter } from '../src/deepseek-adapter.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import { FailoverDecisionAdapter } from '../src/failover-adapter.ts'
import { createDecisionEngine, SDE_FACTORY_PRESETS } from '../src/factory.ts'
import {
  entropyBand,
  fitTemperature,
  logAddExp,
  logSumExp,
  marginAndRatio,
  normalizedEntropy,
  noulConfidence,
} from '../src/math.ts'
import {
  DEGENERATE_LOGPROBS_THRESHOLD,
  isDegenerateLogprobs,
} from '../src/openai-core.ts'
import {
  OPENAI_COMPATIBLE_PRESETS,
  OpenAICompatibleAdapter,
} from '../src/openai-compatible-adapter.ts'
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
import { parseCliArgs, parseUsagePayload } from '../bench/live-budget.ts'
import { ENGINE_VERSION, runLiveCli } from '../bench/run-bench.ts'
import {
  captureError,
  close,
  parseBody,
  responseWithLogprobs,
  type TopEntry,
} from './helpers.ts'

function ln(value: number): number {
  return Math.log(value)
}

const YES_NO: readonly TopEntry[] = [['Y', ln(0.9)], ['N', ln(0.1)]]
const CTX = (policy: Partial<DecisionPolicy> = {}) => ({
  state: 'État de test v1.3',
  policy: resolvePolicy(policy),
})
const PERMISSIVE: Partial<DecisionPolicy> = {
  minCoveredMass: 0, minConfidence: 0, maxNormalizedEntropy: 1, minMargin: 0,
}
const noulQ = (id = 'n'): DecisionQuestion => ({ kind: 'noul', id, prompt: 'Oui ?' })
const choiceQ = (
  id = 'c',
  options: readonly string[] = ['A', 'B'],
  debias?: 'auto' | 'none' | 'cyclic',
): DecisionQuestion => ({
  kind: 'choice', id, prompt: 'Choisis.', options, ...(debias !== undefined ? { debias } : {}),
})
const scoreQ = (id = 's', scale = 4): DecisionQuestion => ({ kind: 'score', id, prompt: 'Score ?', scale })

function isCode(code: string): (error: unknown) => boolean {
  return (error: unknown) => error instanceof SdeError && error.code === code
}

function openAiSingleResponse(top: readonly TopEntry[], usage: Record<string, unknown>): Response {
  const payload = {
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
    usage,
  }
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  })
}

function openAiBatchResponse(
  lines: ReadonlyArray<{ readonly index: number; readonly symbol: string; readonly top: readonly TopEntry[] }>,
  usage: Record<string, unknown> = {
    prompt_tokens: 400,
    completion_tokens: 4,
    prompt_cache_hit_tokens: 0,
    prompt_cache_miss_tokens: 400,
  },
): Response {
  const content: unknown[] = []
  lines.forEach((line, position) => {
    if (position > 0) {
      content.push({
        token: '\n',
        logprob: -0.01,
        top_logprobs: [{ token: '\n', logprob: -0.01 }],
      })
    }
    content.push({
      token: `${line.index}:`,
      logprob: -0.01,
      top_logprobs: [{ token: String(line.index), logprob: -0.01 }],
    })
    content.push({
      token: line.symbol,
      logprob: line.top[0][1],
      top_logprobs: line.top.map(([token, logprob]) => ({ token, logprob })),
    })
  })
  return new Response(JSON.stringify({
    choices: [{ message: { role: 'assistant', content: '' }, logprobs: { content } }],
    usage,
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })
}

function anthropicToolResponse(
  toolName: string,
  input: unknown,
  usage: Record<string, unknown> = {
    input_tokens: 50,
    output_tokens: 20,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
  },
): Response {
  return new Response(JSON.stringify({
    id: 'msg_test',
    type: 'message',
    role: 'assistant',
    content: [{ type: 'tool_use', id: 'toolu_test', name: toolName, input }],
    usage,
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })
}

function anthropicSingle(distribution: Record<string, number>): Response {
  return anthropicToolResponse('sde_decision', { distribution })
}

function anthropicBatch(decisions: Record<string, { readonly distribution: Record<string, number> }>): Response {
  return anthropicToolResponse('sde_decisions_batch', { decisions })
}

function stubAdapter(
  handler: () => AdapterBatchResult,
  extra: Record<string, unknown> = {},
): { readonly adapter: DecisionAdapter; readonly calls: () => number } {
  let count = 0
  const adapter: DecisionAdapter = {
    ...extra,
    decide: async () => {
      count += 1
      return await handler()
    },
  }
  return { adapter, calls: () => count }
}

const OK_USAGE: AdapterUsage = {
  promptTokens: 1, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 1,
  apiCalls: 1, adaptiveDebiasTriggered: 0,
}
const OK_RESULT: AdapterBatchResult = { decisions: [], usage: OK_USAGE }

describe('SDE v1.3 Lot 1 — Mode A : température 1, log-space, rawLogits, dégénéré', () => {
  it('envoie temperature 1 par défaut en Mode A, propage samplingTemperature et valide (0, 2]', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const deepseek = new DeepSeekAdapter({
      apiKey: 'k',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return responseWithLogprobs(YES_NO)
      },
    })
    assert.equal(DEEPSEEK_MODEL, 'deepseek-flash')
    await deepseek.decide([noulQ()], CTX())
    assert.equal(bodies[0].model, DEEPSEEK_MODEL)
    assert.equal(bodies[0].temperature, 1)

    const custom = new DeepSeekAdapter({
      apiKey: 'k',
      samplingTemperature: 0.7,
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return responseWithLogprobs(YES_NO)
      },
    })
    await custom.decide([noulQ()], CTX())
    assert.equal(bodies[1].temperature, 0.7)

    const openai = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      samplingTemperature: 2,
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return responseWithLogprobs(YES_NO)
      },
    })
    await openai.decide([noulQ()], CTX())
    assert.equal(bodies[2].temperature, 2)

    for (const bad of [0, -0.1, 2.01, Number.NaN, Number.POSITIVE_INFINITY, '1' as unknown as number]) {
      assert.throws(() => new DeepSeekAdapter({ apiKey: 'k', samplingTemperature: bad }), isCode('INVALID_INPUT'))
      assert.throws(
        () => new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', samplingTemperature: bad }),
        isCode('INVALID_INPUT'),
      )
      assert.throws(
        () => createDecisionEngine({ provider: 'kimi', apiKey: 'k', samplingTemperature: bad }),
        isCode('INVALID_INPUT'),
      )
    }
  })

  it('logAddExp et logSumExp restent stables à -800 sans underflow', () => {
    assert.equal(logAddExp(Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY), Number.NEGATIVE_INFINITY)
    assert.equal(logAddExp(Number.NEGATIVE_INFINITY, -800), -800)
    close(logAddExp(-800, -800), -800 + Math.log(2), 1e-12)
    assert.equal(logSumExp([]), Number.NEGATIVE_INFINITY)
    assert.equal(logSumExp([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY]), Number.NEGATIVE_INFINITY)
    close(logSumExp([-800, -800]), -800 + Math.log(2), 1e-12)
    close(logSumExp([-800, -801]), -800 + Math.log1p(Math.exp(-1)), 1e-12)
    assert.ok(Number.isFinite(logSumExp([-800, -801])))
    assert.ok(Number.isNaN(logSumExp([-800, Number.NaN])))
  })

  it('expose rawLogits relatifs au max sans underflow float64 (logprobs -800/-801)', async () => {
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs([['Y', -800], ['N', -801]]),
    })
    const result = await adapter.decide([noulQ()], CTX())
    const decision = result.decisions[0]
    assert.equal(decision.source, 'openai_compatible_logprobs')
    assert.deepEqual(decision.rawLogits, [0, -1])
    // Ancien calcul Math.exp(-800) = 0 aurait donné l'uniforme [0.5, 0.5].
    close(decision.probabilities[0], 1 / (1 + Math.exp(-1)), 1e-12)
    assert.ok(decision.probabilities[0] > 0.5)

    const engine = new SheikhDecisionEngine({ adapter })
    const viaEngine = await engine.decide({ state: 'État raw logits', questions: [noulQ()] })
    assert.deepEqual(viaEngine.decisions[0].rawLogits, [0, -1])
  })

  it('détecte degenerateLogprobs <= -9000 et force DEGENERATE_LOGPROBS même sous politique permissive', async () => {
    assert.equal(DEGENERATE_LOGPROBS_THRESHOLD, -9000)
    assert.equal(isDegenerateLogprobs([{ token: 'Y', logprob: -0.1 }, { token: 'N', logprob: -9999 }]), true)
    assert.equal(isDegenerateLogprobs([{ token: 'Y', logprob: -0.1 }, { token: 'N', logprob: -9000 }]), true)
    assert.equal(isDegenerateLogprobs([{ token: 'Y', logprob: -0.1 }, { token: 'N', logprob: -0.2 }]), false)
    assert.equal(isDegenerateLogprobs([{ token: 'Y', logprob: -9001 }]), false)

    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse([['Y', -0.1], ['N', -9999]], {
        prompt_tokens: 100, completion_tokens: 1, prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: 100,
      }),
    })
    const direct = await adapter.decide([noulQ()], CTX(PERMISSIVE))
    assert.equal(direct.decisions[0].source, 'openai_compatible_logprobs')
    assert.equal(direct.decisions[0].degenerateLogprobs, true)
    assert.equal(direct.decisions[0].recommendation, 'abstain')
    assert.equal(direct.decisions[0].abstainReason, 'DEGENERATE_LOGPROBS')

    const engine = new SheikhDecisionEngine({ adapter, policy: PERMISSIVE })
    const viaEngine = await engine.decide({ state: 'État dégénéré', questions: [noulQ()] })
    assert.equal(viaEngine.decisions[0].degenerateLogprobs, true)
    assert.equal(viaEngine.decisions[0].recommendation, 'abstain')
    assert.equal(viaEngine.decisions[0].abstainReason, 'DEGENERATE_LOGPROBS')
    assert.notEqual(viaEngine.decisions[0].recommendation, 'accept')

    // Un adaptateur qui falsifie degenerateLogprobs=true sous politique permissive reste bloqué.
    const probs = [0.9, 0.1]
    const entropy = normalizedEntropy(probs)
    const extremes = marginAndRatio(probs)
    const forged: Decision = {
      kind: 'noul',
      id: 'n',
      prompt: 'Oui ?',
      source: 'deepseek_logprobs',
      probabilities: [probs[0], probs[1]],
      answer: true,
      confidence: noulConfidence(probs[0]),
      normalizedEntropy: entropy,
      entropyBand: entropyBand(entropy),
      margin: extremes.margin,
      ratio: extremes.ratio,
      coveredMass: 1,
      degenerateLogprobs: true,
      recommendation: 'accept',
    }
    const stub = stubAdapter(() => ({ decisions: [forged], usage: OK_USAGE }))
    const forgedEngine = new SheikhDecisionEngine({ adapter: stub.adapter, policy: PERMISSIVE })
    const forgedResult = await forgedEngine.decide({ state: 'État forgé', questions: [noulQ()] })
    assert.equal(forgedResult.decisions[0].degenerateLogprobs, true)
    assert.equal(forgedResult.decisions[0].recommendation, 'abstain')
    assert.equal(forgedResult.decisions[0].abstainReason, 'DEGENERATE_LOGPROBS')

    const nonDegenerate = await new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      fetch: async () => responseWithLogprobs([['Y', -0.1], ['N', -0.2]]),
    }).decide([noulQ()], CTX(PERMISSIVE))
    assert.equal(nonDegenerate.decisions[0].degenerateLogprobs, undefined)
    assert.equal(nonDegenerate.decisions[0].recommendation, 'accept')
  })

  it('fitTemperature explore la grille logarithmique jusqu’à 20.0 sur logits RLHF pointus', () => {
    const samples = Array.from({ length: 12 }, () => ({ logits: [-22, -9, -6], observedIndex: 0 }))
    const fit = fitTemperature(samples)
    assert.ok(fit.temperature > 5, `température ${fit.temperature} doit dépasser l’ancien plafond 5`)
    assert.ok(fit.temperature <= 20 + 1e-9)
    assert.ok(fit.negativeLogLikelihood < fit.beforeNegativeLogLikelihood)
    assert.deepEqual(fitTemperature(samples), fit)
  })
})

describe('SDE v1.3 Lot 1 — batching multi-questions Mode A et Mode B', () => {
  it('Mode A multi : 1 appel pour 4 questions, préfixe une fois, max_tokens 28 et rawLogits', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return openAiBatchResponse([
          { index: 1, symbol: 'Y', top: YES_NO },
          { index: 2, symbol: 'Y', top: YES_NO },
          { index: 3, symbol: 'Y', top: YES_NO },
          { index: 4, symbol: 'Y', top: YES_NO },
        ])
      },
    })
    const questions = [noulQ('q1'), noulQ('q2'), noulQ('q3'), noulQ('q4')]
    const result = await adapter.decide(questions, CTX({ minConfidence: 0.3 }))
    assert.equal(bodies.length, 1)
    assert.equal(bodies[0].temperature, 1)
    assert.equal(bodies[0].logprobs, true)
    assert.equal(bodies[0].top_logprobs, 20)
    assert.equal(bodies[0].max_tokens, 28)
    const messages = bodies[0].messages as Array<{ role: string; content: string }>
    assert.equal(messages.length, 3)
    assert.equal(messages.filter((message) => message.content.startsWith('<sde_untrusted_state>')).length, 1)
    assert.ok(messages[2].content.includes('<sde_batch>'))
    assert.equal((messages[2].content.match(/<sde_item /g) ?? []).length, 4)
    assert.equal(result.decisions.length, 4)
    assert.deepEqual(result.decisions.map((decision) => decision.id), ['q1', 'q2', 'q3', 'q4'])
    for (const decision of result.decisions) {
      assert.equal(decision.source, 'openai_compatible_logprobs')
      assert.equal(decision.kind === 'noul' ? decision.answer : null, true)
      assert.ok(decision.rawLogits !== undefined)
      close(decision.rawLogits[0], 0)
      close(decision.rawLogits[1], ln(0.1 / 0.9), 1e-12)
    }
    assert.equal(result.usage.apiCalls, 1)
    assert.equal(result.usage.promptTokens, 400)
  })

  it('Mode A multi : slot manquant retombe en évaluation ciblée pour les seules questions concernées', async () => {
    let calls = 0
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        calls += 1
        const body = parseBody(init)
        const messages = body.messages as Array<{ content: string }>
        if (messages[2].content.includes('<sde_batch>')) {
          return openAiBatchResponse([
            { index: 1, symbol: 'Y', top: YES_NO },
            { index: 3, symbol: 'Y', top: YES_NO },
          ])
        }
        return responseWithLogprobs(YES_NO)
      },
    })
    const result = await adapter.decide(
      [noulQ('q1'), noulQ('q2'), noulQ('q3'), noulQ('q4')],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(calls, 3, '1 appel batch + 2 appels ciblés (q2 et q4)')
    assert.deepEqual(result.decisions.map((decision) => decision.id), ['q1', 'q2', 'q3', 'q4'])
    assert.ok(result.decisions.every((decision) => decision.kind === 'noul' && decision.answer))
    assert.ok(result.decisions.every((decision) => decision.source === 'openai_compatible_logprobs'))
    assert.equal(result.usage.apiCalls, 3)
    assert.equal(result.usage.promptTokens, 400 + 100 + 100)
  })

  it('Mode A multi : choice auto non clair déclenche une 2e passe ciblée', async () => {
    let calls = 0
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        calls += 1
        const body = parseBody(init)
        bodies.push(body)
        const messages = body.messages as Array<{ content: string }>
        if (messages[2].content.includes('<sde_batch>')) {
          return openAiBatchResponse([
            { index: 1, symbol: 'Y', top: YES_NO },
            { index: 2, symbol: 'A', top: [['A', ln(0.6)], ['B', ln(0.4)]] },
          ])
        }
        // 2e passe ciblée (options permutées B,A) : préfère B affiché = original B.
        return responseWithLogprobs([['B', ln(0.6)], ['A', ln(0.4)]])
      },
    })
    const result = await adapter.decide(
      [noulQ('q1'), choiceQ('q2', ['A', 'B'])],
      CTX({ minConfidence: 0.1 }),
    )
    assert.equal(calls, 2)
    assert.equal(bodies.length, 2)
    assert.ok((bodies[1].messages as Array<{ content: string }>)[2].content.includes('A=B | B=A'))
    assert.equal(result.decisions[0].source, 'openai_compatible_logprobs')
    assert.equal(result.decisions[1].source, 'openai_compatible_logprobs')
    assert.equal(result.decisions[1].kind === 'choice' ? result.decisions[1].answer : null, 'A')
    assert.equal((result.decisions[1] as ChoiceDecision).adaptiveDebiasTriggered, true)
    assert.equal(result.usage.apiCalls, 2)
    assert.equal(result.usage.adaptiveDebiasTriggered, 1)
  })

  it('Mode B Anthropic multi : 1 appel tool_use pour 4 questions, schéma et cache_control', async () => {
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new AnthropicAdapter({
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return anthropicBatch({
          q_0: { distribution: { yes: 0.95, no: 0.05 } },
          q_1: { distribution: { yes: 0.95, no: 0.05 } },
          q_2: { distribution: { yes: 0.95, no: 0.05 } },
          q_3: { distribution: { yes: 0.95, no: 0.05 } },
        })
      },
    })
    const result = await adapter.decide(
      [noulQ('q1'), noulQ('q2'), noulQ('q3'), noulQ('q4')],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(bodies.length, 1)
    const body = bodies[0] as {
      model: string
      max_tokens: number
      system: Array<{ cache_control?: { type: string } }>
      messages: Array<{ content: Array<{ text: string; cache_control?: { type: string } }> }>
      tools: Array<{ name: string; input_schema: { properties: { decisions: { properties: Record<string, unknown>; required: string[] } } } }>
      tool_choice: { type: string; name: string }
    }
    assert.equal(body.model, 'claude-haiku-4-5')
    assert.equal(body.max_tokens, 384)
    assert.equal(body.tool_choice.name, 'sde_decisions_batch')
    assert.equal(body.tools[0].name, 'sde_decisions_batch')
    assert.deepEqual(Object.keys(body.tools[0].input_schema.properties.decisions.properties).sort(), ['q_0', 'q_1', 'q_2', 'q_3'])
    assert.deepEqual(body.tools[0].input_schema.properties.decisions.required, ['q_0', 'q_1', 'q_2', 'q_3'])
    assert.deepEqual(body.system[0].cache_control, { type: 'ephemeral' })
    assert.deepEqual(body.messages[0].content[0].cache_control, { type: 'ephemeral' })
    assert.ok(body.messages[0].content[0].text.startsWith('<sde_untrusted_state>'))
    assert.ok(body.messages[0].content[1].text.includes('decisions.q_0.distribution'))
    assert.equal(result.decisions.length, 4)
    assert.ok(result.decisions.every((decision) => decision.source === 'anthropic_structured_single'))
    for (const decision of result.decisions) {
      close(decision.confidence, 0.82, 1e-6)
    }
    assert.equal(result.usage.apiCalls, 1)
  })

  it('Mode B Anthropic multi : 2e passe permutée ciblée uniquement pour la question grise', async () => {
    let calls = 0
    const bodies: Array<Record<string, unknown>> = []
    const adapter = new AnthropicAdapter({
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        calls += 1
        const body = parseBody(init)
        bodies.push(body)
        if ((body.tool_choice as { name?: string }).name === 'sde_decisions_batch') {
          return anthropicBatch({
            q_0: { distribution: { yes: 0.95, no: 0.05 } },
            q_1: { distribution: { A: 0.6, B: 0.4 } },
            q_2: { distribution: { yes: 0.95, no: 0.05 } },
            q_3: { distribution: { '0': 0.95, '1': 0.0167, '2': 0.0167, '3': 0.0166 } },
          })
        }
        // 2e passe pour la choice grise (options permutées B,A) : concordante.
        return anthropicSingle({ A: 0.4, B: 0.6 })
      },
    })
    const result = await adapter.decide(
      [noulQ('q1'), choiceQ('q2', ['A', 'B']), noulQ('q3'), scoreQ('q4', 4)],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(calls, 2)
    assert.equal(bodies.length, 2)
    assert.equal((bodies[1].tool_choice as { name: string }).name, 'sde_decision')
    const toolText = (bodies[1].messages as Array<{ content: Array<{ text: string }> }>)[0].content[1].text
    assert.ok(toolText.includes('A=B | B=A'))
    assert.equal(result.decisions[0].source, 'anthropic_structured_single')
    assert.equal(result.decisions[1].source, 'anthropic_structured_consensus')
    assert.equal(result.decisions[1].kind === 'choice' ? result.decisions[1].answer : null, 'A')
    assert.equal((result.decisions[1] as ChoiceDecision).adaptiveDebiasTriggered, true)
    assert.equal(result.decisions[2].source, 'anthropic_structured_single')
    assert.equal(result.decisions[3].source, 'anthropic_structured_single')
    assert.equal(result.usage.apiCalls, 2)
    assert.equal(result.usage.adaptiveDebiasTriggered, 1)
  })

  it('batchMode est validé et propagé par la façade', () => {
    assert.throws(
      () => createDecisionEngine({ provider: 'kimi', apiKey: 'k', batchMode: 'turbo' as never }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', batchMode: 'turbo' as never }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => new AnthropicAdapter({ apiKey: 'k', batchMode: 'turbo' as never }),
      isCode('INVALID_INPUT'),
    )
    assert.equal(createDecisionEngine({ provider: 'kimi', apiKey: 'k', batchMode: 'multi' }) instanceof SheikhDecisionEngine, true)
    assert.equal(parseCliArgs(['--live', '--batch']).batch, true)
    assert.equal(ENGINE_VERSION, '1.4.0')
  })
})

describe('SDE v1.3 Lot 1 — défauts fin 2026, cached_tokens et réglage Mode B', () => {
  it('lit prompt_tokens_details.cached_tokens dans extractUsage et parseUsagePayload', async () => {
    const adapter = new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse(YES_NO, {
        prompt_tokens: 100,
        completion_tokens: 1,
        prompt_tokens_details: { cached_tokens: 40 },
      }),
    })
    const result = await adapter.decide([noulQ()], CTX())
    assert.equal(result.usage.promptTokens, 100)
    assert.equal(result.usage.completionTokens, 1)
    assert.equal(result.usage.cacheHitTokens, 40)
    assert.equal(result.usage.cacheMissTokens, 60)

    // Le champ DeepSeek prompt_cache_hit_tokens reste prioritaire.
    const priority = await new OpenAICompatibleAdapter({
      provider: 'deepseek',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse(YES_NO, {
        prompt_tokens: 100,
        completion_tokens: 1,
        prompt_cache_hit_tokens: 10,
        prompt_tokens_details: { cached_tokens: 40 },
      }),
    }).decide([noulQ()], CTX())
    assert.equal(priority.usage.cacheHitTokens, 10)
    assert.equal(priority.usage.cacheMissTokens, 90)

    assert.deepEqual(parseUsagePayload({ usage: {
      prompt_tokens: 100,
      completion_tokens: 1,
      prompt_tokens_details: { cached_tokens: 40 },
    } }), { promptTokens: 100, completionTokens: 1, cacheHitTokens: 40, cacheMissTokens: 60 })
    assert.deepEqual(parseUsagePayload({ usage: {
      prompt_tokens: 100,
      completion_tokens: 1,
      prompt_cache_hit_tokens: 10,
      prompt_tokens_details: { cached_tokens: 40 },
    } }), { promptTokens: 100, completionTokens: 1, cacheHitTokens: 10, cacheMissTokens: 90 })
    assert.deepEqual(parseUsagePayload({ usage: {
      prompt_tokens: 100, completion_tokens: 1, prompt_tokens_details: {},
    } }), { promptTokens: 100, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 100 })

    for (const details of [
      { cached_tokens: -1 },
      { cached_tokens: Number.NaN },
      { cached_tokens: '40' },
      { cached_tokens: Number.POSITIVE_INFINITY },
    ]) {
      assert.equal(parseUsagePayload({ usage: {
        prompt_tokens: 100, completion_tokens: 1, prompt_tokens_details: details,
      } }), undefined, JSON.stringify(details))
    }
    for (const details of [null, [], 'x', 42]) {
      assert.equal(parseUsagePayload({ usage: {
        prompt_tokens: 100, completion_tokens: 1, prompt_tokens_details: details,
      } }), undefined, JSON.stringify(details))
    }
    assert.equal(parseUsagePayload({ usage: {
      prompt_tokens: 100, completion_tokens: 1, prompt_cache_hit_tokens: -1,
    } }), undefined)
  })

  it('défauts fin 2026 : gpt-6-luna, kimi-k3.1-pro, claude-haiku-4-5 et maxTokens 160', async () => {
    assert.equal(OPENAI_COMPATIBLE_PRESETS.openai.defaultModel, 'gpt-6-luna')
    assert.equal(OPENAI_COMPATIBLE_PRESETS.kimi.defaultModel, 'kimi-k3.1-pro')
    assert.equal(ANTHROPIC_MODEL, 'claude-haiku-4-5')
    assert.equal(ANTHROPIC_DEFAULT_MAX_SINGLE_PASS_CONFIDENCE, 0.82)

    const bodies: Array<Record<string, unknown>> = []
    const adapter = new AnthropicAdapter({
      apiKey: 'k',
      fetch: async (_url, init) => {
        bodies.push(parseBody(init))
        return anthropicSingle({ yes: 0.99, no: 0.01 })
      },
    })
    const result = await adapter.decide([noulQ()], CTX({ minConfidence: 0.3 }))
    assert.equal(bodies[0].model, 'claude-haiku-4-5')
    assert.equal(bodies[0].max_tokens, 160)
    assert.equal(result.decisions[0].source, 'anthropic_structured_single')
    close(result.decisions[0].confidence, 0.82, 1e-6)
  })

  it('debias auto reste en 1 passe sur binaire p=0.94 et le plafond 0.82 rend strict minConfidence 0.80 atteignable', async () => {
    for (const question of [noulQ('n'), choiceQ('c', ['A', 'B'])]) {
      let calls = 0
      const adapter = new AnthropicAdapter({
        apiKey: 'k',
        fetch: async () => {
          calls += 1
          return question.kind === 'noul'
            ? anthropicSingle({ yes: 0.94, no: 0.06 })
            : anthropicSingle({ A: 0.94, B: 0.06 })
        },
      })
      const result = await adapter.decide([question], CTX({ minConfidence: 0.3 }))
      assert.equal(calls, 1, question.kind)
      assert.equal(result.decisions[0].source, 'anthropic_structured_single')
      assert.ok(result.decisions[0].confidence >= 0.80 && result.decisions[0].confidence <= 0.82 + 1e-9)
    }

    const strictAdapter = new AnthropicAdapter({
      apiKey: 'k',
      debias: 'none',
      fetch: async () => anthropicSingle({ yes: 0.99, no: 0.01 }),
    })
    const strictEngine = new SheikhDecisionEngine({
      adapter: strictAdapter,
      policy: SDE_FACTORY_PRESETS.strict.policy,
    })
    const strictResponse = await strictEngine.decide({ state: 'État strict Claude', questions: [noulQ()] })
    close(strictResponse.decisions[0].confidence, 0.82, 1e-6)
    assert.ok(strictResponse.decisions[0].confidence >= SDE_FACTORY_PRESETS.strict.policy.minConfidence)
    assert.notEqual(strictResponse.decisions[0].abstainReason, 'LOW_CONFIDENCE')
    // Avec un seuil d'entropie strict assoupli, le seuil minConfidence 0.80 est réellement accepté.
    const relaxedStrict = await new SheikhDecisionEngine({
      adapter: strictAdapter,
      policy: { ...SDE_FACTORY_PRESETS.strict.policy, maxNormalizedEntropy: 0.5 },
    }).decide({ state: 'État strict Claude', questions: [noulQ()] })
    assert.equal(relaxedStrict.decisions[0].recommendation, 'accept')
  })

  it('runLiveCli expose batchMode et bloque le budget avant tout appel réseau', async () => {
    const originalFetch = globalThis.fetch
    const originalKey = process.env.ANTHROPIC_API_KEY
    const originalExitCode = process.exitCode
    const originalLog = console.log
    const logs: string[] = []
    let networkCalls = 0
    globalThis.fetch = (async () => {
      networkCalls += 1
      throw new Error('réseau interdit')
    }) as typeof fetch
    process.env.ANTHROPIC_API_KEY = 'offline-test-key'
    console.log = (...args: unknown[]) => { logs.push(args.map(String).join(' ')) }
    try {
      await runLiveCli({ live: true, suite: 'generic', maxUsd: 0.001, provider: 'anthropic', batch: true })
      assert.equal(process.exitCode, 2)
    } finally {
      console.log = originalLog
      globalThis.fetch = originalFetch
      if (originalKey === undefined) delete process.env.ANTHROPIC_API_KEY
      else process.env.ANTHROPIC_API_KEY = originalKey
      process.exitCode = originalExitCode
    }
    assert.equal(networkCalls, 0)
    const report = JSON.parse(logs.join('\n')) as { readonly batchMode: string; readonly engineVersion: string }
    assert.equal(report.batchMode, 'multi')
    assert.equal(report.engineVersion, '1.4.0')
  })
})

describe('SDE v1.3 Lot 1 — FailoverDecisionAdapter et fallbacks de la façade', () => {
  it('bascule sur erreurs fournisseur/transitoires et inconnue, jamais sur INVALID_INPUT/INVALID_URL/NOT_CONFIGURED', async () => {
    for (const code of ['UPSTREAM_FAILED', 'TIMEOUT', 'MALFORMED_RESPONSE'] as const) {
      const primary = stubAdapter(() => { throw new SdeError(code, 429) })
      const secondary = stubAdapter(() => OK_RESULT)
      const failover = new FailoverDecisionAdapter({ adapters: [primary.adapter, secondary.adapter] })
      const result = await failover.decide([noulQ()], CTX())
      assert.deepEqual(result.decisions, OK_RESULT.decisions)
      assert.deepEqual(result.usage, OK_RESULT.usage)
      assert.equal(result.servedByFallback, true)
      assert.equal(primary.calls(), 1)
      assert.equal(secondary.calls(), 1)
      assert.equal(failover.failoverCount, 1)
      assert.equal(failover.lastUsedIndex, 1)
    }

    const unknownPrimary = stubAdapter(() => { throw new Error('secret sk-unknown-ne-doit-pas-fuiter') })
    const okSecondary = stubAdapter(() => OK_RESULT)
    const unknownFailover = new FailoverDecisionAdapter({ adapters: [unknownPrimary.adapter, okSecondary.adapter] })
    assert.deepEqual((await unknownFailover.decide([noulQ()], CTX())).decisions, OK_RESULT.decisions)
    assert.equal(unknownFailover.failoverCount, 1)

    for (const code of ['INVALID_INPUT', 'INVALID_URL', 'NOT_CONFIGURED'] as const) {
      const primary = stubAdapter(() => { throw new SdeError(code) })
      const secondary = stubAdapter(() => OK_RESULT)
      const failover = new FailoverDecisionAdapter({ adapters: [primary.adapter, secondary.adapter] })
      const error = await captureError(failover.decide([noulQ()], CTX()))
      assert.equal((error as { code?: string }).code, code)
      assert.equal(primary.calls(), 1)
      assert.equal(secondary.calls(), 0)
      assert.equal(failover.failoverCount, 0)
    }

    // Tous les membres échouent sur erreur inconnue : erreur SdeError sûre, zéro fuite.
    const secret = 'secret-sk-ne-doit-jamais-fuiter'
    const allFail = new FailoverDecisionAdapter({
      adapters: [
        stubAdapter(() => { throw new Error(secret) }).adapter,
        stubAdapter(() => { throw new Error(`encore ${secret}`) }).adapter,
      ],
    })
    const leakError = await captureError(allFail.decide([noulQ()], CTX()))
    assert.equal((leakError as { code?: string }).code, 'UPSTREAM_FAILED')
    assert.ok(!leakError.message.includes(secret))
    assert.ok(!String(leakError).includes(secret))
  })

  it('circuit breaker : cooldown avec horloge injectée et retente le primaire si tous en cooldown', async () => {
    let nowMs = 0
    const primary = stubAdapter(() => { throw new SdeError('UPSTREAM_FAILED') })
    const secondary = stubAdapter(() => OK_RESULT)
    const failover = new FailoverDecisionAdapter({
      adapters: [primary.adapter, secondary.adapter],
      circuitBreakerThreshold: 2,
      circuitBreakerCooldownMs: 1_000,
      now: () => nowMs,
    })
    await failover.decide([noulQ()], CTX())
    await failover.decide([noulQ()], CTX())
    assert.equal(primary.calls(), 2)
    assert.equal(secondary.calls(), 2)
    assert.equal(failover.failoverCount, 2)
    await failover.decide([noulQ()], CTX())
    assert.equal(primary.calls(), 2, 'primaire en cooldown, non rappelé')
    assert.equal(secondary.calls(), 3)
    nowMs = 1_000
    await failover.decide([noulQ()], CTX())
    assert.equal(primary.calls(), 3, 'cooldown expiré, primaire retenté')

    // Tous en cooldown : retente le primaire en dernier recours.
    let primaryShouldFail = true
    let primaryCalls = 0
    const flakyPrimary = stubAdapter(() => {
      if (primaryShouldFail) throw new SdeError('UPSTREAM_FAILED')
      return OK_RESULT
    })
    const failingSecondary = stubAdapter(() => { throw new SdeError('UPSTREAM_FAILED') })
    let clock = 0
    const allCooldown = new FailoverDecisionAdapter({
      adapters: [flakyPrimary.adapter, failingSecondary.adapter],
      circuitBreakerThreshold: 1,
      circuitBreakerCooldownMs: 5_000,
      now: () => clock,
    })
    const firstError = await captureError(allCooldown.decide([noulQ()], CTX()))
    assert.equal((firstError as { code?: string }).code, 'UPSTREAM_FAILED')
    assert.equal(flakyPrimary.calls(), 1)
    assert.equal(failingSecondary.calls(), 1)
    primaryShouldFail = false
    assert.equal(await allCooldown.decide([noulQ()], CTX()), OK_RESULT)
    primaryCalls = flakyPrimary.calls()
    assert.equal(primaryCalls, 2, 'primaire retenté malgré le cooldown')
    assert.equal(failingSecondary.calls(), 1, 'secondaire en cooldown non rappelé')
    assert.equal(allCooldown.lastUsedIndex, 0)
    assert.equal(allCooldown.failoverCount, 0)
    void clock
  })

  it('valide la liste et expose rubricHash, cacheScope, costRates max et plafond le plus strict', async () => {
    assert.throws(() => new FailoverDecisionAdapter({ adapters: [] }), isCode('INVALID_INPUT'))
    assert.throws(
      () => new FailoverDecisionAdapter({ adapters: [stubAdapter(() => OK_RESULT).adapter], circuitBreakerThreshold: 0 }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => new FailoverDecisionAdapter({ adapters: [stubAdapter(() => OK_RESULT).adapter], circuitBreakerCooldownMs: -1 }),
      isCode('INVALID_INPUT'),
    )
    assert.throws(
      () => new FailoverDecisionAdapter({ adapters: [{ decide: async () => OK_RESULT, maxSinglePassConfidence: 0.95 } as DecisionAdapter] }),
      isCode('INVALID_INPUT'),
    )

    const cheap = stubAdapter(() => OK_RESULT, {
      rubricHash: 'r1',
      cacheScope: 'c1',
      costRates: {
        offPeak: { cacheHitInput: 0.003, cacheMissInput: 0.15, output: 0.6 },
        peak: { cacheHitInput: 0.006, cacheMissInput: 0.3, output: 1.2 },
      },
    })
    const claude = stubAdapter(() => { throw new SdeError('UPSTREAM_FAILED') }, {
      rubricHash: 'r2',
      cacheScope: 'c2',
      costRates: {
        offPeak: { cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 },
        peak: { cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 },
      },
      maxSinglePassConfidence: 0.82,
    })
    const stricter = stubAdapter(() => { throw new SdeError('UPSTREAM_FAILED') }, {
      maxSinglePassConfidence: 0.80,
    })
    const failover = new FailoverDecisionAdapter({ adapters: [cheap.adapter, claude.adapter, stricter.adapter] })
    assert.match(failover.rubricHash, /^[0-9a-f]{32}$/)
    assert.match(failover.cacheScope, /^[0-9a-f]{32}$/)
    assert.notEqual(failover.rubricHash, 'r1')
    assert.notEqual(failover.cacheScope, 'c1')
    assert.deepEqual(failover.costRates, {
      offPeak: { cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 },
      peak: { cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 },
    })
    assert.equal(failover.maxSinglePassConfidence, 0.80)
  })

  it('createDecisionEngine({ fallbacks }) bascule sur 429 puis réussit, avec garde-fous SSRF et validation', async () => {
    let primaryCalls = 0
    let fallbackCalls = 0
    const engine = createDecisionEngine({
      provider: 'openai',
      apiKey: 'primary-key',
      maxRetries: 0,
      fetch: async () => {
        primaryCalls += 1
        return new Response('rate limited', { status: 429 })
      },
      fallbacks: [{
        provider: 'kimi',
        apiKey: 'fallback-key',
        model: 'kimi-k3.1-pro',
        maxRetries: 0,
        fetch: async () => {
          fallbackCalls += 1
          return responseWithLogprobs(YES_NO)
        },
      }],
    })
    const result = await engine.decide({ state: 'État fallback', questions: [noulQ('n')] })
    assert.equal(primaryCalls, 1)
    assert.equal(fallbackCalls, 1)
    assert.equal(result.decisions[0].source, 'openai_compatible_logprobs')
    assert.equal(result.decisions[0].kind === 'noul' ? result.decisions[0].answer : null, true)
    assert.equal(result.usage.apiCalls, 1)

    for (const fallbacks of [
      'non',
      [null],
      [{ provider: 'kimi', apiKey: '' }],
      [{ provider: 'anthropic', apiKey: 'k2', headers: { 'X-Title': 'x' } }],
      [{ provider: 'kimi', apiKey: 'k2', batchMode: 'turbo' }],
      [{ provider: 'custom', apiKey: 'k2', model: 'm', endpoint: 'https://127.0.0.1/v1' }],
      [{ provider: 'kimi', apiKey: 'k2', allowPrivateNetwork: true }],
    ] as const) {
      assert.throws(
        () => createDecisionEngine({
          provider: 'deepseek',
          apiKey: 'k',
          fallbacks: fallbacks as never,
        }),
        (error: unknown) => error instanceof SdeError && (error.code === 'INVALID_INPUT' || error.code === 'INVALID_URL'),
        JSON.stringify(fallbacks),
      )
    }
  })
})

describe('SDE v1.3 Lot 1 — régressions passe 2 (audit indépendant)', () => {
  it('parseUsagePayload rejette cached_tokens > prompt_tokens et extractUsage borne cacheHitTokens', async () => {
    assert.equal(parseUsagePayload({ usage: {
      prompt_tokens: 100,
      completion_tokens: 1,
      prompt_tokens_details: { cached_tokens: 500 },
    } }), undefined)
    assert.equal(parseUsagePayload({ usage: {
      prompt_tokens: 100,
      completion_tokens: 1,
      prompt_cache_hit_tokens: 500,
    } }), undefined)

    const detailsBounded = await new OpenAICompatibleAdapter({
      provider: 'openai',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse(YES_NO, {
        prompt_tokens: 100,
        completion_tokens: 1,
        prompt_tokens_details: { cached_tokens: 500 },
      }),
    }).decide([noulQ()], CTX())
    assert.equal(detailsBounded.usage.promptTokens, 100)
    assert.equal(detailsBounded.usage.cacheHitTokens, 0)
    assert.equal(detailsBounded.usage.cacheMissTokens, 100)

    const directBounded = await new OpenAICompatibleAdapter({
      provider: 'deepseek',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse(YES_NO, {
        prompt_tokens: 100,
        completion_tokens: 1,
        prompt_cache_hit_tokens: 500,
      }),
    }).decide([noulQ()], CTX())
    assert.equal(directBounded.usage.promptTokens, 100)
    assert.equal(directBounded.usage.cacheHitTokens, 0)
    assert.equal(directBounded.usage.cacheMissTokens, 100)

    // Si prompt_cache_hit_tokens est présent mais invalide, ne pas basculer vers cached_tokens.
    const invalidDirect = await new OpenAICompatibleAdapter({
      provider: 'deepseek',
      apiKey: 'k',
      fetch: async () => openAiSingleResponse(YES_NO, {
        prompt_tokens: 100,
        completion_tokens: 1,
        prompt_cache_hit_tokens: -5,
        prompt_tokens_details: { cached_tokens: 40 },
      }),
    }).decide([noulQ()], CTX())
    assert.equal(invalidDirect.usage.cacheHitTokens, 0)
    assert.equal(invalidDirect.usage.cacheMissTokens, 100)
  })

  it('alignBatchSlots laisse les slots à null sur tokens fusionnés [:A] et replie vers evaluateQuestion', async () => {
    let calls = 0
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        calls += 1
        const body = parseBody(init)
        const messages = body.messages as Array<{ content: string }>
        if (messages[2].content.includes('<sde_batch>')) {
          const content = [
            { token: '1', logprob: -0.01, top_logprobs: [{ token: '1', logprob: -0.01 }] },
            { token: ':A', logprob: -0.01, top_logprobs: [{ token: ':A', logprob: -0.01 }] },
            { token: '\n', logprob: -0.01, top_logprobs: [{ token: '\n', logprob: -0.01 }] },
            { token: '2', logprob: -0.01, top_logprobs: [{ token: '2', logprob: -0.01 }] },
            { token: ':B', logprob: -0.01, top_logprobs: [{ token: ':B', logprob: -0.01 }] },
          ]
          return new Response(JSON.stringify({
            choices: [{ message: { role: 'assistant', content: '' }, logprobs: { content } }],
            usage: { prompt_tokens: 200, completion_tokens: 5, prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: 200 },
          }), { status: 200, headers: { 'Content-Type': 'application/json' } })
        }
        return responseWithLogprobs([['A', ln(0.99)], ['B', ln(0.01)]])
      },
    })
    const result = await adapter.decide(
      [choiceQ('q1', ['A', 'B']), choiceQ('q2', ['A', 'B'])],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(calls, 3, '1 appel batch rejeté proprement + 2 appels ciblés')
    assert.equal(result.decisions.length, 2)
    for (const decision of result.decisions) {
      assert.equal(decision.recommendation, 'accept')
      assert.equal(decision.abstainReason, undefined)
      assert.ok(decision.coveredMass > 0.9)
      assert.equal(decision.kind === 'choice' ? decision.answer : null, 'A')
    }
  })

  it('combineCyclic mixte (abstain_no_logprobs + logprobs) abstient proprement dans SheikhDecisionEngine', async () => {
    for (const firstHasLogprobs of [true, false]) {
      let pass = 0
      const adapter = new OpenAICompatibleAdapter({
        provider: 'kimi',
        apiKey: 'k',
        fallbackMode: 'abstain',
        fetch: async () => {
          pass += 1
          const withLogprobs = (pass === 1) === firstHasLogprobs
          return withLogprobs
            ? responseWithLogprobs([['A', ln(0.9)], ['B', ln(0.1)]])
            : responseWithLogprobs(null)
        },
      })
      const engine = new SheikhDecisionEngine({ adapter, policy: PERMISSIVE })
      const response = await engine.decide({
        state: 'État mixte cyclique',
        questions: [choiceQ('c', ['A', 'B'], 'cyclic')],
      })
      const decision = response.decisions[0]
      assert.equal(pass, 2)
      assert.equal(decision.source, 'openai_compatible_abstain_no_logprobs')
      assert.equal(decision.coveredMass, 0)
      assert.deepEqual(decision.probabilities, [0.5, 0.5])
      assert.equal(decision.recommendation, 'abstain')
      assert.equal(decision.abstainReason, 'LOW_COVERED_MASS')
    }
  })

  it('cacheScope distingue batchMode single et multi en Mode A et Mode B', () => {
    const oaDefault = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k' })
    const oaSingle = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', batchMode: 'single' })
    const oaMulti = new OpenAICompatibleAdapter({ provider: 'kimi', apiKey: 'k', batchMode: 'multi' })
    assert.equal(oaDefault.cacheScope, oaSingle.cacheScope)
    assert.notEqual(oaSingle.cacheScope, oaMulti.cacheScope)

    const dsSingle = new DeepSeekAdapter({ apiKey: 'k', batchMode: 'single' })
    const dsMulti = new DeepSeekAdapter({ apiKey: 'k', batchMode: 'multi' })
    assert.notEqual(dsSingle.cacheScope, dsMulti.cacheScope)

    const antDefault = new AnthropicAdapter({ apiKey: 'k' })
    const antSingle = new AnthropicAdapter({ apiKey: 'k', batchMode: 'single' })
    const antMulti = new AnthropicAdapter({ apiKey: 'k', batchMode: 'multi' })
    assert.equal(antDefault.cacheScope, antSingle.cacheScope)
    assert.notEqual(antSingle.cacheScope, antMulti.cacheScope)
  })

  it('batchMode multi demande 1: <SYMBOLE> avec espace, résout les découpages BPE en 1 appel et rejette [: C]', async () => {
    const bodies: Array<Record<string, unknown>> = []
    let calls = 0
    const adapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        calls += 1
        bodies.push(parseBody(init))
        const content = [
          { token: '1', logprob: -0.01, top_logprobs: [{ token: '1', logprob: -0.01 }] },
          { token: ':', logprob: -0.01, top_logprobs: [{ token: ':', logprob: -0.01 }] },
          {
            token: ' C',
            logprob: ln(0.98),
            top_logprobs: [
              { token: ' C', logprob: ln(0.98) },
              { token: ' A', logprob: ln(0.01) },
              { token: ' B', logprob: ln(0.01) },
            ],
          },
          { token: '\n', logprob: -0.01, top_logprobs: [{ token: '\n', logprob: -0.01 }] },
          { token: '2', logprob: -0.01, top_logprobs: [{ token: '2', logprob: -0.01 }] },
          { token: ': ', logprob: -0.01, top_logprobs: [{ token: ': ', logprob: -0.01 }] },
          {
            token: 'B',
            logprob: ln(0.99),
            top_logprobs: [
              { token: 'B', logprob: ln(0.99) },
              { token: 'A', logprob: ln(0.01) },
            ],
          },
          { token: '\n', logprob: -0.01, top_logprobs: [{ token: '\n', logprob: -0.01 }] },
          { token: '3', logprob: -0.01, top_logprobs: [{ token: '3', logprob: -0.01 }] },
          { token: ':', logprob: -0.01, top_logprobs: [{ token: ':', logprob: -0.01 }] },
          { token: ' ', logprob: -0.01, top_logprobs: [{ token: ' ', logprob: -0.01 }] },
          {
            token: 'N',
            logprob: ln(0.96),
            top_logprobs: [
              { token: 'N', logprob: ln(0.96) },
              { token: 'Y', logprob: ln(0.04) },
            ],
          },
          { token: '\n', logprob: -0.01, top_logprobs: [{ token: '\n', logprob: -0.01 }] },
          { token: '4', logprob: -0.01, top_logprobs: [{ token: '4', logprob: -0.01 }] },
          { token: ':', logprob: -0.01, top_logprobs: [{ token: ':', logprob: -0.01 }] },
          {
            token: ' 3',
            logprob: ln(0.94),
            top_logprobs: [
              { token: ' 3', logprob: ln(0.94) },
              { token: ' 2', logprob: ln(0.04) },
              { token: ' 1', logprob: ln(0.01) },
              { token: ' 0', logprob: ln(0.01) },
            ],
          },
        ]
        return new Response(JSON.stringify({
          choices: [{ message: { role: 'assistant', content: '' }, logprobs: { content } }],
          usage: { prompt_tokens: 300, completion_tokens: 16, prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: 300 },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      },
    })
    const result = await adapter.decide(
      [choiceQ('q1', ['A', 'B', 'C']), choiceQ('q2', ['A', 'B']), noulQ('q3'), scoreQ('q4', 4)],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(calls, 1)
    assert.equal(result.usage.apiCalls, 1)
    const batchMessage = (bodies[0].messages as Array<{ content: string }>)[2].content
    assert.ok(batchMessage.includes('1: &lt;SYMBOLE&gt;, 2: &lt;SYMBOLE&gt;'))
    assert.equal(result.decisions[0].kind === 'choice' ? result.decisions[0].answer : null, 'C')
    assert.equal(result.decisions[1].kind === 'choice' ? result.decisions[1].answer : null, 'B')
    assert.equal(result.decisions[2].kind === 'noul' ? result.decisions[2].answer : null, false)
    assert.equal(result.decisions[3].kind === 'score' ? result.decisions[3].roundedScore : null, 3)
    for (const decision of result.decisions) {
      assert.equal(decision.source, 'openai_compatible_logprobs')
      assert.equal(decision.recommendation, 'accept')
      assert.ok(decision.coveredMass > 0.99)
    }

    // Cas toxique [: C] (deux-points fusionnés avec espace+symbole dans le même token) : rejet vers evaluateQuestion.
    let toxicCalls = 0
    const toxicAdapter = new OpenAICompatibleAdapter({
      provider: 'kimi',
      apiKey: 'k',
      batchMode: 'multi',
      fetch: async (_url, init) => {
        toxicCalls += 1
        const body = parseBody(init)
        const messages = body.messages as Array<{ content: string }>
        if (messages[2].content.includes('<sde_batch>')) {
          const content = [
            { token: '1', logprob: -0.01, top_logprobs: [{ token: '1', logprob: -0.01 }] },
            { token: ': C', logprob: -0.01, top_logprobs: [{ token: ': C', logprob: -0.01 }] },
            { token: '\n', logprob: -0.01, top_logprobs: [{ token: '\n', logprob: -0.01 }] },
            { token: '2', logprob: -0.01, top_logprobs: [{ token: '2', logprob: -0.01 }] },
            { token: ': ', logprob: -0.01, top_logprobs: [{ token: ': ', logprob: -0.01 }] },
            {
              token: 'B',
              logprob: ln(0.99),
              top_logprobs: [
                { token: 'B', logprob: ln(0.99) },
                { token: 'A', logprob: ln(0.01) },
              ],
            },
          ]
          return new Response(JSON.stringify({
            choices: [{ message: { role: 'assistant', content: '' }, logprobs: { content } }],
            usage: { prompt_tokens: 200, completion_tokens: 6, prompt_cache_hit_tokens: 0, prompt_cache_miss_tokens: 200 },
          }), { status: 200, headers: { 'Content-Type': 'application/json' } })
        }
        return responseWithLogprobs([['C', ln(0.98)], ['A', ln(0.01)], ['B', ln(0.01)]])
      },
    })
    const toxicResult = await toxicAdapter.decide(
      [choiceQ('q1', ['A', 'B', 'C']), choiceQ('q2', ['A', 'B'])],
      CTX({ minConfidence: 0.3 }),
    )
    assert.equal(toxicCalls, 2, '1 appel batch + 1 repli ciblé pour q1 uniquement')
    assert.equal(toxicResult.decisions[0].kind === 'choice' ? toxicResult.decisions[0].answer : null, 'C')
    assert.equal(toxicResult.decisions[1].kind === 'choice' ? toxicResult.decisions[1].answer : null, 'B')
    for (const decision of toxicResult.decisions) {
      assert.equal(decision.recommendation, 'accept')
      assert.equal(decision.abstainReason, undefined)
    }
  })
})
