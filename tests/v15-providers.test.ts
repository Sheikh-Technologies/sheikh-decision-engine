import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  createDecisionEngine,
  OpenAICompatibleAdapter,
  SdeError,
  type SdeFetch,
} from '../src/index.ts'

function mockLogprobsFetch(token: string, logprob = -0.05): { fetch: SdeFetch; urls: string[] } {
  const urls: string[] = []
  const fetch: SdeFetch = async (input) => {
    urls.push(String(input))
    return new Response(
      JSON.stringify({
        choices: [
          {
            message: { content: token },
            logprobs: {
              content: [
                {
                  token,
                  logprob,
                  top_logprobs: [
                    { token, logprob },
                    { token: token === 'Y' ? 'N' : 'Y', logprob: -3.2 },
                  ],
                },
              ],
            },
          },
        ],
        usage: { prompt_tokens: 120, completion_tokens: 1 },
      }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    )
  }
  return { fetch, urls }
}

describe('SDE v1.5 — presets Gemini et Ollama local (0 $)', () => {
  it('gemini preset ancre generativelanguage.googleapis.com en HTTPS strict', async () => {
    const mock = mockLogprobsFetch('Y')
    const engine = createDecisionEngine({
      provider: 'gemini',
      apiKey: 'test-gemini-key',
      fetch: mock.fetch,
    })
    const res = await engine.decide({
      state: 'Montant facture : 42 CHF',
      questions: [{ id: 'q1', kind: 'noul', prompt: 'Montant positif ?' }],
    })
    assert.equal(res.decisions[0].answer, true)
    assert.equal(
      mock.urls[0],
      'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
    )
  })

  it('ollama refuse le loopback sans allowPrivateNetwork: true (défense SSRF)', () => {
    assert.throws(
      () =>
        new OpenAICompatibleAdapter({
          provider: 'ollama',
          apiKey: 'ollama',
        }),
      (err: unknown) => err instanceof SdeError && err.code === 'INVALID_URL',
    )
  })

  it('ollama refuse HTTP vers un hôte non-loopback même avec allowPrivateNetwork: true', () => {
    assert.throws(
      () =>
        new OpenAICompatibleAdapter({
          provider: 'ollama',
          apiKey: 'ollama',
          endpoint: 'http://192.168.1.50:11434/v1/chat/completions',
          allowedHosts: ['192.168.1.50'],
          allowPrivateNetwork: true,
        }),
      (err: unknown) => err instanceof SdeError && err.code === 'INVALID_URL',
    )
  })

  it('ollama local fonctionne sur 127.0.0.1 avec coût garanti à 0 $', async () => {
    const mock = mockLogprobsFetch('Y')
    const engine = createDecisionEngine({
      provider: 'ollama',
      apiKey: 'ollama',
      allowPrivateNetwork: true,
      fetch: mock.fetch,
    })
    const res = await engine.decide({
      state: 'Statut : ok',
      questions: [{ id: 'q_local', kind: 'noul', prompt: 'Valide ?' }],
    })
    assert.equal(res.decisions[0].answer, true)
    assert.equal(mock.urls[0], 'http://127.0.0.1:11434/v1/chat/completions')
    assert.equal(res.usage.estimatedCostUsdPeak, 0)
    assert.equal(res.usage.estimatedCostUsdOffPeak, 0)
  })
})
