export type TopEntry = readonly [token: string, logprob: number]

export interface FakeUsage {
  readonly prompt_tokens?: number
  readonly completion_tokens?: number
  readonly prompt_cache_hit_tokens?: number
  readonly prompt_cache_miss_tokens?: number
}

export function parseBody(init: RequestInit | undefined): Record<string, unknown> {
  if (!init || typeof init.body !== 'string') throw new Error('Corps de requête absent')
  return JSON.parse(init.body) as Record<string, unknown>
}

export function messagesOf(body: Record<string, unknown>): Array<{ role: string; content: string }> {
  return body.messages as Array<{ role: string; content: string }>
}

export function questionIdFromBody(body: Record<string, unknown>): string {
  const messages = messagesOf(body)
  const block = messages[messages.length - 1]?.content ?? messages[2]?.content ?? ''
  const match = /<sde_id>([^<]+)<\/sde_id>/.exec(block)
  return match?.[1] ?? ''
}

export function responseWithLogprobs(
  top: readonly TopEntry[] | null,
  options: { readonly content?: string; readonly usage?: FakeUsage } = {},
): Response {
  const payload: Record<string, unknown> = {
    choices: [
      {
        message: { role: 'assistant', content: options.content ?? '' },
        ...(top === null
          ? {}
          : {
              logprobs: {
                content: [
                  {
                    token: top[0]?.[0] ?? '',
                    logprob: top[0]?.[1] ?? 0,
                    top_logprobs: top.map(([token, logprob]) => ({ token, logprob })),
                  },
                ],
              },
            }),
      },
    ],
    usage: {
      prompt_tokens: 100,
      completion_tokens: 1,
      prompt_cache_hit_tokens: 0,
      prompt_cache_miss_tokens: 100,
      ...options.usage,
    },
  }
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  })
}

export function responseJsonContent(
  content: string,
  options: { readonly usage?: FakeUsage } = {},
): Response {
  const payload = {
    choices: [{ message: { role: 'assistant', content } }],
    usage: {
      prompt_tokens: 120,
      completion_tokens: 4,
      prompt_cache_hit_tokens: 0,
      prompt_cache_miss_tokens: 120,
      ...options.usage,
    },
  }
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  })
}

export async function captureError(promise: Promise<unknown> | (() => Promise<unknown>)): Promise<Error & { code?: string; status?: number }> {
  try {
    await (typeof promise === 'function' ? promise() : promise)
  } catch (error) {
    return error as Error & { code?: string; status?: number }
  }
  throw new Error('Une erreur était attendue, mais la promesse a réussi.')
}

export function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

export function close(actual: number, expected: number, tolerance = 1e-9): void {
  if (Math.abs(actual - expected) > tolerance) {
    throw new Error(`Valeur ${actual} différente de ${expected} ± ${tolerance}`)
  }
}
