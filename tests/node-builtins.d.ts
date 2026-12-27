declare module 'node:test' {
  export function describe(name: string, fn: () => void | Promise<void>): void
  export function it(name: string, fn: () => void | Promise<void>): void
  export function test(name: string, fn: () => void | Promise<void>): void
  export function beforeEach(fn: () => void | Promise<void>): void
  export function afterEach(fn: () => void | Promise<void>): void
}

declare module 'node:assert/strict' {
  type AssertionErrorMatcher = RegExp | ((error: unknown) => boolean)
  interface Assert {
    equal(actual: unknown, expected: unknown, message?: string): void
    notEqual(actual: unknown, expected: unknown, message?: string): void
    deepEqual(actual: unknown, expected: unknown, message?: string): void
    ok(value: unknown, message?: string): asserts value
    match(value: string, pattern: RegExp, message?: string): void
    throws(fn: () => unknown, error?: unknown, message?: string): void
    doesNotThrow(fn: () => unknown, error?: unknown, message?: string): void
    rejects(promise: Promise<unknown> | (() => Promise<unknown>), error?: AssertionErrorMatcher, message?: string): Promise<void>
  }
  const assert: Assert
  export default assert
}

declare module 'node:url' {
  export function fileURLToPath(url: string | URL): string
}

declare const process: {
  argv: string[]
  env: Record<string, string | undefined>
  exitCode?: number
  stdout: { write(text: string): boolean }
}
