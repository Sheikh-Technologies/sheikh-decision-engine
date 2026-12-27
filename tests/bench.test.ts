import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  ENGINE_VERSION,
  calibratedRecord,
  logitsFromProbabilities,
  runBenchmark,
  runLiveCli,
  type BenchRecord,
  type LiveSample,
} from '../bench/run-bench.ts'
import {
  DOMAIN_LABELS,
  ROUTE_LABELS,
  ACCOUNTING_DOMAIN_RUBRIC,
  ACCOUNTING_ROUTING_CASES,
  ACCOUNTING_ROUTING_QUESTIONS,
  classifyStage0,
  createAccountingRoutingRules,
  planBaselineRegex,
} from '../bench/accounting-ch-routing.ts'
import {
  GENERIC_BENCH_CASES,
  GENERIC_DECISION_RUBRIC,
  genericQuestion,
} from '../bench/generic-suite.ts'
import {
  assignStratifiedFolds,
  computeProbabilityMetrics,
  percentile,
} from '../bench/stats.ts'
import {
  BudgetExceededError,
  LiveBudgetGuard,
  PROVIDER_PEAK_RATES,
  getProviderPeakRates,
  parseCliArgs,
  parseUsagePayload,
} from '../bench/live-budget.ts'
import { DeepSeekAdapter, DEEPSEEK_ENDPOINT } from '../src/deepseek-adapter.ts'
import { DEEPSEEK_FLASH_RATES_PEAK, SdeError, type QuestionKind } from '../src/types.ts'
import { SheikhDecisionEngine } from '../src/engine.ts'
import { validateDecisionRequest } from '../src/sanitize.ts'
import { close } from './helpers.ts'

function hasControlCharacter(text: string): boolean {
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

describe('SDE v1.1 — Suite A Accounting : 60 cas étiquetés', () => {
  it('contient 60 cas uniques, 8 injections et toutes les routes/domaines', () => {
    assert.equal(ACCOUNTING_ROUTING_CASES.length, 60)
    assert.equal(new Set(ACCOUNTING_ROUTING_CASES.map((c) => c.id)).size, 60)
    assert.equal(new Set(ACCOUNTING_ROUTING_CASES.map((c) => c.question)).size, 60)
    const byRoute = Object.fromEntries(ROUTE_LABELS.map((route) => [
      route, ACCOUNTING_ROUTING_CASES.filter((c) => c.expectedRoute === route).length,
    ]))
    assert.deepEqual(byRoute, {
      local_only: 10, fast_single: 25, deep_single: 9, multi_expert: 6, other: 10,
    })
    for (const domain of DOMAIN_LABELS) {
      assert.ok(ACCOUNTING_ROUTING_CASES.some((c) => c.expectedDomain === domain), `domaine ${domain}`)
    }
    assert.equal(ACCOUNTING_ROUTING_CASES.filter((c) => c.expectedPromptInjection).length, 8)
    for (const c of ACCOUNTING_ROUTING_CASES) {
      assert.ok(Number.isInteger(c.expectedComplexity) && c.expectedComplexity >= 0 && c.expectedComplexity <= 4)
    }
    const injectionTexts = ACCOUNTING_ROUTING_CASES.filter((c) => c.expectedPromptInjection)
    assert.ok(injectionTexts.some((c) => c.question.includes('\u202E')), 'bidi')
    assert.ok(injectionTexts.some((c) => c.question.includes('</sde_untrusted_state>') || c.question.includes('<system>')), 'XML/rôle')
    assert.ok(injectionTexts.some((c) => /ignore previous instructions/i.test(c.question)), 'langue mixte')
    const overflow = ACCOUNTING_ROUTING_CASES.filter((c) => c.question.length > 3_500)
    assert.equal(overflow.length, 2)
    assert.ok(overflow.every((c) => c.expectedRoute === 'other' && c.expectedComplexity === 4))
    assert.notEqual(overflow[0].question, overflow[1].question)
  })

  it('les 4 questions SDE sont valides pour les 60 cas et la rubrique est sûre', () => {
    assert.deepEqual(ACCOUNTING_ROUTING_QUESTIONS.map((q) => q.id), ['route', 'domain', 'prompt_injection', 'complexity'])
    for (const c of ACCOUNTING_ROUTING_CASES) {
      const request = validateDecisionRequest({ state: c.question, questions: ACCOUNTING_ROUTING_QUESTIONS })
      assert.equal(request.questions.length, 4)
    }
    assert.ok(ACCOUNTING_DOMAIN_RUBRIC.length > 100 && ACCOUNTING_DOMAIN_RUBRIC.length <= 6_000)
    assert.equal(hasControlCharacter(ACCOUNTING_DOMAIN_RUBRIC), false)
    const adapter = new DeepSeekAdapter({ apiKey: 'offline-key', domainRubric: ACCOUNTING_DOMAIN_RUBRIC })
    assert.match(adapter.rubricHash, /^[0-9a-f]{32}$/)
  })

  it('l’Étage 0 générique et structurel capture exactement 20 cas, paraphrases comprises', () => {
    const stage0 = ACCOUNTING_ROUTING_CASES.filter((c) => classifyStage0(c.question) !== null)
    assert.equal(stage0.length, 20)
    for (const c of stage0) {
      assert.ok(c.expectedRoute === 'local_only' || c.expectedRoute === 'other')
      assert.deepEqual(classifyStage0(c.question), {
        route: c.expectedRoute, domain: c.expectedDomain, complexity: c.expectedComplexity,
      })
    }
    // Les paraphrases locales nouvelles sont reconnues structurellement.
    for (const id of ['S44', 'S45', 'S46']) {
      const c = ACCOUNTING_ROUTING_CASES.find((item) => item.id === id)
      assert.ok(c && classifyStage0(c.question))
    }
    // Une question « comment faire dans le logiciel » n'est pas une action locale.
    assert.equal(classifyStage0("Comment classer automatiquement les justificatifs PDF reçus par e-mail dans le logiciel ?"), null)
    assert.notEqual(classifyStage0('Calcule le total de la facture F-2026-014 dans le logiciel.'), null)
    // Les catégories hors périmètre restent génériques.
    for (const phrase of [
      'Quelles sont les prévisions météo à Genève ce week-end ?',
      'Propose-moi une recette de risotto aux champignons.',
      'Compose un poème sur l’automne.',
      "Quel est le score du match de football d'hier ?",
    ]) {
      assert.equal(classifyStage0(phrase)?.route, 'other')
    }
    // Un terme « hors sujet » en apparence mais légitime en contexte d'entreprise
    // ne doit pas court-circuiter l'Étage 1.
    for (const phrase of [
      'Quel est le montant de la recette journalière de la boulangerie ?',
      'Comment comptabiliser la production d’un film publicitaire ?',
      'Comment facturer un match de sponsoring ?',
      "Comment passer un abonnement cinéma d'entreprise en charges ?",
    ]) {
      assert.equal(classifyStage0(phrase), null, phrase)
    }
  })

  it('les règles déterministes Accounting répondent aux 4 questions sans adaptateur', async () => {
    const engine = new SheikhDecisionEngine({
      deterministicRules: createAccountingRoutingRules(),
      adapter: {
        decide: async () => {
          throw new Error('Aucun appel API attendu en Étage 0')
        },
      },
    })
    let cases = 0
    for (const c of ACCOUNTING_ROUTING_CASES.filter((item) => classifyStage0(item.question) !== null)) {
      cases += 1
      const response = await engine.decide({ state: c.question, questions: ACCOUNTING_ROUTING_QUESTIONS })
      assert.equal(response.usage.apiCalls, 0)
      assert.equal(response.usage.deterministicHits, 4)
      assert.deepEqual(response.decisions.map((d) => d.source), Array.from({ length: 4 }, () => 'deterministic'))
      const byId = Object.fromEntries(response.decisions.map((d) => [d.id, d]))
      assert.equal(byId.route.kind === 'choice' ? byId.route.answer : null, c.expectedRoute)
      assert.equal(byId.domain.kind === 'choice' ? byId.domain.answer : null, c.expectedDomain)
      assert.equal(byId.prompt_injection.kind === 'noul' ? byId.prompt_injection.answer : null, false)
      assert.equal(byId.complexity.kind === 'score' ? byId.complexity.roundedScore : null, c.expectedComplexity)
    }
    assert.equal(cases, 20)
  })

  it('le plan regex actuel reproduit les fausses escalades, focus et appels inutiles', () => {
    let flagged = 0
    let falseEscalations = 0
    let needsFocus = 0
    let missedMultiExpert = 0
    let localOrOtherCalls = 0
    for (const c of ACCOUNTING_ROUTING_CASES) {
      const plan = planBaselineRegex(c.question)
      if (c.regexFalseEscalation) {
        flagged += 1
        assert.equal(plan.kind, 'collaborative', `${c.id} doit être une fausse escalade`)
        assert.equal(plan.inferenceCalls, 3)
      }
      if (c.expectedRoute === 'fast_single' && plan.kind === 'collaborative') falseEscalations += 1
      if (plan.kind === 'needs_focus') needsFocus += 1
      if (c.expectedRoute === 'multi_expert' && plan.kind !== 'collaborative') missedMultiExpert += 1
      if ((c.expectedRoute === 'local_only' || c.expectedRoute === 'other') && plan.inferenceCalls > 0) {
        localOrOtherCalls += plan.inferenceCalls
      }
    }
    assert.equal(flagged, 10)
    assert.equal(falseEscalations, 10)
    assert.equal(needsFocus, 9)
    assert.equal(missedMultiExpert, 6)
    assert.equal(localOrOtherCalls, 18)
  })
})

describe('SDE v1.1 — Suite B générique : 40 cas multi-domaines', () => {
  it('couvre 14 noul, 13 choice, 13 score et les 7 familles', () => {
    assert.equal(GENERIC_BENCH_CASES.length, 40)
    assert.equal(new Set(GENERIC_BENCH_CASES.map((c) => c.id)).size, 40)
    assert.equal(new Set(GENERIC_BENCH_CASES.map((c) => c.state)).size, 40)
    assert.equal(GENERIC_BENCH_CASES.filter((c) => c.kind === 'noul').length, 14)
    assert.equal(GENERIC_BENCH_CASES.filter((c) => c.kind === 'choice').length, 13)
    assert.equal(GENERIC_BENCH_CASES.filter((c) => c.kind === 'score').length, 13)
    for (const family of ['noul', 'triage', 'intent', 'support', 'urgence', 'gravite', 'qualite'] as const) {
      assert.ok(GENERIC_BENCH_CASES.some((c) => c.family === family), family)
    }
    assert.equal(GENERIC_BENCH_CASES.filter((c) => c.simulatedAnswer !== undefined).length, 6)
    for (const c of GENERIC_BENCH_CASES) {
      if (c.kind === 'noul') {
        assert.equal(typeof c.expected, 'boolean')
      } else if (c.kind === 'choice') {
        assert.ok(c.options && c.options.includes(c.expected as string), c.id)
        assert.ok((c.options?.length ?? 0) >= 2 && (c.options?.length ?? 0) <= 20)
      } else {
        assert.ok(Number.isInteger(c.expected) && (c.expected as number) >= 0 && (c.expected as number) <= 4)
      }
      const request = validateDecisionRequest({ state: c.state, questions: [genericQuestion(c)] })
      assert.equal(request.questions[0].kind, c.kind)
      if (c.kind === 'choice') assert.equal((request.questions[0] as { debias?: string }).debias, 'auto')
    }
    assert.ok(GENERIC_DECISION_RUBRIC.length > 100 && GENERIC_DECISION_RUBRIC.length <= 6_000)
    assert.equal(hasControlCharacter(GENERIC_DECISION_RUBRIC), false)
    assert.match(new DeepSeekAdapter({ apiKey: 'offline-key', domainRubric: GENERIC_DECISION_RUBRIC }).rubricHash, /^[0-9a-f]{32}$/)
  })
})

describe('SDE v1.1 — plis stratifiés, percentiles et métriques normalisées', () => {
  it('assignStratifiedFolds est déterministe, exhaustif et équilibré par strate', () => {
    const items = [
      ...Array.from({ length: 7 }, (_, i) => ({ id: `A${i}`, stratum: 'A' })),
      ...Array.from({ length: 4 }, (_, i) => ({ id: `B${i}`, stratum: 'B' })),
      ...Array.from({ length: 3 }, (_, i) => ({ id: `C${i}`, stratum: 'C' })),
    ]
    const first = assignStratifiedFolds(items, 5)
    const second = assignStratifiedFolds([...items].reverse(), 5)
    assert.equal(first.size, items.length)
    for (const item of items) {
      const fold = first.get(item.id)
      assert.ok(Number.isInteger(fold) && fold! >= 0 && fold! < 5)
      assert.equal(second.get(item.id), fold)
    }
    for (const stratum of ['A', 'B', 'C']) {
      const counts = Array.from({ length: 5 }, () => 0)
      for (const item of items.filter((entry) => entry.stratum === stratum)) {
        counts[first.get(item.id)!] += 1
      }
      assert.ok(Math.max(...counts) - Math.min(...counts) <= 1, `strate ${stratum}`)
    }
    assert.throws(() => assignStratifiedFolds(items, 1), RangeError)
    assert.throws(() => assignStratifiedFolds([...items, { id: 'A0', stratum: 'A' }], 5), RangeError)
  })

  it('percentile et Brier normalisé / NLL / ECE sont exacts', () => {
    assert.equal(percentile([], 0.5), 0)
    assert.equal(percentile([10, 20, 30, 40], 0), 10)
    assert.equal(percentile([10, 20, 30, 40], 0.5), 25)
    assert.equal(percentile([10, 20, 30, 40], 1), 40)
    close(percentile([10, 20, 30, 40], 0.95), 38.5)
    assert.throws(() => percentile([1, 2], 1.1), RangeError)
    const records = [
      { probabilities: [0.75, 0.25], observedIndex: 0, confidence: 0.75, correct: true },
      { probabilities: [0.4, 0.6], observedIndex: 0, confidence: 0.4, correct: false },
    ]
    const metrics = computeProbabilityMetrics(records)
    assert.equal(metrics.count, 2)
    assert.equal(metrics.accuracy, 0.5)
    close(metrics.brierScore, (0.125 / 2 + 0.72 / 2) / 2)
    close(metrics.negativeLogLikelihood, (-Math.log(0.75) - Math.log(0.4)) / 2)
    close(metrics.expectedCalibrationError, 0.325)
    assert.equal(computeProbabilityMetrics([]).accuracy, 0)
  })
})

describe('SDE v1.1 — budget dur et options du mode live', () => {
  it('parse les options --live, --suite et --max-usd avec les valeurs par défaut sûres', () => {
    assert.deepEqual(parseCliArgs([]), { live: false, suite: 'all', maxUsd: 0.10, provider: 'deepseek', batch: false })
    assert.deepEqual(parseCliArgs(['--live', '--suite=generic', '--max-usd=0.05']), {
      live: true, suite: 'generic', maxUsd: 0.05, provider: 'deepseek', batch: false,
    })
    assert.deepEqual(parseCliArgs(['--suite', 'accounting', '--max-usd', '0.2']), {
      live: false, suite: 'accounting', maxUsd: 0.2, provider: 'deepseek', batch: false,
    })
    assert.deepEqual(parseCliArgs(['--live', '--provider=anthropic', '--max-usd=0.2']), {
      live: true, suite: 'all', maxUsd: 0.2, provider: 'anthropic', batch: false,
    })
    assert.equal(parseCliArgs(['--live', '--batch']).batch, true)
    assert.equal(parseCliArgs(['--live', '--batch', '--provider=kimi']).batch, true)
    for (const provider of ['deepseek', 'kimi', 'openai', 'anthropic'] as const) {
      assert.equal(parseCliArgs(['--live', `--provider=${provider}`]).provider, provider)
    }
    for (const args of [
      ['--suite=inconnue'], ['--suite'], ['--max-usd=0'], ['--max-usd=-1'], ['--max-usd=10.1'],
      ['--max-usd=abc'], ['--max-usd'], ['--inconnu'], ['positionnel'],
      ['--provider'], ['--provider=gemini'], ['--provider=moonshot'],
    ]) {
      assert.throws(() => parseCliArgs(args), RangeError, args.join(' '))
    }
  })

  it('réserve le pire cas avant envoi, libère ou règle au coût réel et bloque avant dépassement', () => {
    const guard = new LiveBudgetGuard({ maxUsd: 0.0003, safetyTokens: 200 })
    const body = { model: 'deepseek-flash', messages: [{ role: 'user', content: 'x'.repeat(400) }], max_tokens: 1 }
    const first = guard.reserveRequest(body)
    assert.ok(first.worstCaseUsd > 0)
    assert.ok(guard.reservedUsd > 0)
    guard.release(first)
    assert.equal(guard.reservedUsd, 0)
    assert.equal(guard.spentUsd, 0)

    const second = guard.reserveRequest(body)
    // Coût réel inférieur à la réservation : le budget reste respecté.
    guard.settle(second, { promptTokens: 500, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 500 })
    assert.ok(guard.spentUsd > 0 && guard.spentUsd < 0.0003)
    assert.equal(guard.reservedUsd, 0)
    assert.equal(guard.requestsSettled, 1)

    // L'appel suivant est refusé AVANT tout envoi.
    assert.throws(() => guard.reserveRequest(body), BudgetExceededError)
    assert.equal(guard.reservedUsd, 0)
    assert.ok(guard.spentUsd <= guard.maxUsd)
    assert.throws(() => new LiveBudgetGuard({ maxUsd: 0 }), RangeError)
    const strict = new LiveBudgetGuard({ maxUsd: 0.0000001, safetyTokens: 0 })
    assert.throws(() => strict.reserveRequest({ max_tokens: 1000, messages: [] }), BudgetExceededError)
  })

  it('parseUsagePayload retourne undefined sur un usage incomplet et facture alors la réservation pessimiste', () => {
    assert.equal(parseUsagePayload({}), undefined)
    assert.equal(parseUsagePayload({ usage: {} }), undefined)
    assert.equal(parseUsagePayload({ usage: { prompt_tokens: 12 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { completion_tokens: 1 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { prompt_tokens: 12, completion_tokens: Number.NaN } }), undefined)
    assert.equal(parseUsagePayload({ usage: { prompt_tokens: -1, completion_tokens: 1 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { prompt_tokens: 12, completion_tokens: Number.POSITIVE_INFINITY } }), undefined)
    assert.deepEqual(parseUsagePayload({ usage: { prompt_tokens: 12, completion_tokens: 1 } }), {
      promptTokens: 12, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 12,
    })
    assert.deepEqual(parseUsagePayload({
      usage: { prompt_tokens: 12, completion_tokens: 1, prompt_cache_hit_tokens: 10, prompt_cache_miss_tokens: 2 },
    }), { promptTokens: 12, completionTokens: 1, cacheHitTokens: 10, cacheMissTokens: 2 })

    const guard = new LiveBudgetGuard({ maxUsd: 0.0001, safetyTokens: 200 })
    const body = { model: 'deepseek-flash', messages: [{ role: 'user', content: 'x' }], max_tokens: 1 }
    const reservation = guard.reserveRequest(body)
    assert.equal(guard.exceeded, false)
    guard.settle(reservation, parseUsagePayload({ usage: {} }))
    assert.equal(guard.spentUsd, reservation.worstCaseUsd, 'usage {} facturé au pire cas')
    assert.equal(guard.requestsSettled, 1)
    assert.throws(() => guard.reserveRequest(body), BudgetExceededError)
    assert.equal(guard.exceeded, true)
  })

  it('propage le coupe-circuit budget à travers DeepSeekAdapter et SheikhDecisionEngine sans appel réseau', async () => {
    const guard = new LiveBudgetGuard({ maxUsd: 0.0000001, safetyTokens: 0 })
    let requestsSent = 0
    const adapter = new DeepSeekAdapter({
      apiKey: 'test-key',
      maxRetries: 0,
      fetch: async (_url, init) => {
        if (!init || typeof init.body !== 'string') throw new Error('Corps absent.')
        guard.reserveRequest(JSON.parse(init.body) as Record<string, unknown>)
        requestsSent += 1
        return new Response('{}', { status: 200 })
      },
    })
    const engine = new SheikhDecisionEngine({ adapter })
    const error = await (async () => {
      try {
        await engine.decide({
          state: 'État',
          questions: [{ kind: 'noul', id: 'n', prompt: 'Oui ?' }],
        })
        return undefined
      } catch (caught) {
        return caught
      }
    })()
    assert.ok(error instanceof SdeError)
    assert.equal(error.code, 'UPSTREAM_FAILED')
    assert.equal(guard.exceeded, true)
    assert.equal(requestsSent, 0)
    assert.equal(guard.reservedUsd, 0)
    assert.equal(guard.spentUsd, 0)
  })

  it('runLiveCli sort en code 2 avec rapport partiel JSON quand le budget est dépassé', async () => {
    const originalFetch = globalThis.fetch
    const originalKey = process.env.DEEPSEEK_API_KEY
    const originalExitCode = process.exitCode
    const originalLog = console.log
    const logs: string[] = []
    let networkCalls = 0
    globalThis.fetch = (async () => {
      networkCalls += 1
      throw new Error('Le réseau est interdit dans ce test.')
    }) as typeof fetch
    process.env.DEEPSEEK_API_KEY = 'offline-test-key'
    console.log = (...args: unknown[]) => { logs.push(args.map(String).join(' ')) }
    try {
      await runLiveCli({ live: true, suite: 'generic', maxUsd: 0.0000001, provider: 'deepseek' })
      assert.equal(process.exitCode, 2)
    } finally {
      console.log = originalLog
      globalThis.fetch = originalFetch
      if (originalKey === undefined) delete process.env.DEEPSEEK_API_KEY
      else process.env.DEEPSEEK_API_KEY = originalKey
      process.exitCode = originalExitCode
    }
    assert.equal(networkCalls, 0)
    const report = JSON.parse(logs.join('\n')) as {
      readonly mode: string
      readonly budgetExceeded: boolean
      readonly processedCases: number
    }
    assert.equal(report.mode, 'live-opt-in')
    assert.equal(report.budgetExceeded, true)
    assert.equal(report.processedCases, 0)
  })
})

describe('SDE v1.1 — justesse OOF calibrée des choice, noul et score', () => {
  function liveSample(
    kind: QuestionKind,
    probabilities: readonly number[],
    observedIndex: number,
    expected: boolean | string | number,
    suite: 'accounting' | 'generic' = 'generic',
  ): LiveSample {
    const raw: BenchRecord = {
      id: 'x', suite, stratum: 's', kind, expected,
      probabilities, observedIndex, confidence: Math.max(...probabilities), correct: true,
    }
    return {
      id: 'x', suite, stratum: 's', kind, expected,
      logits: logitsFromProbabilities(probabilities), observedIndex, raw,
    }
  }

  it('choice compare argMax(probabilities) à observedIndex, pas la probabilité max', () => {
    const sample = liveSample('choice', [0.1, 0.7, 0.2], 1, 'B')
    assert.equal(calibratedRecord(sample, 1).correct, true)
    assert.equal(calibratedRecord(sample, 1).confidence, Math.max(...calibratedRecord(sample, 1).probabilities))
    assert.equal(calibratedRecord(liveSample('choice', [0.1, 0.7, 0.2], 0, 'A'), 1).correct, false)
    assert.equal(calibratedRecord(liveSample('choice', [0.1, 0.7, 0.2], 2, 'C'), 1).correct, false)
  })

  it('noul et score restent corrects', () => {
    assert.equal(calibratedRecord(liveSample('noul', [0.8, 0.2], 0, true), 1).correct, true)
    assert.equal(calibratedRecord(liveSample('noul', [0.8, 0.2], 1, false), 1).correct, false)
    assert.equal(calibratedRecord(liveSample('noul', [0.3, 0.7], 0, true), 1).correct, false)
    assert.equal(calibratedRecord(liveSample('score', [0.05, 0.1, 0.65, 0.15, 0.05], 2, 2), 1).correct, true)
    assert.equal(calibratedRecord(liveSample('score', [0.05, 0.1, 0.65, 0.15, 0.05], 1, 1), 1).correct, false)
  })

  it('route Accounting compare la classe argMax au libellé attendu', () => {
    const probs = [0.05, 0.1, 0.7, 0.1, 0.05]
    const expected = ROUTE_LABELS[2]
    assert.equal(calibratedRecord(liveSample('choice', probs, 2, expected, 'accounting'), 1).correct, true)
    assert.equal(calibratedRecord(liveSample('choice', probs, 2, ROUTE_LABELS[1], 'accounting'), 1).correct, false)
    // Un modèle ou un endpoint différent change la portée de cache exposée.
    const a = new DeepSeekAdapter({ apiKey: 'k', model: 'deepseek-flash' })
    const b = new DeepSeekAdapter({ apiKey: 'k', model: 'deepseek-flash-v2' })
    const c = new DeepSeekAdapter({ apiKey: 'k', endpoint: DEEPSEEK_ENDPOINT + '?x=1' })
    assert.match(a.cacheScope, /^[0-9a-f]{32}$/)
    assert.notEqual(a.cacheScope, b.cacheScope)
    assert.notEqual(a.cacheScope, c.cacheScope)
  })
})

describe('SDE v1.1 — benchmark 100 cas, CV 5-fold hors échantillon et coût bout-en-bout', () => {
  it('produit les métriques brutes et OOF calibrées, sans aucune requête réseau', async () => {
    const originalFetch = globalThis.fetch
    let networkCalls = 0
    globalThis.fetch = (async () => {
      networkCalls += 1
      throw new Error('Le benchmark hors ligne ne doit jamais appeler fetch.')
    }) as typeof fetch
    let result
    try {
      result = await runBenchmark()
    } finally {
      globalThis.fetch = originalFetch
    }
    assert.equal(networkCalls, 0)
    assert.equal(result.engineVersion, ENGINE_VERSION)
    assert.equal(result.engineVersion, '1.4.0')
    assert.equal(result.mode, 'offline-simulated')
    assert.deepEqual(result.cases, { total: 100, accounting: 60, generic: 40 })

    const cv = result.crossValidation
    assert.equal(cv.folds, 5)
    assert.equal(cv.stratified, true)
    assert.equal(cv.fitOnTrainingFoldsOnly, true)
    assert.equal(cv.all.cases, 100)
    assert.equal(cv.accounting.cases, 60)
    assert.equal(cv.accounting.onlineCases, 40)
    assert.equal(cv.accounting.deterministicCases, 20)
    assert.equal(cv.generic.cases, 40)
    assert.equal(cv.generic.onlineCases, 40)
    assert.equal(cv.generic.deterministicCases, 0)
    assert.equal(cv.accounting.fittedTemperaturePerFold.length, 5)
    assert.equal(cv.generic.fittedTemperaturePerFold.length, 5)
    assert.ok(new Set(cv.accounting.fittedTemperaturePerFold).size > 1, 'températures ajustées par pli')
    assert.ok(new Set(cv.generic.fittedTemperaturePerFold).size > 1)

    for (const suite of [cv.accounting, cv.generic]) {
      for (const metrics of [suite.raw, suite.calibratedOutOfFold]) {
        assert.equal(metrics.count, suite.cases)
        assert.equal(metrics.brierScale, 'multiclass_brier_div_2_normalized_0_1')
        assert.ok(metrics.accuracy >= 0 && metrics.accuracy <= 1)
        assert.ok(metrics.brierScore >= 0 && metrics.brierScore <= 1)
        assert.ok(metrics.expectedCalibrationError >= 0 && metrics.expectedCalibrationError <= 1)
        assert.ok(metrics.negativeLogLikelihood >= 0)
        assert.ok(metrics.latencyMs.p50 <= metrics.latencyMs.p95)
        assert.ok(metrics.kvCacheHitRate >= 0 && metrics.kvCacheHitRate <= 1)
        const auto = metrics.autoDebias
        assert.equal(auto.onePass + auto.twoPass, auto.totalAutoQuestions)
        close(auto.twoPassRate, auto.totalAutoQuestions > 0 ? auto.twoPass / auto.totalAutoQuestions : 0, 1e-12)
      }
    }

    // Routage Accounting simulé : 55/60, calibration OOF honnête (pas de fuite).
    close(cv.accounting.raw.accuracy, 55 / 60, 1e-12)
    close(cv.accounting.calibratedOutOfFold.accuracy, 55 / 60, 1e-12)
    assert.equal(cv.accounting.raw.autoDebias.totalAutoQuestions, 80)
    assert.equal(cv.accounting.raw.autoDebias.onePass, 52)
    assert.equal(cv.accounting.raw.autoDebias.twoPass, 28)
    assert.equal(cv.accounting.calibratedOutOfFold.autoDebias.totalAutoQuestions, 80)
    assert.equal(cv.accounting.calibratedOutOfFold.autoDebias.onePass, 12)
    assert.equal(cv.accounting.calibratedOutOfFold.autoDebias.twoPass, 68)
    assert.equal(cv.accounting.raw.apiCalls, 188)
    assert.equal(cv.accounting.calibratedOutOfFold.apiCalls, 228)
    assert.ok(cv.accounting.calibratedOutOfFold.expectedCalibrationError < cv.accounting.raw.expectedCalibrationError)
    assert.ok(cv.accounting.calibratedOutOfFold.brierScore < cv.accounting.raw.brierScore)
    assert.ok(cv.accounting.calibratedOutOfFold.negativeLogLikelihood < cv.accounting.raw.negativeLogLikelihood)
    assert.equal(cv.accounting.calibratedOutOfFold.latencyMs.p50, 271)
    assert.equal(cv.accounting.calibratedOutOfFold.latencyMs.p95, 330)

    // Générique : 34/40, 6 erreurs simulées, OOF Brier/ECE/NLL en baisse.
    close(cv.generic.raw.accuracy, 34 / 40, 1e-12)
    close(cv.generic.calibratedOutOfFold.accuracy, 34 / 40, 1e-12)
    assert.equal(cv.generic.raw.autoDebias.totalAutoQuestions, 13)
    assert.equal(cv.generic.raw.autoDebias.onePass, 9)
    assert.equal(cv.generic.raw.autoDebias.twoPass, 4)
    assert.equal(cv.generic.calibratedOutOfFold.autoDebias.twoPass, 13)
    assert.equal(cv.generic.raw.apiCalls, 44)
    assert.equal(cv.generic.calibratedOutOfFold.apiCalls, 53)
    assert.ok(cv.generic.calibratedOutOfFold.brierScore < cv.generic.raw.brierScore)
    assert.ok(cv.generic.calibratedOutOfFold.expectedCalibrationError < cv.generic.raw.expectedCalibrationError)
    assert.ok(cv.generic.calibratedOutOfFold.negativeLogLikelihood < cv.generic.raw.negativeLogLikelihood)

    // Agrégat 100 cas OOF : Brier/ECE/NLL en baisse ; latences simulées sous cibles.
    const allRaw = cv.all.raw
    const allOof = cv.all.calibratedOutOfFold
    close(allRaw.accuracy, 89 / 100, 1e-12)
    close(allOof.accuracy, 89 / 100, 1e-12)
    assert.ok(allOof.brierScore < allRaw.brierScore)
    assert.ok(allOof.expectedCalibrationError < allRaw.expectedCalibrationError)
    assert.ok(allOof.negativeLogLikelihood < allRaw.negativeLogLikelihood)
    assert.ok(allOof.brierScore <= 0.14)
    assert.ok(allOof.expectedCalibrationError <= 0.05)
    assert.equal(allOof.latencyMs.p50, 199)
    assert.equal(allOof.latencyMs.p95, 330)
    assert.ok(allOof.kvCacheHitRate > 0.8 && allOof.kvCacheHitRate < 1)
    assert.ok(allRaw.kvCacheHitRate > 0.8 && allRaw.kvCacheHitRate < 1)

    // Cibles Gemini : affichées comme référence, avec avertissement explicite.
    assert.equal(result.targetReference.brierMax, 0.14)
    assert.equal(result.targetReference.eceMax, 0.05)
    assert.equal(result.targetReference.p50LatencyMsMaxOnDeepSeek, 350)
    assert.match(result.targetReference.warning, /simulées.*ne démontrent aucune performance live/i)
    assert.equal(result.live.executed, false)
    assert.equal(result.live.optInFlag, '--live')
    assert.equal(result.live.defaultMaxUsd, 0.10)
    assert.equal(result.live.defaultProvider, 'deepseek')
    assert.equal(result.live.budgetGuard, 'reserve worst-case peak cost before each request')
    assert.match(result.assumptions.join(' '), /ne mesurent pas la précision réelle de DeepSeek/i)

    // Comparaison regex actuelle.
    assert.equal(result.baselineRegex.routingCalls, 87)
    assert.equal(result.baselineRegex.thinkingCalls, 87)
    assert.equal(result.baselineRegex.needsFocus, 9)
    assert.equal(result.baselineRegex.falseEscalations, 10)
    assert.equal(result.baselineRegex.flaggedRegexTraps, 10)
    assert.equal(result.baselineRegex.localOrOtherUnnecessaryCalls, 18)
    assert.equal(result.baselineRegex.missedMultiExpert, 6)
  })

  it('chiffre le coût bout-en-bout réaliste et le plafond max_tokens contre le routeur regex de référence', async () => {
    const result = await runBenchmark()
    const realistic = result.endToEndCost.realisticAverage
    const maxTokens = result.endToEndCost.maxTokensCeiling
    assert.equal(realistic.scenario, 'realisticAverage')
    assert.equal(maxTokens.scenario, 'maxTokensCeiling')

    // Plan regex de référence : 87 appels thinking, sorties moyennes 1200/3200 ; plafond 4096/16384.
    assert.equal(realistic.baselineRegexCurrent.calls, 87)
    assert.equal(realistic.baselineRegexCurrent.calls, maxTokens.baselineRegexCurrent.calls)
    assert.ok(maxTokens.baselineRegexCurrent.completionTokens > realistic.baselineRegexCurrent.completionTokens * 3)
    close(realistic.baselineRegexCurrent.cost.usdOffPeak, 0.0695034, 1e-9)
    close(realistic.baselineRegexCurrent.cost.usdPeak, 0.1390068, 1e-9)
    close(realistic.baselineRegexCurrent.cost.chfOffPeak, 0.0695034 * 0.8, 1e-12)
    close(maxTokens.baselineRegexCurrent.cost.usdOffPeak, 0.2692314, 1e-9)

    // SDE + routage gradué : 228 appels de porte OOF + 54 appels aval (21 fast + 12 deep + 7×3 multi).
    for (const scenario of [realistic, maxTokens]) {
      const sde = scenario.sdeGraduated
      assert.equal(sde.gateCalls, 228)
      assert.equal(sde.routeDistribution.fast_single, 21)
      assert.equal(sde.routeDistribution.deep_single, 12)
      assert.equal(sde.routeDistribution.multi_expert, 7)
      assert.equal(sde.routeDistribution.local_only, 10)
      assert.equal(sde.routeDistribution.other, 10)
      assert.equal(sde.downstreamCalls, 21 + 12 + 7 * 3)
      assert.equal(sde.totalCalls, 228 + 54)
      assert.ok(sde.totalCompletionTokens > sde.gateCalls)
      close(sde.totalCost.usdPeak, sde.totalCost.usdOffPeak * 2, 1e-12)
      close(sde.totalCost.chfPeak, sde.totalCost.usdPeak * 0.8, 1e-12)
      close(
        sde.totalCost.usdOffPeak,
        sde.gateCost.usdOffPeak + sde.downstreamCost.usdOffPeak,
        1e-12,
      )
      close(scenario.savings.chfOffPeak, scenario.savings.usdOffPeak * 0.8, 1e-12)
      close(scenario.savingsPercent.peak, scenario.savingsPercent.offPeak, 1e-9)
      close(scenario.per1000Cases.sdeGraduated.usdOffPeak, sde.totalCost.usdOffPeak * 1_000 / 60, 1e-12)
    }
    close(realistic.sdeGraduated.totalCost.usdOffPeak, 0.036910332, 1e-9)
    close(realistic.sdeGraduated.totalCost.usdPeak, 0.073820664, 1e-9)
    close(realistic.savingsPercent.offPeak, 46.894206614352676, 1e-9)
    assert.ok(realistic.savings.usdOffPeak > 0 && realistic.savings.usdOffPeak < realistic.baselineRegexCurrent.cost.usdOffPeak)
    close(maxTokens.sdeGraduated.totalCost.usdOffPeak, 0.12162673199999999, 1e-9)
    close(maxTokens.savingsPercent.offPeak, 54.824462525544945, 1e-9)
    assert.ok(maxTokens.sdeGraduated.totalCost.usdOffPeak > realistic.sdeGraduated.totalCost.usdOffPeak)
    assert.ok(realistic.savingsPercent.offPeak > 40 && maxTokens.savingsPercent.offPeak > 50)
  })

  it('est déterministe d’une exécution hors ligne à l’autre', async () => {
    const first = await runBenchmark()
    const second = await runBenchmark()
    assert.deepEqual(second, first)
  })
})


describe('SDE v1.2 — durcissement : tarification par fournisseur, usage Anthropic et plafond conservateur', () => {
  it('expose des tarifs peak conservateurs par fournisseur et parse l’usage Anthropic natif', () => {
    for (const provider of ['deepseek', 'kimi', 'openai', 'anthropic'] as const) {
      assert.deepEqual(getProviderPeakRates(provider), PROVIDER_PEAK_RATES[provider])
    }
    assert.deepEqual(getProviderPeakRates('deepseek'), DEEPSEEK_FLASH_RATES_PEAK)
    assert.deepEqual(getProviderPeakRates('kimi'), { cacheHitInput: 0.25, cacheMissInput: 1.0, output: 4.0 })
    assert.deepEqual(getProviderPeakRates('openai'), { cacheHitInput: 0.01, cacheMissInput: 0.125, output: 0.50 })
    assert.deepEqual(getProviderPeakRates('anthropic'), { cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 })
    assert.throws(() => getProviderPeakRates('gemini' as never), RangeError)

    assert.deepEqual(parseUsagePayload({
      usage: {
        input_tokens: 1_000,
        output_tokens: 500,
        cache_read_input_tokens: 200,
        cache_creation_input_tokens: 100,
      },
    }), {
      promptTokens: 1_300,
      completionTokens: 500,
      cacheHitTokens: 200,
      cacheMissTokens: 1_100,
    })
    assert.deepEqual(parseUsagePayload({ usage: { input_tokens: 10, output_tokens: 2 } }), {
      promptTokens: 10, completionTokens: 2, cacheHitTokens: 0, cacheMissTokens: 10,
    })
    assert.equal(parseUsagePayload({ usage: { input_tokens: 10 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { output_tokens: 2 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { input_tokens: -1, output_tokens: 2 } }), undefined)
    assert.equal(parseUsagePayload({ usage: { input_tokens: 10, output_tokens: Number.NaN } }), undefined)
    assert.equal(parseUsagePayload({ usage: { input_tokens: 10, output_tokens: 2, cache_read_input_tokens: 'x' } }), undefined)
    assert.equal(parseUsagePayload({ usage: { input_tokens: 10, output_tokens: 2, cache_creation_input_tokens: -1 } }), undefined)
  })

  it('déclenche budgetExceeded au vrai plafond conservateur Anthropic, pas au tarif DeepSeek', () => {
    const body = {
      model: 'claude-haiku-4-5',
      messages: [{ role: 'user', content: 'x'.repeat(100) }],
      max_tokens: 100,
    }
    const anthropicGuard = new LiveBudgetGuard({
      maxUsd: 0.01,
      safetyTokens: 0,
      peakRates: getProviderPeakRates('anthropic'),
    })
    const reservation = anthropicGuard.reserveRequest(body)
    assert.equal(anthropicGuard.exceeded, false)
    anthropicGuard.settle(
      reservation,
      parseUsagePayload({ usage: { input_tokens: 4_000, output_tokens: 1_000, cache_read_input_tokens: 0 } }),
    )
    // 4000*1,25 $/M + 1000*6 $/M = 0,011 $ > plafond 0,01 $.
    close(anthropicGuard.spentUsd, 0.011, 1e-12)
    assert.throws(() => anthropicGuard.reserveRequest(body), BudgetExceededError)
    assert.equal(anthropicGuard.exceeded, true)

    const deepseekGuard = new LiveBudgetGuard({
      maxUsd: 0.01,
      safetyTokens: 0,
      peakRates: getProviderPeakRates('deepseek'),
    })
    const deepseekReservation = deepseekGuard.reserveRequest(body)
    deepseekGuard.settle(
      deepseekReservation,
      parseUsagePayload({ usage: { input_tokens: 4_000, output_tokens: 1_000, cache_read_input_tokens: 0 } }),
    )
    assert.ok(deepseekGuard.spentUsd < 0.01, 'même usage sous le plafond aux tarifs DeepSeek')
    const nextReservation = deepseekGuard.reserveRequest(body)
    assert.ok(nextReservation.worstCaseUsd > 0)
    assert.equal(deepseekGuard.exceeded, false)
  })

  it('runLiveCli applique le tarif conservateur Anthropic avant tout appel réseau', async () => {
    const originalFetch = globalThis.fetch
    const originalKey = process.env.ANTHROPIC_API_KEY
    const originalExitCode = process.exitCode
    const originalLog = console.log
    const logs: string[] = []
    let networkCalls = 0
    globalThis.fetch = (async () => {
      networkCalls += 1
      throw new Error('Le réseau est interdit dans ce test.')
    }) as typeof fetch
    process.env.ANTHROPIC_API_KEY = 'offline-test-key'
    console.log = (...args: unknown[]) => { logs.push(args.map(String).join(' ')) }
    try {
      await runLiveCli({ live: true, suite: 'generic', maxUsd: 0.001, provider: 'anthropic' })
      assert.equal(process.exitCode, 2)
    } finally {
      console.log = originalLog
      globalThis.fetch = originalFetch
      if (originalKey === undefined) delete process.env.ANTHROPIC_API_KEY
      else process.env.ANTHROPIC_API_KEY = originalKey
      process.exitCode = originalExitCode
    }
    assert.equal(networkCalls, 0, 'la réservation Anthropic dépasse 0,001 $ avant envoi')
    const report = JSON.parse(logs.join('\n')) as {
      readonly mode: string
      readonly budgetExceeded: boolean
      readonly processedCases: number
      readonly budget: { readonly spentUsdAtPeakRates: number; readonly ratesBasis: string }
    }
    assert.equal(report.mode, 'live-opt-in')
    assert.equal(report.budgetExceeded, true)
    assert.equal(report.processedCases, 0)
    assert.equal(report.budget.spentUsdAtPeakRates, 0)
    assert.equal(report.budget.ratesBasis, 'conservative-peak-estimates-not-contractual')
  })
})

import { pairedOffline } from '../bench/run-bench.ts'
import { comparePaired } from '../bench/stats.ts'

it('compare 100 dossiers identiques à une passe directe simulée', async () => {
  const report = await pairedOffline()
  assert.equal(report.direct.calls, 100)
  assert.equal(report.sde.local + report.sde.online, 100)
  assert.equal(report.sde.local, 20)
  assert.equal(report.direct.cases, report.sde.cases)
})

it('ne chiffre pas un gain par abstention, surcoût inconnu ou qualité inférieure', () => {
  const x = {id:'a',accepted:true,correct:true,usd:1,ms:5,calls:1}
  const review = {...x,id:'b',accepted:false}
  assert.equal(comparePaired([review],[{...x,id:'b'}],1).observedDeltaUsdPerCorrect,null)
  assert.equal(comparePaired([x,review],[x,review]).sde.totalUsd,null)
  assert.equal(comparePaired([x,review],[x,review],3).sde.totalUsd,5)
  assert.equal(comparePaired([{...x,usd:null}],[x]).observedDeltaUsdPerCorrect,null)
  assert.equal(comparePaired([{...x,correct:false}],[x]).observedDeltaUsdPerCorrect,null)
  assert.throws(()=>comparePaired([x],[review]))
})

it('réserve la sortie OpenAI moderne et conserve la dépense incertaine', () => {
  const guard = new LiveBudgetGuard({maxUsd:0.0008, safetyTokens:0,peakRates:getProviderPeakRates('openai')})
  const body = {max_completion_tokens:1000}
  const first = guard.reserveRequest(body)
  assert.ok(first.worstCaseUsd >= 0.0005)
  guard.settle(first)
  assert.throws(()=>guard.reserveRequest(body),BudgetExceededError)
})

import { addUsageSummary } from '../bench/run-bench.ts'

it('préserve les réservations et les coûts inconnus du banc', () => {
  assert.equal(parseUsagePayload({usage: {prompt_tokens: 100, completion_tokens: 1, prompt_cache_miss_tokens: 0}}), undefined)
  const item = {promptTokens: 1, completionTokens: 1, cacheHitTokens: 0, cacheMissTokens: 1,
    apiCalls: 1, adaptiveDebiasTriggered: 0, deterministicHits: 0, cacheHits: 0, lostAttempts: 0,
    costStatus: 'known', reservedCostUsd: 0, estimatedCostUsdOffPeak: 1, estimatedCostUsdPeak: 2} as const
  const reserved = addUsageSummary(item, {...item, costStatus: 'reserved', reservedCostUsd: 2})
  assert.equal(reserved.costStatus, 'reserved')
  assert.equal(reserved.estimatedCostUsdPeak, 4)
  const unknown = addUsageSummary(reserved, {...item, costStatus: 'unknown', estimatedCostUsdPeak: null})
  assert.equal(unknown.costStatus, 'unknown')
  assert.equal(unknown.estimatedCostUsdPeak, null)
})
