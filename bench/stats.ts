/**
 * SDE v1.1 — utilitaires statistiques du benchmark : plis stratifiés,
 * percentiles et métriques probabilistes normalisées (Brier / 2 dans [0, 1]).
 */

import {
  brierScoreMulticlass,
  expectedCalibrationError,
  negativeLogLikelihood,
} from '../src/math.ts'

export interface FoldItem {
  readonly id: string
  readonly stratum: string
}

/**
 * Attribue chaque élément à un pli 0..k-1, stratifié par `stratum` et trié par
 * identifiant. Pour chaque strate, la répartition est round-robin avec décalage
 * tournant, donc déterministe et sans fuite entre plis.
 */
export function assignStratifiedFolds(
  items: readonly FoldItem[],
  k: number,
): Map<string, number> {
  if (!Number.isInteger(k) || k < 2) throw new RangeError('Nombre de plis invalide.')
  const groups = new Map<string, FoldItem[]>()
  for (const item of items) {
    const group = groups.get(item.stratum)
    if (group) group.push(item)
    else groups.set(item.stratum, [item])
  }
  const assignments = new Map<string, number>()
  let offset = 0
  for (const stratum of [...groups.keys()].sort()) {
    const group = [...(groups.get(stratum) ?? [])].sort((left, right) => left.id.localeCompare(right.id))
    for (let index = 0; index < group.length; index += 1) {
      const item = group[index]
      if (assignments.has(item.id)) throw new RangeError(`Identifiant dupliqué : ${item.id}`)
      assignments.set(item.id, (offset + index) % k)
    }
    offset = (offset + group.length) % k
  }
  return assignments
}

/** Percentile par interpolation linéaire (p dans [0, 1]) ; 0 pour une liste vide. */
export function percentile(values: readonly number[], p: number): number {
  if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) {
    throw new RangeError('Percentile invalide.')
  }
  if (values.length === 0) return 0
  const sorted = [...values].sort((left, right) => left - right)
  const position = (sorted.length - 1) * p
  const lower = Math.floor(position)
  const upper = Math.ceil(position)
  if (lower === upper) return sorted[lower]
  const weight = position - lower
  return sorted[lower] * (1 - weight) + sorted[upper] * weight
}

export interface ProbabilityRecord {
  readonly probabilities: readonly number[]
  readonly observedIndex: number
  readonly confidence: number
  readonly correct: boolean
}

export interface ProbabilityMetrics {
  readonly count: number
  readonly accuracy: number
  readonly brierScore: number
  readonly expectedCalibrationError: number
  readonly negativeLogLikelihood: number
}

/** Brier multiclasse normalisé par 2 (donc dans [0, 1], comme le Brier binaire). */
export function computeProbabilityMetrics(records: readonly ProbabilityRecord[]): ProbabilityMetrics {
  if (records.length === 0) {
    return {
      count: 0,
      accuracy: 0,
      brierScore: 0,
      expectedCalibrationError: 0,
      negativeLogLikelihood: 0,
    }
  }
  let correct = 0
  let brier = 0
  let nll = 0
  for (const record of records) {
    if (record.correct) correct += 1
    brier += brierScoreMulticlass(record.probabilities, record.observedIndex) / 2
    nll += negativeLogLikelihood(record.probabilities, record.observedIndex)
  }
  return {
    count: records.length,
    accuracy: correct / records.length,
    brierScore: brier / records.length,
    expectedCalibrationError: expectedCalibrationError(
      records.map((record) => ({ confidence: record.confidence, correct: record.correct })),
      10,
    ),
    negativeLogLikelihood: nll / records.length,
  }
}

export interface CaseOutcome {
  id: string
  accepted: boolean
  correct: boolean
  usd: number | null
  ms: number
  calls: number
}

export function comparePaired(sde: CaseOutcome[], direct: CaseOutcome[], reviewUsd?: number) {
  if (!sde.length || sde.length !== direct.length || new Set(sde.map(x => x.id)).size !== sde.length ||
      sde.some((x,i) => x.id !== direct[i].id)) throw new Error('Paires incomplètes ou dupliquées')
  if (reviewUsd !== undefined && (!Number.isFinite(reviewUsd) || reviewUsd < 0)) throw new RangeError('Coût de revue invalide')
  function summary(rows: CaseOutcome[]) {
    const accepted = rows.filter(x => x.accepted)
    const errors = accepted.filter(x => !x.correct).length
    const n = accepted.length
    const reviews = rows.length - n
    const cost = rows.some(x => x.usd === null || !Number.isFinite(x.usd) || x.usd < 0)
      ? null : rows.reduce((sum,x) => sum + (x.usd ?? 0), 0)
    const total = cost === null || (reviews && reviewUsd === undefined) ? null : cost + reviews * (reviewUsd ?? 0)
    const online = rows.filter(x => x.calls > 0)
    const p = n ? errors/n : 0
    const z = 1.96
    const wilson95 = n ? [-1,1].map(sign => (p + z*z/(2*n) +
      sign*z*Math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n)) : null
    return { cases: rows.length, accepted: n, reviews, errors, errorRate: n ? p : null, wilson95,
      local: rows.length-online.length, online: online.length, calls: rows.reduce((sum,x)=>sum+x.calls,0),
      p95Ms: percentile(rows.map(x=>x.ms),0.95),
      p95OnlineCasesMs: online.length ? percentile(online.map(x=>x.ms),0.95) : null,
      apiUsd: cost, totalUsd: total, usdPerCorrectAccepted: total !== null && n>errors ? total/(n-errors) : null }
  }
  const a = summary(sde), b = summary(direct)
  const comparable = a.accepted === b.accepted && a.accepted > 0
  const both = sde.filter((x,i)=>x.accepted && direct[i].accepted)
  const wins = (left: CaseOutcome[], right: CaseOutcome[]) =>
    left.filter((x,i)=>x.accepted && right[i].accepted && x.correct && !right[i].correct).length
  return { sde:a, direct:b, equalCoverage: comparable, bothAccepted:both.length,
    sdeOnlyCorrect: wins(sde,direct), directOnlyCorrect:wins(direct,sde),
    observedDeltaUsdPerCorrect: comparable && a.errors <= b.errors &&
      a.usdPerCorrectAccepted !== null && b.usdPerCorrectAccepted !== null
      ? a.usdPerCorrectAccepted - b.usdPerCorrectAccepted : null }
}
