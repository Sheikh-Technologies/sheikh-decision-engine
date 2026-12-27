/**
 * SDE v1 — noyau mathématique et calibration.
 * Toutes les fonctions sont pures, déterministes et vérifiables à la main.
 */

import type { EntropyBand } from './types.ts'

const LOG_ZERO = Number.NEGATIVE_INFINITY

function assertProbabilityVector(probabilities: readonly number[], minLength = 2): void {
  if (!Array.isArray(probabilities) || probabilities.length < minLength) {
    throw new RangeError('Distribution de probabilités trop courte.')
  }
  let sum = 0
  for (const p of probabilities) {
    if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) {
      throw new RangeError('Probabilité invalide.')
    }
    sum += p
  }
  if (Math.abs(sum - 1) > 1e-6) {
    throw new RangeError('La distribution doit sommer à 1.')
  }
}

/** Somme de deux log-probabilités sans underflow : log(exp(a) + exp(b)). */
export function logAddExp(a: number, b: number): number {
  if (Number.isNaN(a) || Number.isNaN(b)) return Number.NaN
  if (a === LOG_ZERO) return b
  if (b === LOG_ZERO) return a
  if (a < b) return logAddExp(b, a)
  return a + Math.log1p(Math.exp(b - a))
}

/** Somme en log-espace d'un vecteur de log-probabilités, stable sur -800. */
export function logSumExp(values: readonly number[]): number {
  if (!Array.isArray(values)) throw new RangeError('Valeurs log invalides.')
  let max = LOG_ZERO
  for (const value of values) {
    if (typeof value !== 'number' || Number.isNaN(value) || value === Number.POSITIVE_INFINITY) {
      return Number.NaN
    }
    if (value > max) max = value
  }
  if (max === LOG_ZERO) return LOG_ZERO
  let sum = 0
  for (const value of values) {
    if (value !== LOG_ZERO) sum += Math.exp(value - max)
  }
  return max + Math.log(sum)
}

/** Softmax stable : soustraction du max, température strictement positive. */
export function temperatureSoftmax(logits: readonly number[], temperature = 1): number[] {
  if (!Array.isArray(logits) || logits.length === 0) {
    throw new RangeError('Logits vides.')
  }
  if (typeof temperature !== 'number' || !Number.isFinite(temperature) || temperature <= 0) {
    throw new RangeError('Température invalide.')
  }
  let max = LOG_ZERO
  for (const logit of logits) {
    if (typeof logit !== 'number' || Number.isNaN(logit) || logit === Number.POSITIVE_INFINITY) {
      throw new RangeError('Logit invalide.')
    }
    if (logit > max) max = logit
  }
  if (max === LOG_ZERO) {
    return logits.map(() => 1 / logits.length)
  }
  const scaled = logits.map((logit) => Math.exp((logit - max) / temperature))
  let sum = 0
  for (const value of scaled) sum += value
  return scaled.map((value) => value / sum)
}

/** p = probabilité de « oui » ; confiance noul = |2p - 1|. */
export function noulConfidence(p: number): number {
  if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) {
    throw new RangeError('Probabilité noul invalide.')
  }
  return Math.abs(2 * p - 1)
}

/** Confiance choice : (pMax - 1/n) / (1 - 1/n), bornée à 0. */
export function choiceConfidence(probabilities: readonly number[]): number {
  assertProbabilityVector(probabilities)
  const n = probabilities.length
  const pMax = Math.max(...probabilities)
  return Math.max(0, (pMax - 1 / n) / (1 - 1 / n))
}

/** Écart absolu moyen à la moyenne d'une distribution uniforme sur 0..n-1. */
export function uniformMad(n: number): number {
  if (!Number.isInteger(n) || n < 2) {
    throw new RangeError('Taille d’échelle invalide.')
  }
  const center = (n - 1) / 2
  let sum = 0
  for (let i = 0; i < n; i += 1) sum += Math.abs(i - center)
  return sum / n
}

export interface ScoreStats {
  readonly mean: number
  readonly mad: number
  readonly confidence: number
}

/** Statistiques score : moyenne pondérée, MAD autour de la moyenne, confiance normalisée. */
export function scoreStats(probabilities: readonly number[]): ScoreStats {
  assertProbabilityVector(probabilities)
  const n = probabilities.length
  let mean = 0
  for (let i = 0; i < n; i += 1) mean += i * probabilities[i]
  let mad = 0
  for (let i = 0; i < n; i += 1) mad += probabilities[i] * Math.abs(i - mean)
  const confidence = Math.max(0, 1 - mad / uniformMad(n))
  return { mean, mad, confidence }
}

/** Entropie de Shannon normalisée dans [0, 1], avec 0·ln(0) = 0. */
export function normalizedEntropy(probabilities: readonly number[]): number {
  assertProbabilityVector(probabilities)
  const n = probabilities.length
  let sum = 0
  for (const p of probabilities) {
    if (p > 0) sum -= p * Math.log(p)
  }
  const value = sum / Math.log(n)
  return Math.min(1, Math.max(0, value))
}

/** Bandes d'entropie normalisée : < 0.16 clair, <= 0.50 incertain, sinon très incertain. */
export function entropyBand(hNorm: number): EntropyBand {
  if (typeof hNorm !== 'number' || !Number.isFinite(hNorm) || hNorm < 0 || hNorm > 1) {
    throw new RangeError('Entropie normalisée invalide.')
  }
  if (hNorm < 0.16) return 'clear'
  if (hNorm <= 0.50) return 'uncertain'
  return 'very_uncertain'
}

export interface MarginAndRatio {
  readonly margin: number
  readonly ratio: number
}

/** Écart et rapport entre la première et la deuxième plus forte probabilité. */
export function marginAndRatio(probabilities: readonly number[]): MarginAndRatio {
  assertProbabilityVector(probabilities)
  let pMax = -1
  let pSecond = -1
  for (const p of probabilities) {
    if (p > pMax) {
      pSecond = pMax
      pMax = p
    } else if (p > pSecond) {
      pSecond = p
    }
  }
  if (pSecond < 0) pSecond = 0
  return {
    margin: Math.max(0, pMax - pSecond),
    ratio: pMax / Math.max(pSecond, 1e-9),
  }
}

/** Brier binaire : (p - y)^2. */
export function brierScoreBinary(probabilityYes: number, outcomeYes: boolean): number {
  if (typeof probabilityYes !== 'number' || !Number.isFinite(probabilityYes) || probabilityYes < 0 || probabilityYes > 1) {
    throw new RangeError('Probabilité invalide.')
  }
  const outcome = outcomeYes ? 1 : 0
  return (probabilityYes - outcome) ** 2
}

/** Brier multiclasse : Σ_i (p_i - 1[i = observé])^2. */
export function brierScoreMulticlass(
  probabilities: readonly number[],
  observedIndex: number,
): number {
  assertProbabilityVector(probabilities)
  if (!Number.isInteger(observedIndex) || observedIndex < 0 || observedIndex >= probabilities.length) {
    throw new RangeError('Classe observée invalide.')
  }
  let sum = 0
  for (let i = 0; i < probabilities.length; i += 1) {
    const target = i === observedIndex ? 1 : 0
    sum += (probabilities[i] - target) ** 2
  }
  return sum
}

/** Négatif du log de vraisemblance de la classe observée, borné par epsilon. */
export function negativeLogLikelihood(
  probabilities: readonly number[],
  observedIndex: number,
  epsilon = 1e-12,
): number {
  assertProbabilityVector(probabilities)
  if (!Number.isInteger(observedIndex) || observedIndex < 0 || observedIndex >= probabilities.length) {
    throw new RangeError('Classe observée invalide.')
  }
  if (typeof epsilon !== 'number' || !Number.isFinite(epsilon) || epsilon <= 0) {
    throw new RangeError('Epsilon invalide.')
  }
  return -Math.log(Math.max(probabilities[observedIndex], epsilon))
}

export interface CalibrationSample {
  readonly confidence: number
  readonly correct: boolean
}

/** Expected Calibration Error pondéré par le nombre d'échantillons par bac. */
export function expectedCalibrationError(
  samples: readonly CalibrationSample[],
  bins = 10,
): number {
  if (!Array.isArray(samples)) throw new RangeError('Échantillons invalides.')
  if (!Number.isInteger(bins) || bins < 1) throw new RangeError('Nombre de bacs invalide.')
  if (samples.length === 0) return 0
  const counts = Array.from({ length: bins }, () => 0)
  const confidenceSums = Array.from({ length: bins }, () => 0)
  const correctSums = Array.from({ length: bins }, () => 0)
  for (const sample of samples) {
    if (
      !sample ||
      typeof sample.confidence !== 'number' ||
      !Number.isFinite(sample.confidence) ||
      sample.confidence < 0 ||
      sample.confidence > 1 ||
      typeof sample.correct !== 'boolean'
    ) {
      throw new RangeError('Échantillon de calibration invalide.')
    }
    const bin = Math.min(bins - 1, Math.floor(sample.confidence * bins))
    counts[bin] += 1
    confidenceSums[bin] += sample.confidence
    correctSums[bin] += sample.correct ? 1 : 0
  }
  let ece = 0
  for (let bin = 0; bin < bins; bin += 1) {
    if (counts[bin] === 0) continue
    const avgConfidence = confidenceSums[bin] / counts[bin]
    const accuracy = correctSums[bin] / counts[bin]
    ece += (counts[bin] / samples.length) * Math.abs(accuracy - avgConfidence)
  }
  return ece
}

export interface TemperatureSample {
  readonly logits: readonly number[]
  readonly observedIndex: number
}

export interface FitTemperatureOptions {
  readonly min?: number
  readonly max?: number
  readonly gridSteps?: number
  readonly tolerance?: number
}

export interface TemperatureFit {
  readonly temperature: number
  readonly negativeLogLikelihood: number
  readonly brierScore: number
  readonly beforeNegativeLogLikelihood: number
  readonly beforeBrierScore: number
}

interface Objective {
  readonly nll: number
  readonly brier: number
}

function validateTemperatureSamples(samples: readonly TemperatureSample[]): void {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new RangeError('Échantillons de température vides.')
  }
  for (const sample of samples) {
    if (!sample || !Array.isArray(sample.logits) || sample.logits.length < 2) {
      throw new RangeError('Échantillon de température invalide.')
    }
    if (
      !Number.isInteger(sample.observedIndex) ||
      sample.observedIndex < 0 ||
      sample.observedIndex >= sample.logits.length
    ) {
      throw new RangeError('Classe observée invalide.')
    }
    for (const logit of sample.logits) {
      if (typeof logit !== 'number' || Number.isNaN(logit) || logit === Number.POSITIVE_INFINITY) {
        throw new RangeError('Logit invalide.')
      }
    }
  }
}

function objectiveAt(samples: readonly TemperatureSample[], temperature: number): Objective {
  let nll = 0
  let brier = 0
  for (const sample of samples) {
    const probabilities = temperatureSoftmax(sample.logits, temperature)
    nll += negativeLogLikelihood(probabilities, sample.observedIndex)
    brier += brierScoreMulticlass(probabilities, sample.observedIndex)
  }
  return { nll: nll / samples.length, brier: brier / samples.length }
}

/** Meilleur objectif : NLL minimale, puis Brier en cas d'égalité. */
function isBetter(candidate: Objective, reference: Objective, nllTolerance: number): boolean {
  if (candidate.nll < reference.nll - nllTolerance) return true
  if (Math.abs(candidate.nll - reference.nll) <= nllTolerance && candidate.brier < reference.brier) {
    return true
  }
  return false
}

/**
 * Calibration par température dans [0.1, 20.0] : grille logarithmique
 * déterministe puis recherche dorée autour du meilleur intervalle, NLL
 * minimisée avec tie-break Brier.
 */
export function fitTemperature(
  samples: readonly TemperatureSample[],
  options: FitTemperatureOptions = {},
): TemperatureFit {
  validateTemperatureSamples(samples)
  const min = options.min ?? 0.1
  const max = options.max ?? 20.0
  const gridSteps = options.gridSteps ?? 61
  const tolerance = options.tolerance ?? 1e-12
  if (
    typeof min !== 'number' || typeof max !== 'number' || !Number.isFinite(min) || !Number.isFinite(max) ||
    min <= 0 || max < min
  ) {
    throw new RangeError('Bornes de température invalides.')
  }
  if (!Number.isInteger(gridSteps) || gridSteps < 2) {
    throw new RangeError('Grille de température invalide.')
  }
  if (typeof tolerance !== 'number' || !Number.isFinite(tolerance) || tolerance < 0) {
    throw new RangeError('Tolérance invalide.')
  }

  const evaluated: Array<{ readonly temperature: number; readonly objective: Objective }> = []
  const evaluate = (temperature: number): Objective => {
    const objective = objectiveAt(samples, temperature)
    evaluated.push({ temperature, objective })
    return objective
  }

  const gridTemperature = (step: number): number =>
    min * (max / min) ** (step / (gridSteps - 1))
  let bestIndex = 0
  let bestObjective = evaluate(gridTemperature(0))
  for (let step = 1; step < gridSteps; step += 1) {
    const objective = evaluate(gridTemperature(step))
    if (isBetter(objective, bestObjective, tolerance)) {
      bestObjective = objective
      bestIndex = step
    }
  }

  let low = gridTemperature(Math.max(0, bestIndex - 1))
  let high = gridTemperature(Math.min(gridSteps - 1, bestIndex + 1))
  const phi = (Math.sqrt(5) - 1) / 2

  let c = high - phi * (high - low)
  let d = low + phi * (high - low)
  let fc = evaluate(c).nll
  let fd = evaluate(d).nll
  for (let iteration = 0; iteration < 64 && high - low > 1e-10; iteration += 1) {
    if (fc <= fd) {
      high = d
      d = c
      fd = fc
      c = high - phi * (high - low)
      fc = evaluate(c).nll
    } else {
      low = c
      c = d
      fc = fd
      d = low + phi * (high - low)
      fd = evaluate(d).nll
    }
  }
  evaluate((low + high) / 2)

  let chosen = evaluated[0]
  for (const candidate of evaluated) {
    if (isBetter(candidate.objective, chosen.objective, tolerance)) chosen = candidate
  }
  const before = objectiveAt(samples, 1)
  return {
    temperature: chosen.temperature,
    negativeLogLikelihood: chosen.objective.nll,
    brierScore: chosen.objective.brier,
    beforeNegativeLogLikelihood: before.nll,
    beforeBrierScore: before.brier,
  }
}

export function uniformDistribution(n: number): number[] {
  if (!Number.isInteger(n) || n < 2) throw new RangeError('Taille de distribution invalide.')
  return Array.from({ length: n }, () => 1 / n)
}
