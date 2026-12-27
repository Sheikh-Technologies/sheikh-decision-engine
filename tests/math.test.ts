import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  brierScoreBinary,
  brierScoreMulticlass,
  choiceConfidence,
  entropyBand,
  expectedCalibrationError,
  fitTemperature,
  marginAndRatio,
  negativeLogLikelihood,
  normalizedEntropy,
  noulConfidence,
  scoreStats,
  temperatureSoftmax,
  uniformDistribution,
  uniformMad,
} from '../src/math.ts'

function close(actual: number, expected: number, tolerance = 1e-9): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `attendu ${expected} ± ${tolerance}, obtenu ${actual}`,
  )
}

describe('SDE math — softmax, confiances et distributions', () => {
  it('temperatureSoftmax est stable sur de grands logits et respecte la température', () => {
    const stable = temperatureSoftmax([1000, 1001], 1)
    close(stable[0], 1 / (1 + Math.E), 1e-12)
    close(stable[1], Math.E / (1 + Math.E), 1e-12)
    assert.deepEqual(temperatureSoftmax([5, 5], 0.7), [0.5, 0.5])
    const sharp = temperatureSoftmax([1, 2, 3], 0.5)
    const soft = temperatureSoftmax([1, 2, 3], 2)
    assert.ok(sharp[2] > soft[2])
    close(sharp[0], Math.exp(-4) / (Math.exp(-4) + Math.exp(-2) + 1), 1e-12)
    close(soft[0], Math.exp(-1) / (Math.exp(-1) + Math.exp(-0.5) + 1), 1e-12)
    assert.deepEqual(temperatureSoftmax([Number.NEGATIVE_INFINITY, -1], 1), [0, 1])
    assert.deepEqual(temperatureSoftmax([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY], 1), [0.5, 0.5])
    assert.throws(() => temperatureSoftmax([1, 2], 0), RangeError)
    assert.throws(() => temperatureSoftmax([1, 2], Number.NaN), RangeError)
    assert.throws(() => temperatureSoftmax([], 1), RangeError)
    assert.throws(() => temperatureSoftmax([1, Number.POSITIVE_INFINITY], 1), RangeError)
  })

  it('noulConfidence = |2p - 1|', () => {
    assert.equal(noulConfidence(0.5), 0)
    assert.equal(noulConfidence(0.75), 0.5)
    assert.equal(noulConfidence(1), 1)
    assert.equal(noulConfidence(0), 1)
    assert.throws(() => noulConfidence(1.01), RangeError)
  })

  it('choiceConfidence normalise (pMax - 1/n) / (1 - 1/n)', () => {
    close(choiceConfidence([0.7, 0.2, 0.1]), 0.55, 1e-12)
    close(choiceConfidence([0.25, 0.25, 0.25, 0.25]), 0, 1e-12)
    close(choiceConfidence([1, 0]), 1, 1e-12)
    assert.throws(() => choiceConfidence([0.7, 0.7]), RangeError)
    assert.throws(() => choiceConfidence([1]), RangeError)
  })

  it('uniformMad et scoreStats sont vérifiables à la main', () => {
    close(uniformMad(2), 0.5)
    close(uniformMad(3), 2 / 3)
    close(uniformMad(5), 1.2)

    const uniform = scoreStats([1 / 3, 1 / 3, 1 / 3])
    close(uniform.mean, 1)
    close(uniform.mad, 2 / 3)
    close(uniform.confidence, 0, 1e-12)

    const left = scoreStats([1, 0, 0])
    close(left.mean, 0)
    close(left.mad, 0)
    close(left.confidence, 1)

    const custom = scoreStats([0, 0.5, 0.5])
    close(custom.mean, 1.5)
    close(custom.mad, 0.5)
    close(custom.confidence, 1 - 0.5 / (2 / 3), 1e-12)
  })

  it('normalizedEntropy et entropyBand respectent les bornes exactes', () => {
    assert.equal(normalizedEntropy([1, 0, 0]), 0)
    close(normalizedEntropy([0.25, 0.25, 0.25, 0.25]), 1, 1e-12)
    close(normalizedEntropy([1 / 3, 1 / 3, 0, 1 / 3]), Math.log(3) / Math.log(4), 1e-12)
    close(normalizedEntropy([0.8, 0.2]), 0.7219280948873623, 1e-12)
    assert.equal(entropyBand(0), 'clear')
    assert.equal(entropyBand(0.159999), 'clear')
    assert.equal(entropyBand(0.16), 'uncertain')
    assert.equal(entropyBand(0.5), 'uncertain')
    assert.equal(entropyBand(0.500001), 'very_uncertain')
    assert.equal(entropyBand(1), 'very_uncertain')
    assert.throws(() => entropyBand(1.1), RangeError)
  })

  it('marginAndRatio gère les ex æquo et les queues nulles', () => {
    const top = marginAndRatio([0.6, 0.3, 0.1])
    close(top.margin, 0.3, 1e-12)
    close(top.ratio, 2, 1e-12)
    const tie = marginAndRatio([0.5, 0.5])
    assert.equal(tie.margin, 0)
    assert.equal(tie.ratio, 1)
    const extremes = marginAndRatio([1, 0, 0])
    assert.equal(extremes.margin, 1)
    close(extremes.ratio, 1e9, 1e-3)
  })
})

describe('SDE math — scores scientifiques et calibration', () => {
  it('Brier binaire, Brier multiclasse et NLL sont exacts', () => {
    close(brierScoreBinary(0.8, true), 0.04)
    close(brierScoreBinary(0.8, false), 0.64)
    close(brierScoreMulticlass([0.7, 0.2, 0.1], 0), 0.14)
    close(brierScoreMulticlass([0.7, 0.2, 0.1], 1), 1.14)
    close(negativeLogLikelihood([0.7, 0.2, 0.1], 2), Math.log(10))
    close(negativeLogLikelihood([1, 0], 1), -Math.log(1e-12))
    assert.throws(() => brierScoreMulticlass([0.7, 0.2, 0.1], 3), RangeError)
    assert.throws(() => negativeLogLikelihood([0.7, 0.2, 0.1], 3), RangeError)
  })

  it('expectedCalibrationError pondère chaque bac par son effectif', () => {
    const samples = [
      { confidence: 0.9, correct: true },
      { confidence: 0.9, correct: true },
      { confidence: 0.9, correct: true },
      { confidence: 0.9, correct: false },
      { confidence: 0.7, correct: true },
      { confidence: 0.7, correct: true },
    ]
    // Bac 9 : 4/6 * |0.75 - 0.90| = 0.10 ; bac 7 : 2/6 * |1.00 - 0.70| = 0.10.
    close(expectedCalibrationError(samples, 10), 0.2, 1e-12)
    close(expectedCalibrationError(samples, 5), 0.2, 1e-12)
    assert.equal(expectedCalibrationError([], 10), 0)
    assert.throws(() => expectedCalibrationError([{ confidence: 1.2, correct: true }]), RangeError)
    assert.throws(() => expectedCalibrationError(samples, 0), RangeError)
  })

  it('fitTemperature retrouve T ≈ 2,164 pour un modèle surconfiant à 80 % de réussite', () => {
    const samples = [
      ...Array.from({ length: 8 }, () => ({ logits: [3, 0], observedIndex: 0 })),
      ...Array.from({ length: 2 }, () => ({ logits: [3, 0], observedIndex: 1 })),
    ]
    const fit = fitTemperature(samples)
    // sigmoid(3 / T) = 0.8 => T = 3 / ln(4) = 2.1640425613...
    close(fit.temperature, 3 / Math.log(4), 0.01)
    assert.ok(fit.temperature >= 0.1 && fit.temperature <= 5)
    assert.ok(fit.negativeLogLikelihood < fit.beforeNegativeLogLikelihood)
    assert.ok(fit.brierScore < fit.beforeBrierScore)
    close(fit.negativeLogLikelihood, -(0.8 * Math.log(0.8) + 0.2 * Math.log(0.2)), 0.002)
    // Brier multiclasse à 2 classes = 2 * Brier binaire = 2 * 0.16.
    close(fit.brierScore, 0.32, 0.002)
    close(fit.beforeNegativeLogLikelihood, 0.8 * 0.048587351573742 + 0.2 * 3.048587351573742, 1e-9)
    const again = fitTemperature(samples)
    assert.deepEqual(again, fit)
  })

  it('fitTemperature valide les entrées et rejette les options incohérentes', () => {
    assert.throws(() => fitTemperature([]), RangeError)
    assert.throws(() => fitTemperature([{ logits: [1], observedIndex: 0 }]), RangeError)
    assert.throws(() => fitTemperature([{ logits: [1, 2], observedIndex: 2 }]), RangeError)
    assert.throws(() => fitTemperature([{ logits: [1, 2], observedIndex: 0 }], { gridSteps: 1 }), RangeError)
    assert.throws(() => fitTemperature([{ logits: [1, 2], observedIndex: 0 }], { min: 0 }), RangeError)
    const fit = fitTemperature([{ logits: [1, 2], observedIndex: 0 }], { min: 0.2, max: 3, gridSteps: 9 })
    assert.ok(fit.temperature >= 0.2 && fit.temperature <= 3)
    assert.equal(uniformDistribution(3).length, 3)
    close(uniformDistribution(3).reduce((sum, value) => sum + value, 0), 1)
  })
})
