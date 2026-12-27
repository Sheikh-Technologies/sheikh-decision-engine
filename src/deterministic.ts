/**
 * SDE v1.1 — Étage 0 déterministe (0 ms réseau, 0 coût API).
 * Une règle composable retourne une décision complète ou null.
 */

import { applyPolicy, resolvePolicy } from './policy.ts'
import {
  DEFAULT_POLICY,
  type ChoiceDecision,
  type ChoiceQuestion,
  type Decision,
  type DecisionPolicy,
  type DecisionQuestion,
  type NoulDecision,
  type NoulQuestion,
  type ScoreDecision,
  type ScoreQuestion,
} from './types.ts'

export type DeterministicRule = (
  question: DecisionQuestion,
  state: string,
) => Decision | null

export type DeterministicValue = boolean | string | number

function oneHot(index: number, size: number): number[] {
  return Array.from({ length: size }, (_, position) => (position === index ? 1 : 0))
}

/** Construit une décision déterministe complète, parfaitement confiante. */
export function deterministicDecision(
  question: DecisionQuestion,
  value: DeterministicValue,
  policy: DecisionPolicy = DEFAULT_POLICY,
): Decision {
  const base = {
    id: question.id,
    prompt: question.prompt,
    source: 'deterministic' as const,
    confidence: 1,
    normalizedEntropy: 0,
    entropyBand: 'clear' as const,
    margin: 1,
    ratio: 1 / 1e-9,
    coveredMass: 1,
    recommendation: 'accept' as const,
  }
  let decision: Decision
  if (question.kind === 'noul') {
    if (typeof value !== 'boolean') throw new RangeError('Valeur noul déterministe invalide.')
    const probabilities: readonly [number, number] = value ? [1, 0] : [0, 1]
    decision = { ...base, kind: 'noul', answer: value, probabilities }
  } else if (question.kind === 'choice') {
    if (typeof value !== 'string') throw new RangeError('Valeur choice déterministe invalide.')
    const index = question.options.indexOf(value)
    if (index < 0) throw new RangeError('Option déterministe inconnue.')
    decision = {
      ...base,
      kind: 'choice',
      answer: value,
      options: [...question.options],
      probabilities: oneHot(index, question.options.length),
    }
  } else {
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value >= question.scale) {
      throw new RangeError('Valeur score déterministe invalide.')
    }
    decision = {
      ...base,
      kind: 'score',
      scale: question.scale,
      score: value,
      mad: 0,
      roundedScore: value,
      probabilities: oneHot(value, question.scale),
    }
  }
  return applyPolicy(decision, policy)
}

export function deterministicNoul(
  question: NoulQuestion,
  answer: boolean,
  policy: DecisionPolicy = DEFAULT_POLICY,
): NoulDecision {
  return deterministicDecision(question, answer, policy) as NoulDecision
}

export function deterministicChoice(
  question: ChoiceQuestion,
  answer: string,
  policy: DecisionPolicy = DEFAULT_POLICY,
): ChoiceDecision {
  return deterministicDecision(question, answer, policy) as ChoiceDecision
}

export function deterministicScore(
  question: ScoreQuestion,
  score: number,
  policy: DecisionPolicy = DEFAULT_POLICY,
): ScoreDecision {
  return deterministicDecision(question, score, policy) as ScoreDecision
}

/** Crée une règle qui capture les questions dont l'ID figure dans la table fournie. */
export function createDeterministicRule(
  predicate: (question: DecisionQuestion, state: string) => boolean,
  answerFor: (question: DecisionQuestion, state: string) => DeterministicValue | null,
  policy: Partial<DecisionPolicy> = {},
): DeterministicRule {
  const resolved = resolvePolicy(policy)
  return (question, state) => {
    if (!predicate(question, state)) return null
    const value = answerFor(question, state)
    if (value === null) return null
    return deterministicDecision(question, value, resolved)
  }
}
