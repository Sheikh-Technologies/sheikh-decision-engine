/**
 * SDE v1.1 — politique de seuils 100 % en code, appliquée fail-closed.
 * Toute métrique non finie ou hors bornes produit INVALID_METRICS, jamais accept.
 */

import {
  DEFAULT_POLICY,
  SdeError,
  type AbstainReason,
  type DataClass,
  type Decision,
  type DecisionMetrics,
  type DecisionPolicy,
  type DecisionRisk,
  type DecisionSource,
  type PolicyEvaluation,
  type QuestionKind,
  type TrustPolicy,
} from './types.ts'

const QUESTION_KINDS: readonly QuestionKind[] = ['noul', 'choice', 'score']
const DATA_CLASSES: readonly DataClass[] = ['public', 'internal', 'confidential', 'restricted']
const DECISION_RISKS: readonly DecisionRisk[] = ['standard', 'sensible']
const MAX_QUESTION_ID_LENGTH = 128
const MAX_TENANT_ID_LENGTH = 128

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function assertUnitInterval(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new SdeError('INVALID_INPUT')
  }
  return value
}

function assertTemperature(value: unknown): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > 10) {
    throw new SdeError('INVALID_INPUT')
  }
  return value
}

function hasControlCharacter(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index)
    if (code <= 0x1f || code === 0x7f) return true
  }
  return false
}

function mergeTemperatureByKind(
  target: Partial<Record<QuestionKind, number>>,
  raw: unknown,
): void {
  if (!isRecord(raw)) throw new SdeError('INVALID_INPUT')
  for (const [kind, value] of Object.entries(raw)) {
    if (!(QUESTION_KINDS as readonly string[]).includes(kind)) throw new SdeError('INVALID_INPUT')
    target[kind as QuestionKind] = assertTemperature(value)
  }
}

function mergeTemperatureByQuestionId(
  target: Record<string, number>,
  raw: unknown,
): void {
  if (!isRecord(raw)) throw new SdeError('INVALID_INPUT')
  for (const [questionId, value] of Object.entries(raw)) {
    if (
      questionId.length === 0 ||
      questionId.length > MAX_QUESTION_ID_LENGTH ||
      questionId.trim().length === 0 ||
      hasControlCharacter(questionId)
    ) {
      throw new SdeError('INVALID_INPUT')
    }
    target[questionId] = assertTemperature(value)
  }
}

/**
 * Fusionne les politiques (de la plus générale à la plus spécifique) et valide
 * chaque borne, y compris les températures par type et par identifiant.
 */
export function resolvePolicy(
  ...overrides: ReadonlyArray<Partial<DecisionPolicy> | undefined>
): DecisionPolicy {
  let minConfidence: number = DEFAULT_POLICY.minConfidence
  let maxNormalizedEntropy: number = DEFAULT_POLICY.maxNormalizedEntropy
  let minCoveredMass: number = DEFAULT_POLICY.minCoveredMass
  let minMargin: number = DEFAULT_POLICY.minMargin
  let temperature: number = DEFAULT_POLICY.temperature
  let escalateOnUncertain: boolean = DEFAULT_POLICY.escalateOnUncertain
  const kindTemperatures: Partial<Record<QuestionKind, number>> = {}
  const questionTemperatures: Record<string, number> = Object.create(null) as Record<string, number>

  for (const override of overrides) {
    if (override === undefined) continue
    if (!isRecord(override)) throw new SdeError('INVALID_INPUT')
    if (override.minConfidence !== undefined) {
      minConfidence = assertUnitInterval(override.minConfidence)
    }
    if (override.maxNormalizedEntropy !== undefined) {
      maxNormalizedEntropy = assertUnitInterval(override.maxNormalizedEntropy)
    }
    if (override.minCoveredMass !== undefined) {
      minCoveredMass = assertUnitInterval(override.minCoveredMass)
    }
    if (override.minMargin !== undefined) {
      minMargin = assertUnitInterval(override.minMargin)
    }
    if (override.temperature !== undefined) {
      temperature = assertTemperature(override.temperature)
    }
    if (override.escalateOnUncertain !== undefined) {
      if (typeof override.escalateOnUncertain !== 'boolean') throw new SdeError('INVALID_INPUT')
      escalateOnUncertain = override.escalateOnUncertain
    }
    if (override.temperatureByKind !== undefined) {
      mergeTemperatureByKind(kindTemperatures, override.temperatureByKind)
    }
    if (override.temperatureByQuestionId !== undefined) {
      mergeTemperatureByQuestionId(questionTemperatures, override.temperatureByQuestionId)
    }
  }

  return Object.freeze({
    minConfidence,
    maxNormalizedEntropy,
    minCoveredMass,
    minMargin,
    temperature,
    escalateOnUncertain,
    temperatureByKind: Object.freeze({ ...kindTemperatures }),
    temperatureByQuestionId: Object.freeze(
      Object.fromEntries(Object.entries(questionTemperatures)) as Record<string, number>,
    ),
  })
}

function isUnitMetric(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
}

/** Température effective : questionId > kind > policy.temperature. */
export function effectiveTemperature(
  policy: DecisionPolicy,
  questionId: string,
  kind: QuestionKind,
): number {
  const byQuestion = policy.temperatureByQuestionId
  if (byQuestion && Object.prototype.hasOwnProperty.call(byQuestion, questionId)) {
    const value = byQuestion[questionId]
    if (assertTemperature(value) === value) return value
  }
  const byKind = policy.temperatureByKind
  if (byKind && Object.prototype.hasOwnProperty.call(byKind, kind)) {
    const value = byKind[kind]
    if (value !== undefined && assertTemperature(value) === value) return value
  }
  return assertTemperature(policy.temperature)
}

function uncertainEvaluation(
  policy: { readonly escalateOnUncertain?: unknown } | undefined,
  reason: AbstainReason,
): PolicyEvaluation {
  const escalate = !(isRecord(policy) && policy.escalateOnUncertain === false)
  return {
    recommendation: escalate ? 'escalate' : 'abstain',
    abstainReason: reason,
  }
}

/**
 * Ordre d'évaluation : validité des métriques, masse couverte, confiance,
 * entropie, marge. Un NaN, un Infinity ou une borne invalide n'est jamais accepté.
 */
export function evaluatePolicy(
  metrics: Pick<DecisionMetrics, 'confidence' | 'normalizedEntropy' | 'margin' | 'coveredMass'>,
  policy: DecisionPolicy,
): PolicyEvaluation {
  const safePolicy = isRecord(policy) ? policy : undefined
  const policyValid = safePolicy !== undefined &&
    isUnitMetric(safePolicy.minCoveredMass) &&
    isUnitMetric(safePolicy.minConfidence) &&
    isUnitMetric(safePolicy.maxNormalizedEntropy) &&
    isUnitMetric(safePolicy.minMargin) &&
    typeof safePolicy.escalateOnUncertain === 'boolean'
  if (
    !policyValid ||
    !isRecord(metrics) ||
    !isUnitMetric(metrics.coveredMass) ||
    !isUnitMetric(metrics.confidence) ||
    !isUnitMetric(metrics.normalizedEntropy) ||
    !isUnitMetric(metrics.margin)
  ) {
    return uncertainEvaluation(safePolicy, 'INVALID_METRICS')
  }
  const validPolicy = policy as DecisionPolicy
  let reason: AbstainReason | undefined
  if (metrics.coveredMass < validPolicy.minCoveredMass) reason = 'LOW_COVERED_MASS'
  else if (metrics.confidence < validPolicy.minConfidence) reason = 'LOW_CONFIDENCE'
  else if (metrics.normalizedEntropy > validPolicy.maxNormalizedEntropy) reason = 'HIGH_ENTROPY'
  else if (metrics.margin < validPolicy.minMargin) reason = 'LOW_MARGIN'
  if (reason === undefined) return { recommendation: 'accept' }
  return uncertainEvaluation(validPolicy, reason)
}

/** Provenances d'abstention qui ne doivent jamais produire `accept`, quelle que soit la politique. */
export function isAbstainSource(source: DecisionSource): boolean {
  return (
    source === 'anthropic_abstain_malformed' ||
    source === 'deepseek_abstain_no_logprobs' ||
    source === 'openai_compatible_abstain_no_logprobs'
  )
}

/** Recalcule la recommandation officielle sans faire confiance à celle de l'adaptateur. */
export function applyPolicy<T extends Decision>(decision: T, policy: DecisionPolicy): T {
  const copy = { ...decision } as unknown as Record<string, unknown>
  if (decision.degenerateLogprobs === true) {
    // Fail-closed absolu : des logprobs écrasés par le fournisseur ne sont jamais acceptés.
    copy.recommendation = 'abstain'
    copy.abstainReason = 'DEGENERATE_LOGPROBS'
    return copy as unknown as T
  }
  if (isAbstainSource(decision.source)) {
    // Fail-closed absolu : une distribution d'abstention reste une abstention,
    // même avec une politique permissive (seuils à zéro).
    copy.recommendation = 'abstain'
    copy.abstainReason = 'LOW_COVERED_MASS'
    return copy as unknown as T
  }
  const evaluation = evaluatePolicy(decision, policy)
  copy.recommendation = evaluation.recommendation
  if (evaluation.abstainReason === undefined) delete copy.abstainReason
  else copy.abstainReason = evaluation.abstainReason
  return copy as unknown as T
}

export function isValidDataClass(value: unknown): value is DataClass {
  return typeof value === 'string' && (DATA_CLASSES as readonly string[]).includes(value)
}

export function isValidDecisionRisk(value: unknown): value is DecisionRisk {
  return typeof value === 'string' && (DECISION_RISKS as readonly string[]).includes(value)
}

export function validateTenantId(value: unknown): string | undefined {
  if (value === undefined) return undefined
  if (
    typeof value !== 'string' ||
    value.length === 0 ||
    value.length > MAX_TENANT_ID_LENGTH ||
    value.trim().length === 0 ||
    hasControlCharacter(value)
  ) {
    throw new SdeError('INVALID_INPUT')
  }
  return value.trim()
}

export function validateTrustPolicy(trust: unknown): TrustPolicy | undefined {
  if (trust === undefined) return undefined
  if (!isRecord(trust)) throw new SdeError('INVALID_INPUT')
  let allowedModels: readonly string[] | undefined
  if (trust.allowedModels !== undefined) {
    if (!Array.isArray(trust.allowedModels)) throw new SdeError('INVALID_INPUT')
    const models: string[] = []
    for (const model of trust.allowedModels) {
      if (typeof model !== 'string' || model.trim().length === 0 || hasControlCharacter(model)) {
        throw new SdeError('INVALID_INPUT')
      }
      models.push(model.trim())
    }
    allowedModels = Object.freeze(models)
  }
  let allowedDataClassesByModel: Readonly<Record<string, readonly DataClass[]>> | undefined
  if (trust.allowedDataClassesByModel !== undefined) {
    if (!isRecord(trust.allowedDataClassesByModel)) throw new SdeError('INVALID_INPUT')
    const map: Record<string, readonly DataClass[]> = Object.create(null) as Record<string, readonly DataClass[]>
    for (const [model, classes] of Object.entries(trust.allowedDataClassesByModel)) {
      if (model.trim().length === 0 || hasControlCharacter(model) || !Array.isArray(classes)) {
        throw new SdeError('INVALID_INPUT')
      }
      const validated: DataClass[] = []
      for (const cls of classes) {
        if (!isValidDataClass(cls)) throw new SdeError('INVALID_INPUT')
        validated.push(cls)
      }
      map[model.trim()] = Object.freeze(validated)
    }
    allowedDataClassesByModel = Object.freeze(Object.fromEntries(Object.entries(map)))
  }
  if (trust.defaultDataClass !== undefined && !isValidDataClass(trust.defaultDataClass)) {
    throw new SdeError('INVALID_INPUT')
  }
  if (trust.requireExplicitAllow !== undefined && typeof trust.requireExplicitAllow !== 'boolean') {
    throw new SdeError('INVALID_INPUT')
  }
  return Object.freeze({
    ...(allowedModels !== undefined ? { allowedModels } : {}),
    ...(allowedDataClassesByModel !== undefined ? { allowedDataClassesByModel } : {}),
    ...(trust.defaultDataClass !== undefined ? { defaultDataClass: trust.defaultDataClass } : {}),
    requireExplicitAllow: trust.requireExplicitAllow ?? true,
  })
}

/**
 * Vérifie l'autorisation (modèle, classe de donnée) avant tout envoi ou lecture de cache.
 * - Si aucune TrustPolicy n'est définie : aucune restriction implicite, sauf si la
 *   classe est `restricted` (refus fail-closed sans politique explicite).
 * - Dès qu'une TrustPolicy est définie : refus fail-closed si le modèle ou la classe
 *   n'est pas explicitement autorisé (sauf si requireExplicitAllow === false).
 */
export function assertModelAndDataClassAllowed(
  trust: TrustPolicy | undefined,
  model: string | undefined,
  dataClass: DataClass | undefined,
): void {
  const effectiveClass = dataClass ?? trust?.defaultDataClass
  if (trust === undefined) {
    if (effectiveClass === 'restricted') throw new SdeError('DATA_CLASS_FORBIDDEN')
    return
  }
  const requireExplicit = trust.requireExplicitAllow !== false
  if (trust.allowedModels !== undefined) {
    if (model === undefined || model.trim().length === 0 || !trust.allowedModels.includes(model)) {
      throw new SdeError('MODEL_FORBIDDEN')
    }
  } else if (requireExplicit && trust.allowedDataClassesByModel === undefined) {
    throw new SdeError('MODEL_FORBIDDEN')
  }
  if (trust.allowedDataClassesByModel !== undefined) {
    if (model === undefined || model.trim().length === 0) throw new SdeError('MODEL_FORBIDDEN')
    const hasExact = Object.prototype.hasOwnProperty.call(trust.allowedDataClassesByModel, model)
    const hasWildcard = Object.prototype.hasOwnProperty.call(trust.allowedDataClassesByModel, '*')
    const allowedClasses = hasExact
      ? trust.allowedDataClassesByModel[model]
      : hasWildcard
        ? trust.allowedDataClassesByModel['*']
        : undefined
    if (allowedClasses === undefined) {
      if (requireExplicit) throw new SdeError('MODEL_FORBIDDEN')
      return
    }
    if (effectiveClass === undefined) {
      if (requireExplicit) throw new SdeError('DATA_CLASS_FORBIDDEN')
      return
    }
    if (!allowedClasses.includes(effectiveClass)) {
      throw new SdeError('DATA_CLASS_FORBIDDEN')
    }
  } else if (effectiveClass === 'restricted') {
    throw new SdeError('DATA_CLASS_FORBIDDEN')
  }
}

/** Libellé français actionnable pour un motif d'abstention / escalade. */
export function formatFrenchAbstainReason(reason: AbstainReason | undefined): string {
  switch (reason) {
    case 'SENSITIVE_RISK':
      return 'Demande sensible : vérification humaine obligatoire avant action.'
    case 'LOW_COVERED_MASS':
      return 'Le modèle n’a pas fourni assez de probabilité exploitable sur les choix autorisés.'
    case 'LOW_CONFIDENCE':
      return 'Doute trop élevé : la confiance est sous le seuil fixé par la politique.'
    case 'HIGH_ENTROPY':
      return 'Réponses trop partagées entre plusieurs choix.'
    case 'LOW_MARGIN':
      return 'Écart insuffisant entre le premier choix et le suivant.'
    case 'DEGENERATE_LOGPROBS':
      return 'Scores de confiance fournisseur invalides (dégénérés) : vérification requise.'
    case 'INVALID_METRICS':
      return 'Métriques de confiance invalides : refus de sécurité.'
    default:
      return 'Décision suffisamment claire selon la politique configurée.'
  }
}
