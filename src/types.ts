/**
 * Sheikh Decision Engine (SDE) v1.3 — contrat public.
 *
 * Trois primitives universelles (noul / choice / score), des métriques
 * mathématiques explicites et une politique de seuils appliquée en code.
 * Aucun secret ni texte utilisateur ne doit jamais apparaître dans un message
 * d'erreur.
 */

export type DecisionSource =
  | 'deterministic'
  | 'deepseek_logprobs'
  | 'deepseek_fallback_json'
  | 'deepseek_abstain_no_logprobs'
  | 'openai_compatible_logprobs'
  | 'openai_compatible_fallback_json'
  | 'openai_compatible_abstain_no_logprobs'
  | 'anthropic_structured_single'
  | 'anthropic_structured_consensus'
  | 'anthropic_abstain_malformed'

export type QuestionKind = 'noul' | 'choice' | 'score'

export type ChoiceDebiasMode = 'auto' | 'none' | 'cyclic'

export type BatchMode = 'single' | 'multi'

export type EntropyBand = 'clear' | 'uncertain' | 'very_uncertain'

export type Recommendation = 'accept' | 'escalate' | 'abstain'

export type DataClass = 'public' | 'internal' | 'confidential' | 'restricted'

export type DecisionRisk = 'standard' | 'sensible'

export type CostStatus = 'known' | 'reserved' | 'unknown' | 'zero_local'

export interface TrustPolicy {
  /** Liste blanche explicite des modèles autorisés. Si définie, tout autre modèle est refusé. */
  readonly allowedModels?: readonly string[]
  /** Classes de données autorisées par modèle exact (ou '*' explicitement configuré). */
  readonly allowedDataClassesByModel?: Readonly<Record<string, readonly DataClass[]>>
  /** Classe minimale et par défaut. La plus stricte des deux configurations prévaut. */
  readonly defaultDataClass?: DataClass
  /** Si true (défaut dès qu'une TrustPolicy est fournie), refuse tout modèle ou classe non listé. */
  readonly requireExplicitAllow?: boolean
}

export interface RequestBudgetReservation {
  readonly worstCaseUsd: number
  settle(usage?: Pick<AdapterUsage, 'promptTokens' | 'completionTokens' | 'cacheHitTokens' | 'cacheMissTokens'>): void
  keepReserved(): void
}

export interface RequestBudgetSnapshot {
  readonly maxUsd: number
  readonly spentUsd: number
  readonly reservedUsd: number
  readonly remainingUsd: number
  readonly attempts: number
  readonly lostAttempts: number
  readonly costStatus: CostStatus
}

export interface RequestBudgetGuard {
  readonly maxUsd: number
  readonly spentUsd: number
  readonly reservedUsd: number
  readonly attempts: number
  readonly lostAttempts: number
  readonly unknownCostSeen: boolean
  readonly exceeded: boolean
  reserve(body: Record<string, unknown>, rates: TokenRates | undefined): RequestBudgetReservation
  snapshot(): RequestBudgetSnapshot
}

export type AbstainReason =
  | 'LOW_COVERED_MASS'
  | 'LOW_CONFIDENCE'
  | 'HIGH_ENTROPY'
  | 'LOW_MARGIN'
  | 'INVALID_METRICS'
  | 'DEGENERATE_LOGPROBS'
  | 'SENSITIVE_RISK'

export type FallbackMode = 'abstain' | 'json'

// ---------------------------------------------------------------------------
// Questions
// ---------------------------------------------------------------------------

export interface NoulQuestion {
  readonly kind: 'noul'
  readonly id: string
  readonly prompt: string
  readonly positiveLabel?: string
  readonly negativeLabel?: string
}

export interface ChoiceQuestion {
  readonly kind: 'choice'
  readonly id: string
  readonly prompt: string
  /** 2 à 20 options uniques après trim. */
  readonly options: readonly string[]
  /**
   * `auto` (défaut) : passage unique si le résultat est clair, sinon second
   * passage cyclique (rotation floor(n/2)) et moyenne.
   * `cyclic` exécute toujours identité + rotation floor(n/2) et moyenne.
   * `none` exécute uniquement l'identité.
   */
  readonly debias?: ChoiceDebiasMode
}

export interface ScoreQuestion {
  readonly kind: 'score'
  readonly id: string
  readonly prompt: string
  /** Entier 2..20 ; les valeurs vont de 0 à scale - 1. */
  readonly scale: number
  readonly lowLabel?: string
  readonly highLabel?: string
}

export type DecisionQuestion = NoulQuestion | ChoiceQuestion | ScoreQuestion

export interface DecisionRequest {
  /** Contexte non fiable, échappé en XML avant tout envoi au modèle. */
  readonly state: string
  /** 1 à 32 questions. */
  readonly questions: readonly DecisionQuestion[]
  readonly policy?: Partial<DecisionPolicy>
  /** Classe de donnée pour l'autorisation modèle et l'isolation du cache. */
  readonly dataClass?: DataClass
  /** Identifiant de locataire / espace pour isoler le cache. */
  readonly tenantId?: string
  /** Niveau de risque : 'sensible' force toujours une revue humaine. */
  readonly risk?: DecisionRisk
  /** Plafond ferme USD pour cette demande (retries et replis inclus). */
  readonly maxCostUsd?: number
}

export interface SimpleDecisionRequest {
  /** Dossier ou contexte non fiable, échappé en XML avant tout envoi. */
  readonly dossier: string
  /** Question en français ; défaut : choix parmi les options autorisées. */
  readonly question?: string
  /** 2 à 20 choix autorisés uniques. */
  readonly choix: readonly string[]
  /** Niveau de risque : 'sensible' impose toujours une revue humaine. */
  readonly risque: DecisionRisk
  readonly dataClass?: DataClass
  readonly tenantId?: string
  readonly maxCostUsd?: number
  readonly debias?: ChoiceDebiasMode
}

export type SimpleVerdict = 'retenu' | 'a_verifier'

export interface SimpleDecisionResult {
  readonly statut: SimpleVerdict
  readonly label: 'Décision retenue' | 'À vérifier'
  readonly choix: string
  readonly motif: string
  readonly appels: number
  readonly tentativesPerdues: number
  readonly modeleUtilise?: string
  readonly cacheUtilise: boolean
  readonly coutStatut: CostStatus
  readonly coutLabel: string
  readonly coutEstimeUsd: number | null
  readonly coutReserveUsd: number
  readonly budgetRestantUsd?: number
  readonly decision: Decision
  readonly response: DecisionResponse
}

// ---------------------------------------------------------------------------
// Politique et métriques
// ---------------------------------------------------------------------------

export interface DecisionPolicy {
  readonly minConfidence: number
  readonly maxNormalizedEntropy: number
  readonly minCoveredMass: number
  readonly minMargin: number
  readonly temperature: number
  readonly escalateOnUncertain: boolean
  /** Priorité : temperatureByQuestionId > temperatureByKind > temperature. */
  readonly temperatureByKind?: Readonly<Partial<Record<QuestionKind, number>>>
  readonly temperatureByQuestionId?: Readonly<Record<string, number>>
}

export const DEFAULT_POLICY: DecisionPolicy = Object.freeze({
  minConfidence: 0.60,
  maxNormalizedEntropy: 0.50,
  minCoveredMass: 0.50,
  minMargin: 0.15,
  temperature: 1.0,
  escalateOnUncertain: true,
  temperatureByKind: Object.freeze({}),
  temperatureByQuestionId: Object.freeze({}),
})

export interface DecisionMetrics {
  readonly confidence: number
  readonly normalizedEntropy: number
  readonly entropyBand: EntropyBand
  readonly margin: number
  readonly ratio: number
  /** Masse de probabilité brute capturée sur les symboles autorisés, avant renormalisation. */
  readonly coveredMass: number
  /** Renseigné par un cache décisionnel mémoire lors d'un hit. */
  readonly cacheHit?: true
}

export interface PolicyEvaluation {
  readonly recommendation: Recommendation
  readonly abstainReason?: AbstainReason
}

interface DecisionCommon extends DecisionMetrics, PolicyEvaluation {
  readonly id: string
  readonly prompt: string
  readonly source: DecisionSource
  /**
   * Distribution complète, dans l'ordre :
   * - noul : [oui, non] ;
   * - choice : ordre de `options` ;
   * - score : valeurs 0..scale-1.
   */
  readonly probabilities: readonly number[]
  /**
   * Logits de classe relatifs au maximum (max = 0), sans underflow float64,
   * pour la calibration OOF et les logprobs très négatifs (Mode A).
   */
  readonly rawLogits?: readonly number[]
  /** Vrai si le fournisseur a renvoyé des top_logprobs écrasés (<= -9000). */
  readonly degenerateLogprobs?: boolean
}

export interface NoulDecision extends DecisionCommon {
  readonly kind: 'noul'
  readonly answer: boolean
  readonly probabilities: readonly [number, number]
}

export interface ChoiceDecision extends DecisionCommon {
  readonly kind: 'choice'
  readonly answer: string
  readonly options: readonly string[]
  readonly probabilities: readonly number[]
  /** Vrai si `debias: 'auto'` a déclenché le second passage cyclique. */
  readonly adaptiveDebiasTriggered?: boolean
}

export interface ScoreDecision extends DecisionCommon {
  readonly kind: 'score'
  readonly scale: number
  /** Moyenne pondérée Σ i·p_i. */
  readonly score: number
  /** Écart absolu moyen autour de la moyenne : Σ p_i·|i - score|. */
  readonly mad: number
  /** Arrondi borné 0..scale-1. */
  readonly roundedScore: number
  readonly probabilities: readonly number[]
}

export type Decision = NoulDecision | ChoiceDecision | ScoreDecision

// ---------------------------------------------------------------------------
// Adaptateur et moteur
// ---------------------------------------------------------------------------

/** Usage brut d'un lot d'appels, avant coûts et compteurs déterministes. */
export interface AdapterUsage {
  readonly promptTokens: number
  readonly completionTokens: number
  readonly cacheHitTokens: number
  readonly cacheMissTokens: number
  readonly apiCalls: number
  /** Nombre de questions choice pour lesquelles `debias: 'auto'` a lancé un 2e passage. */
  readonly adaptiveDebiasTriggered: number
}

export interface AdapterContext {
  readonly state: string
  readonly policy: DecisionPolicy
  readonly dataClass?: DataClass
  readonly tenantId?: string
  readonly trust?: TrustPolicy
  readonly budget?: RequestBudgetGuard
}

export interface AdapterBatchResult {
  readonly decisions: readonly Decision[]
  readonly usage: AdapterUsage
  /** Identifiant réel du modèle ayant servi le lot (renseigné par les adaptateurs). */
  readonly modelUsed?: string
  /** Vrai si le résultat provient d'un adaptateur de secours. */
  readonly servedByFallback?: boolean
  /** Nombre de tentatives perdues ou sans usage exploitable observées. */
  readonly lostAttempts?: number
  /** Coût réel/réservé connu si un tarif vérifié a été appliqué ; null si tarif inconnu. */
  readonly costStatus?: CostStatus
  readonly reservedCostUsd?: number
}

export interface DecisionAdapter {
  decide(
    questions: readonly DecisionQuestion[],
    context: AdapterContext,
  ): Promise<AdapterBatchResult>
}

export interface SdeUsageSummary {
  readonly promptTokens: number
  readonly completionTokens: number
  readonly cacheHitTokens: number
  readonly cacheMissTokens: number
  readonly apiCalls: number
  readonly deterministicHits: number
  readonly cacheHits: number
  readonly adaptiveDebiasTriggered: number
  /** null si le tarif du modèle est inconnu (jamais 0 USD silencieux). */
  readonly estimatedCostUsdOffPeak: number | null
  /** null si le tarif du modèle est inconnu (jamais 0 USD silencieux). */
  readonly estimatedCostUsdPeak: number | null
  readonly costStatus: CostStatus
  readonly reservedCostUsd: number
  readonly lostAttempts: number
  readonly budgetRemainingUsd?: number
  readonly maxCostUsd?: number
  readonly modelUsed?: string
}

export interface DecisionResponse {
  readonly decisions: readonly Decision[]
  readonly usage: SdeUsageSummary
  readonly latencyMs: number
  readonly policy: DecisionPolicy
}

// ---------------------------------------------------------------------------
// Erreurs typées
// ---------------------------------------------------------------------------

export type SdeErrorCode =
  | 'INVALID_INPUT'
  | 'NOT_CONFIGURED'
  | 'INVALID_URL'
  | 'UPSTREAM_FAILED'
  | 'TIMEOUT'
  | 'MALFORMED_RESPONSE'
  | 'BUDGET_EXCEEDED'
  | 'COST_UNKNOWN'
  | 'MODEL_FORBIDDEN'
  | 'DATA_CLASS_FORBIDDEN'

const SAFE_ERROR_MESSAGES: Readonly<Record<SdeErrorCode, string>> = Object.freeze({
  INVALID_INPUT: 'Entrée SDE invalide.',
  NOT_CONFIGURED: 'Adaptateur SDE non configuré.',
  INVALID_URL: 'URL de fournisseur invalide.',
  UPSTREAM_FAILED: 'Fournisseur de décision temporairement indisponible.',
  TIMEOUT: 'Fournisseur de décision trop lent.',
  MALFORMED_RESPONSE: 'Réponse du fournisseur de décision illisible.',
  BUDGET_EXCEEDED: 'Plafond de dépense atteint : envoi bloqué.',
  COST_UNKNOWN: 'Tarif du modèle inconnu : envoi bloqué sous plafond.',
  MODEL_FORBIDDEN: 'Modèle non autorisé ou retiré par la politique de confiance.',
  DATA_CLASS_FORBIDDEN: 'Classe de donnée non autorisée pour ce modèle.',
})

export class SdeError extends Error {
  readonly code: SdeErrorCode
  readonly status?: number

  constructor(code: SdeErrorCode, status?: number) {
    super(SAFE_ERROR_MESSAGES[code])
    this.name = 'SdeError'
    this.code = code
    if (status !== undefined) this.status = status
  }
}

// ---------------------------------------------------------------------------
// Tarifs officiels deepseek-flash (décembre 2026), USD par million de tokens
// ---------------------------------------------------------------------------

export interface TokenRates {
  readonly cacheHitInput: number
  readonly cacheMissInput: number
  readonly output: number
}

export type DeepSeekFlashRates = TokenRates

export interface AdapterCostRates {
  readonly offPeak: TokenRates
  readonly peak: TokenRates
}

export const DEEPSEEK_FLASH_RATES_OFF_PEAK: DeepSeekFlashRates = Object.freeze({
  cacheHitInput: 0.003,
  cacheMissInput: 0.15,
  output: 0.60,
})

export const DEEPSEEK_FLASH_RATES_PEAK: DeepSeekFlashRates = Object.freeze({
  cacheHitInput: 0.006,
  cacheMissInput: 0.30,
  output: 1.20,
})

/**
 * Tarifs officiels OpenAI vérifiés le 2026-12-19 (developers.openai.com/api/docs/pricing,
 * contexte court <= 272K tokens, USD / 1M tokens).
 * - Long (> 272K input) : 2x entrée/cache, 1.5x sortie.
 * - Fast : 2x ; résidence régionale : +10 % ; Batch/Flex : 50 %.
 * - Cache write facturé 1.25x l'entrée standard (utilisé sur `peak` par prudence).
 * Aucun autre modèle OpenAI n'hérite de ces tarifs.
 */
export const OPENAI_MODEL_RATES: Readonly<Record<string, AdapterCostRates>> = Object.freeze({
  'gpt-6-luna': Object.freeze({
    offPeak: Object.freeze({ cacheHitInput: 0.01, cacheMissInput: 0.10, output: 0.50 }),
    peak: Object.freeze({ cacheHitInput: 0.01, cacheMissInput: 0.125, output: 0.50 }),
  }),
  'gpt-6.1-terra': Object.freeze({
    offPeak: Object.freeze({ cacheHitInput: 0.05, cacheMissInput: 1.0, output: 5.0 }),
    peak: Object.freeze({ cacheHitInput: 0.05, cacheMissInput: 1.25, output: 5.0 }),
  }),
  'gpt-6.2-sol': Object.freeze({
    offPeak: Object.freeze({ cacheHitInput: 0.10, cacheMissInput: 2.0, output: 10.0 }),
    peak: Object.freeze({ cacheHitInput: 0.10, cacheMissInput: 2.50, output: 10.0 }),
  }),
  'gpt-6.3-astra': Object.freeze({
    offPeak: Object.freeze({ cacheHitInput: 0.40, cacheMissInput: 8.0, output: 40.0 }),
    peak: Object.freeze({ cacheHitInput: 0.40, cacheMissInput: 10.0, output: 40.0 }),
  }),
})

/**
 * Plafonds de tarification par fournisseur (USD par million de tokens).
 * - DeepSeek : tarifs officiels `deepseek-flash`.
 * - OpenAI : tarifs officiels `gpt-6-luna` (cache write en borne peak).
 *   `gpt-5-nano` et `gpt-4.1-nano` ont été retirés en oct./déc. 2026.
 * - Kimi / Anthropic : plafonds conservateurs majorés pour leurs modèles par défaut uniquement.
 */
export const PROVIDER_CONSERVATIVE_PEAK_RATES: Readonly<
  Record<'deepseek' | 'kimi' | 'openai' | 'anthropic', TokenRates>
> = Object.freeze({
  // DeepSeek : tarifs officiels deepseek-flash inchangés.
  deepseek: DEEPSEEK_FLASH_RATES_PEAK,
  // Kimi (kimi-k3.1-pro) : plafond conservateur.
  kimi: Object.freeze({ cacheHitInput: 0.25, cacheMissInput: 1.0, output: 4.0 }),
  // OpenAI gpt-6-luna (doc officielle 2026-12-19, contexte court <= 272K, cache write en peak).
  openai: OPENAI_MODEL_RATES['gpt-6-luna'].peak,
  // Anthropic claude-haiku-4-5 (fin 2026) : plafond conservateur majoré.
  anthropic: Object.freeze({ cacheHitInput: 0.15, cacheMissInput: 1.25, output: 6.0 }),
})

export function estimateUsageCostUsd(
  usage: Pick<AdapterUsage, 'promptTokens' | 'completionTokens' | 'cacheHitTokens' | 'cacheMissTokens'>,
  rates: TokenRates,
): number {
  return (
    usage.cacheHitTokens * rates.cacheHitInput +
    usage.cacheMissTokens * rates.cacheMissInput +
    usage.completionTokens * rates.output
  ) / 1_000_000
}
