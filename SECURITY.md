# Politique de sécurité — Sheikh Decision Engine (SDE) Core

## Signaler une vulnérabilité

Merci de ne **jamais** ouvrir d'issue publique pour une vulnérabilité de sécurité.

Utilisez **GitHub Security Advisories (Private Vulnerability Reporting)** directement depuis l'onglet *Security* du dépôt pour nous transmettre un rapport confidentiel comprenant :
- la version ou le SHA concerné ;
- un scénario minimal de reproduction sur **données fictives** (aucune donnée client, aucune clé API réelle) ;
- l'impact estimé (SSRF, contournement de politique de confiance, dépassement de plafond budgétaire, fuite inter-locataires, etc.).

## Délais indicatifs

- **Accusé de réception :** sous 3 jours ouvrés.
- **Triage et évaluation initiale :** sous 7 jours ouvrés.
- **Correctif / publication coordonnée :** selon la sévérité (objectif 30 jours pour une faille critique ou haute).

## Périmètre

Sont couverts par cette politique :
- le moteur SDE Core (`src/`) et ses garanties fail-closed (`policy.ts`, `sanitize.ts`, `budget.ts`, `cache.ts`, `http.ts`, adaptateurs fournisseurs) ;
- le contrat TypeScript public et la documentation associée (`README.md`).

Hors périmètre :
- les clés API ou comptes fournisseurs gérés par l'utilisateur (**BYOK**) ;
- les offres commerciales ou services externes hébergés hors de ce dépôt.

## Modèle de confiance BYOK

SDE Core fonctionne strictement en mode **BYOK (Bring Your Own Key)** :
- **zéro télémétrie** intégrée ;
- **zéro stockage** de clé API ni d'historique sur un serveur Sheikh Technologies ;
- les paramètres `endpoint`, `allowedHosts`, `allowPrivateNetwork`, `apiKey`, `trust` et `dataClass` relèvent de la configuration opérateur de confiance et ne doivent jamais provenir d'une entrée utilisateur non fiable.
