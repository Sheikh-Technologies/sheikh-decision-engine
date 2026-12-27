# Contribuer à Sheikh Decision Engine (SDE) Core

Merci pour votre intérêt ! Ce dépôt privilégie la sobriété, la sécurité fail-closed et la portabilité stricte.

## Prérequis

- **Node.js 24+** (exécution native des fichiers TypeScript via type-stripping).
- Aucune installation de dépendance (`npm install`) n'est requise pour exécuter les tests ou le benchmark hors ligne.

## Principes techniques obligatoires

1. **Zéro dépendance dans `src/`** : n'ajoutez aucun paquet `dependencies` ni `devDependencies` au cœur.
2. **Web Standards uniquement dans `src/`** : aucun import `node:*`, aucun accès à `process.env`, aucun `eval`/`Function`/`child_process`, afin de préserver la compatibilité Cloudflare Workers et Node.js 24+.
3. **TypeScript strict effaçable** : respectez `erasableSyntaxOnly`, `verbatimModuleSyntax` et les imports explicites en `.ts` (pas d'`enum`, pas de `namespace`, pas de parameter properties).
4. **Sécurité & confidentialité** : aucun secret, aucune clé API, aucun chemin local personnel ni donnée réelle dans les commits, tests, benchmarks ou issues. Utilisez uniquement des données fictives.

## Vérifications avant proposition (PR)

```bash
node --test --test-isolation=none tests/*.test.ts
node bench/run-bench.ts
```

Si `tsc` et `oxlint` sont disponibles dans votre environnement :

```bash
npx tsc -p tsconfig.json --noEmit
npx oxlint src tests bench
```

## Processus

1. Ouvrez une branche dédiée et gardez des changements ciblés et testés.
2. Décrivez clairement le comportement attendu, la couverture de test ajoutée et les limites connues.
3. Ne lancez jamais le mode `--live` dans la CI ; toute mesure live est strictement manuelle et opt-in.
4. En soumettant une contribution, vous acceptez qu'elle soit distribuée sous **Apache License 2.0**.
