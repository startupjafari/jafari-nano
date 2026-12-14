import js from '@eslint/js';
import globals from 'globals';
import reactHooks from 'eslint-plugin-react-hooks';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  { ignores: ['dist', 'src-tauri', 'playwright-report', 'test-results'] },
  {
    files: ['**/*.{ts,tsx}'],
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    languageOptions: { ecmaVersion: 2023, globals: globals.browser },
    plugins: { 'react-hooks': reactHooks },
    rules: {
      ...reactHooks.configs.recommended.rules,
      '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
      'no-console': ['error', { allow: ['warn', 'error'] }],
    },
  },
  {
    // Design system (DESIGN_RULES.md §6): UI primitives come from the kit. Screens, layout
    // and components import Button/Dialog/Select… from src/shared/ui, never radix-ui directly.
    // The same rule (and the rest of the design guards) runs in src/architecture.test.ts.
    files: ['src/**/*.{ts,tsx}'],
    ignores: ['src/shared/ui/**'],
    rules: {
      'no-restricted-imports': [
        'error',
        {
          paths: [
            {
              name: 'radix-ui',
              message: 'Use the kit in src/shared/ui (DESIGN_RULES.md §6), not radix-ui directly.',
            },
          ],
        },
      ],
    },
  },
  {
    // The StudentHub kit (src/shared), ported from StudentHub apps/web/src/shared: `row.ref` is
    // a callback ref returned by a hook, and the effects sync with the DOM. Kept as is to stay
    // diffable with the original.
    files: ['src/shared/**/*.{ts,tsx}'],
    rules: {
      'react-hooks/refs': 'off',
      'react-hooks/set-state-in-effect': 'off',
    },
  },
  {
    // Node-side test tooling (mock daemon for e2e).
    files: ['e2e/**/*.ts', '*.config.ts'],
    languageOptions: { globals: globals.node },
    rules: { 'no-console': 'off' },
  },
);
