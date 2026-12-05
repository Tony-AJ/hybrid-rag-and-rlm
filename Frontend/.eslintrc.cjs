module.exports = {
  root: true,
  env: { browser: true, es2020: true },
  extends: ['eslint:recommended', 'plugin:@typescript-eslint/recommended', 'plugin:react-hooks/recommended'],
  ignorePatterns: ['dist', '.eslintrc.cjs', 'node_modules'],
  parser: '@typescript-eslint/parser',
  plugins: ['react-refresh'],
  rules: {
    'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
    // the API layer decodes untyped JSON error bodies
    '@typescript-eslint/no-explicit-any': 'off',
  },
  overrides: [
    {
      // research lab pages: kept as they were in Phase 1-3
      files: ['src/pages/lab/**', 'src/services/**'],
      rules: {
        'react-hooks/exhaustive-deps': 'off',
        '@typescript-eslint/no-unused-vars': 'off',
        '@typescript-eslint/ban-ts-comment': 'off',
        '@typescript-eslint/ban-types': 'off',
        'react-refresh/only-export-components': 'off',
      },
    },
    {
      // context providers export their hook next to the component
      files: ['src/lib/**', 'src/components/ui.tsx'],
      rules: { 'react-refresh/only-export-components': 'off' },
    },
  ],
}
