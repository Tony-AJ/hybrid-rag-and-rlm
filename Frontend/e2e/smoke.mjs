// Browser smoke run of the Gloss app (Stage 14 step 3). Started by scripts/e2e_smoke.py,
// which runs an isolated backend (temporary data, auth on, mock model) and the Vite dev
// server, then passes the address, the account and a screenshot folder in the environment.
//
// The walk: sign in with email and password, create a knowledge base, upload a document,
// wait for it to be read, ask a question and see a cited answer, open the source, then
// visit history, workspaces, account and the admin audit log. Any page error, console
// error or failed API call fails the run.
import { createRequire } from 'node:module'
import path from 'node:path'

// require() honours NODE_PATH (a global Playwright install); ESM imports do not
const { chromium } = createRequire(import.meta.url)('playwright')

const BASE = process.env.SMOKE_URL || 'http://localhost:3000'
const EMAIL = process.env.SMOKE_EMAIL
const PASSWORD = process.env.SMOKE_PASSWORD
const SHOTS = process.env.SMOKE_SHOTS || '.'
const DOC = process.env.SMOKE_DOC
// SMOKE_VIDEO: record the walk as a demo, slowed down so a viewer can follow it
const VIDEO = process.env.SMOKE_VIDEO

const problems = []
const steps = []
const browser = await chromium.launch(VIDEO ? { slowMo: 350 } : {})
const viewport = { width: 1360, height: 900 }
const context = await browser.newContext({ viewport, ...(VIDEO ? { recordVideo: { dir: VIDEO, size: viewport } } : {}) })
const page = await context.newPage()
page.on('pageerror', (e) => problems.push(`page error: ${e.message}`))
page.on('console', (m) => {
  // 401s are the app asking for a session before sign-in; it handles them
  if (m.type() === 'error' && !/favicon|React DevTools|status of 401/.test(m.text())) problems.push(`console: ${m.text()}`)
})
page.on('response', (r) => {
  if (r.url().includes('/api/') && r.status() >= 500) problems.push(`API ${r.status()} ${r.url()}`)
})

async function step(name, fn) {
  const started = Date.now()
  try {
    await fn()
    steps.push({ name, ok: true, ms: Date.now() - started })
  } catch (e) {
    steps.push({ name, ok: false, error: String(e.message || e).split('\n')[0] })
    await page.screenshot({ path: path.join(SHOTS, `failed-${name}.png`), fullPage: true }).catch(() => {})
    throw e
  }
  await page.screenshot({ path: path.join(SHOTS, `${steps.length}-${name}.png`), fullPage: true })
}

let failed = false
try {
  await step('sign-in', async () => {
    await page.goto(BASE)
    await page.getByLabel('Email').fill(EMAIL)
    await page.getByLabel('Password').fill(PASSWORD)
    await page.locator('form button.g-btn-ink').click()
    await page.getByRole('link', { name: 'Knowledge bases' }).first().waitFor({ timeout: 15000 })
    await page.getByText('Smoke Tester').first().waitFor({ timeout: 15000 })
  })

  await step('create-knowledge-base', async () => {
    await page.goto(`${BASE}/library`)
    await page.getByRole('button', { name: 'New knowledge base' }).first().click()
    await page.locator('#kb-name').fill('Smoke depot notes')
    await page.getByRole('button', { name: /^create$/i }).click()
    await page.waitForURL(/\/kb\/kb_[^/]+$/, { timeout: 15000 })
  })

  await step('upload-and-ingest', async () => {
    await page.locator('input[type="file"]').setInputFiles(DOC)
    await page.getByText(path.basename(DOC)).first().waitFor({ timeout: 15000 })
    await page.getByText('Ready', { exact: true }).first().waitFor({ timeout: 90000 })
  })

  await step('ask-with-citation', async () => {
    const kbUrl = page.url()
    await page.goto(`${kbUrl}/ask`)
    await page.getByLabel('Question').fill('When does Kestrel Yard open?')
    await page.getByRole('button', { name: /^ask$/i }).click()
    await page.getByText(/06:00/).first().waitFor({ timeout: 30000 })
    await page.waitForURL(/\/ask\/[^/]+$/, { timeout: 15000 })
  })

  await step('open-source', async () => {
    await page.getByRole('button', { name: /source|passage|depot-notes|\[1\]|^1$/i }).first().click()
    await page.getByText(/Kestrel Yard opens at 06:00/).first().waitFor({ timeout: 10000 })
  })

  for (const [name, route, text] of [
    ['history', '/history', /Kestrel Yard/],
    ['workspaces', '/workspaces', /workspace/i],
    ['account', '/account', /password/i],
    ['admin-audit', '/admin/audit', /document\.upload|audit/i],
  ]) {
    await step(name, async () => {
      await page.goto(`${BASE}${route}`)
      await page.getByText(text).first().waitFor({ timeout: 15000 })
    })
  }
} catch {
  failed = true
}
const video = page.video()
await context.close() // writes the video
if (video) {
  await video.saveAs(path.join(VIDEO, 'gloss-demo.webm'))
  await video.delete()
}
await browser.close()
console.log(JSON.stringify({ steps, problems }, null, 2))
process.exit(failed || problems.length ? 1 : 0)
