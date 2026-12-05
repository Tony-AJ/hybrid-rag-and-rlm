// Connect with an API key. Shown when the server has auth on and no valid key is stored.
// The specimen on the left teaches the two marks the whole app uses.

import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { useSession } from '../lib/session'
import { Problem } from '../components/ui'
import { Wordmark } from '../components/Shell'

export function Specimen() {
  return (
    <figure className="relative grid grid-cols-[1fr_9.5rem] gap-x-6 font-read text-read">
      <p className="text-ink">
        <span className="mark-fact animate-ink">The TX-440 inverter is rated at 400 kilowatts.</span>
        <sup className="ml-0.5 font-ui text-xs text-viridian-deep">1</sup>{' '}
        <span className="mark-uncertain">It is the most efficient model in the range.</span>
      </p>
      <div className="space-y-6 border-l border-rule pl-4 font-ui text-xs leading-5 text-graphite">
        <p>
          <span className="text-viridian-deep">1</span> sheet-a.md, page 2
        </p>
        <p className="text-ochre">No source states this.</p>
      </div>
      <figcaption className="col-span-2 mt-6 max-w-sm font-ui text-sm text-graphite">
        A solid line means a cited passage says it. A wavy line means nothing in your documents does.
      </figcaption>
    </figure>
  )
}

export default function Connect() {
  const { connect, state } = useSession()
  const [key, setKey] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const navigate = useNavigate()
  const reason = state.phase === 'locked' ? state.reason : undefined

  async function submit(e: FormEvent) {
    e.preventDefault()
    if (!key.trim()) return
    setBusy(true)
    setError(null)
    try {
      await connect(key)
      navigate('/', { replace: true })
    } catch (err) {
      setError(err)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="min-h-screen bg-paper">
      <div className="mx-auto grid min-h-screen max-w-5xl items-center gap-16 px-6 py-12 md:grid-cols-[1.1fr_1fr]">
        <section>
          <Wordmark className="mb-12" />
          <h1 className="max-w-md font-read text-4xl font-semibold tracking-tight text-ink">Answers that show where they come from.</h1>
          <p className="mt-4 max-w-md text-graphite">
            Ask questions about your own documents. Every sentence of an answer is checked against the passages it cites.
          </p>
          <div className="mt-10 hidden md:block">
            <Specimen />
          </div>
        </section>

        <section className="g-sheet p-8 shadow-lift">
          <h2 className="font-read text-2xl font-semibold">Connect</h2>
          <p className="mt-1 text-sm text-graphite">This server asks for an API key.</p>
          <form onSubmit={submit} className="mt-6 space-y-4">
            <div>
              <label className="g-label" htmlFor="key">
                API key
              </label>
              <input
                id="key"
                className="g-input font-ui"
                type="password"
                autoComplete="off"
                spellCheck={false}
                placeholder="hrr_…"
                value={key}
                onChange={(e) => setKey(e.target.value)}
                autoFocus
              />
              <p className="g-hint mt-1.5">
                An admin creates keys under Access keys. On a new server, use the ADMIN_API_KEY from its .env file.
              </p>
            </div>
            {reason && !error && <Problem error={{ message: reason }} compact />}
            {error ? <Problem error={error} compact /> : null}
            <button className="g-btn-ink w-full justify-center py-2.5" disabled={busy || !key.trim()}>
              {busy ? 'Connecting…' : 'Connect'}
            </button>
          </form>
          <p className="mt-6 text-xs text-graphite">The key stays in this browser only. Disconnect from the menu to remove it.</p>
        </section>
      </div>
    </div>
  )
}
