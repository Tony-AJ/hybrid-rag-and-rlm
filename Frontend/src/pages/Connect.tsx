// Sign in: email and password, or an access key for scripts and the bootstrap admin.
// Shown when the server checks credentials and none is stored. Sign-up appears only when the
// server allows it (GET /v1/auth/options). The specimen on the left teaches the two marks.

import { useEffect, useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { authOptions, type AuthOptions } from '../lib/api'
import { useSession } from '../lib/session'
import { Problem } from '../components/ui'
import { Wordmark } from '../components/Shell'

export function Specimen() {
  return (
    <figure className="relative grid grid-cols-[1fr_9.5rem] gap-x-6 font-read text-read">
      <p className="text-ink">
        <span className="mark-fact animate-ink">The TX-440 inverter is rated at 400 kilowatts.</span>
        <sup className="ml-0.5 font-ui text-xs text-viridian-deep">1</sup> <span className="mark-uncertain">It is the most efficient model in the range.</span>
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

type Mode = 'signin' | 'signup' | 'key'

const TITLES: Record<Mode, { title: string; lead: string; action: string; busy: string }> = {
  signin: { title: 'Sign in', lead: 'With the email address your admin set up for you.', action: 'Sign in', busy: 'Signing in…' },
  signup: { title: 'Create an account', lead: 'You get a private workspace for your own documents.', action: 'Create account', busy: 'Creating…' },
  key: { title: 'Use an access key', lead: 'For scripts, and for the first sign-in on a new server.', action: 'Connect', busy: 'Connecting…' },
}

export default function Connect() {
  const { connect, signIn, signUp, state } = useSession()
  const [mode, setMode] = useState<Mode>('signin')
  const [options, setOptions] = useState<AuthOptions | null>(null)
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')
  const [key, setKey] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const navigate = useNavigate()
  const reason = state.phase === 'locked' ? state.reason : undefined
  const copy = TITLES[mode]
  const min = options?.password_min ?? 10

  useEffect(() => {
    authOptions().then(setOptions)
  }, [])

  function choose(next: Mode) {
    setMode(next)
    setError(null)
  }

  const ready = mode === 'key' ? !!key.trim() : !!email.trim() && !!password && (mode === 'signin' || (!!name.trim() && password.length >= min))

  async function submit(e: FormEvent) {
    e.preventDefault()
    if (!ready) return
    setBusy(true)
    setError(null)
    try {
      if (mode === 'key') await connect(key)
      else if (mode === 'signin') await signIn(email, password)
      else await signUp(email, name, password)
      navigate('/', { replace: true })
    } catch (err) {
      setError(err)
      setPassword('')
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
          <h2 className="font-read text-2xl font-semibold">{copy.title}</h2>
          <p className="mt-1 text-sm text-graphite">{copy.lead}</p>
          <form onSubmit={submit} className="mt-6 space-y-4" noValidate>
            {mode === 'key' ? (
              <div>
                <label className="g-label" htmlFor="key">
                  Access key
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
                <p className="g-hint mt-1.5">Keys are made under Account. On a new server, use the ADMIN_API_KEY from its .env file.</p>
              </div>
            ) : (
              <>
                {mode === 'signup' && (
                  <div>
                    <label className="g-label" htmlFor="name">
                      Your name
                    </label>
                    <input id="name" className="g-input" autoComplete="name" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} autoFocus />
                  </div>
                )}
                <div>
                  <label className="g-label" htmlFor="email">
                    Email
                  </label>
                  <input
                    id="email"
                    className="g-input"
                    type="email"
                    autoComplete="username"
                    spellCheck={false}
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    autoFocus={mode === 'signin'}
                  />
                </div>
                <div>
                  <label className="g-label" htmlFor="password">
                    Password
                  </label>
                  <input
                    id="password"
                    className="g-input"
                    type="password"
                    autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                  {mode === 'signup' && (
                    <p className="g-hint mt-1.5">At least {min} characters. A few unrelated words are easy to remember and hard to guess.</p>
                  )}
                </div>
              </>
            )}
            {reason && !error && <Problem error={{ message: reason }} compact />}
            {error ? <Problem error={error} compact /> : null}
            <button className="g-btn-ink w-full justify-center py-2.5" disabled={busy || !ready}>
              {busy ? copy.busy : copy.action}
            </button>
          </form>
          <div className="mt-6 space-y-1.5 border-t border-rule pt-4 text-sm">
            {mode !== 'signin' && (
              <button className="block text-viridian-deep hover:underline" onClick={() => choose('signin')}>
                Sign in with email and password
              </button>
            )}
            {mode !== 'signup' && options?.signup && (
              <button className="block text-viridian-deep hover:underline" onClick={() => choose('signup')}>
                Create an account
              </button>
            )}
            {mode !== 'key' && (
              <button className="block text-graphite hover:text-ink hover:underline" onClick={() => choose('key')}>
                Use an access key instead
              </button>
            )}
          </div>
          <p className="mt-4 text-xs text-graphite">
            {mode === 'key' ? 'The key stays in this browser only.' : 'You stay signed in on this browser until you sign out or the session ends.'}
            {!options?.signup && mode !== 'key' && ' No account yet? Ask an admin to create one.'}
          </p>
        </section>
      </div>
    </div>
  )
}
