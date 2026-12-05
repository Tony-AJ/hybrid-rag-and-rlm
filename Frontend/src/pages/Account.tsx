// Your account: who you are here, your password, and the access keys your scripts use.

import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Copy } from 'lucide-react'
import { del, get, post, setKey, type ApiKey, type Page } from '../lib/api'
import { useSession } from '../lib/session'
import { ago, ROLE_COPY } from '../lib/format'
import { Confirm, Empty, Field, PageHead, Problem, useToast } from '../components/ui'

function Password() {
  const { me } = useSession()
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const toast = useToast()
  const change = useMutation({
    mutationFn: () =>
      post<{ changed: boolean; sessions_ended: number; token?: string }>('/v1/auth/password', { current_password: current, new_password: next }),
    onSuccess: (out) => {
      // the server ended every session, this one included, and sent a new token for this browser
      if (out.token) setKey(out.token)
      setCurrent('')
      setNext('')
      toast(out.sessions_ended > 1 ? `Password changed. You were signed out on ${out.sessions_ended - 1} other device(s).` : 'Password changed')
    },
  })
  if (!me?.user?.email) return <p className="text-sm text-graphite">This account signs in with access keys only. An admin can give it an email and password.</p>
  function submit(e: FormEvent) {
    e.preventDefault()
    if (current && next.length >= 10) change.mutate()
  }
  return (
    <form onSubmit={submit} className="grid max-w-md gap-4">
      <input type="email" autoComplete="username" value={me.user.email} readOnly hidden />
      <Field label="Current password" htmlFor="pw-current">
        <input
          id="pw-current"
          className="g-input"
          type="password"
          autoComplete="current-password"
          value={current}
          onChange={(e) => setCurrent(e.target.value)}
        />
      </Field>
      <Field label="New password" htmlFor="pw-new" hint="At least 10 characters, without your name or email address. Other devices are signed out.">
        <input id="pw-new" className="g-input" type="password" autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} />
      </Field>
      {change.error ? <Problem error={change.error} compact /> : null}
      <div>
        <button className="g-btn-ink" disabled={!current || next.length < 10 || change.isPending}>
          {change.isPending ? 'Changing…' : 'Change password'}
        </button>
      </div>
    </form>
  )
}

function OwnKeys() {
  const [name, setName] = useState('')
  const [made, setMade] = useState<ApiKey | null>(null)
  const [copied, setCopied] = useState(false)
  const [revoking, setRevoking] = useState<ApiKey | null>(null)
  const client = useQueryClient()
  const toast = useToast()
  const { data, error, refetch } = useQuery({ queryKey: ['own-keys'], queryFn: () => get<Page<'api_keys', ApiKey>>('/v1/auth/api-keys', { limit: 200 }) })
  const create = useMutation({
    mutationFn: () => post<ApiKey>('/v1/auth/api-keys', { name: name.trim() }),
    onSuccess: (k) => {
      setMade(k)
      setCopied(false)
      setName('')
      client.invalidateQueries({ queryKey: ['own-keys'] })
    },
  })
  const revoke = useMutation({
    mutationFn: (k: ApiKey) => del(`/v1/auth/api-keys/${k.id}`),
    onSuccess: (_, k) => {
      toast(`Revoked ${k.name}`)
      setRevoking(null)
      client.invalidateQueries({ queryKey: ['own-keys'] })
    },
  })
  const live = (data?.api_keys || []).filter((k) => !k.revoked_at)
  return (
    <div>
      <form
        className="mb-4 flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault()
          if (name.trim()) create.mutate()
        }}
      >
        <div className="min-w-[14rem] flex-1">
          <label className="g-label" htmlFor="own-key">
            New access key
          </label>
          <input
            id="own-key"
            className="g-input"
            placeholder="What it is for, such as “weekly report script”"
            maxLength={100}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <button className="g-btn-ink" disabled={!name.trim() || create.isPending}>
          Create key
        </button>
      </form>
      {create.error ? <Problem error={create.error} compact /> : null}
      {made?.key && (
        <div className="mb-5 rounded-md border border-viridian/40 bg-viridian-wash px-4 py-3 text-sm">
          <p className="mb-2 text-ink">Copy the key for {made.name} now. It is shown only once.</p>
          <div className="flex items-center gap-2 rounded border border-rule bg-sheet px-3 py-2">
            <code className="min-w-0 flex-1 break-all">{made.key}</code>
            <button
              className="g-btn-quiet p-1.5"
              aria-label="Copy key"
              onClick={async () => {
                await navigator.clipboard.writeText(made.key!)
                setCopied(true)
              }}
            >
              {copied ? <Check size={15} /> : <Copy size={15} />}
            </button>
          </div>
          <p className="mt-2 text-xs text-graphite">
            Send it as <code>Authorization: Bearer …</code>. It acts as you, with your workspaces and role.
          </p>
        </div>
      )}
      {error ? <Problem error={error} onRetry={refetch} compact /> : null}
      {data && live.length === 0 && !made && (
        <Empty title="No access keys">Keys let scripts use this server as you. Sign-in in the browser does not need one.</Empty>
      )}
      {live.length > 0 && (
        <ul className="divide-y divide-rule rounded-lg border border-rule bg-sheet text-sm">
          {live.map((k) => (
            <li key={k.id} className="flex flex-wrap items-baseline justify-between gap-3 px-4 py-2.5">
              <span>
                <span className="font-medium">{k.name}</span> <code className="ml-1 text-xs text-graphite">{k.prefix}…</code>
              </span>
              <span className="flex items-baseline gap-4 text-graphite">
                <span>{k.last_used_at ? `used ${ago(k.last_used_at)}` : 'never used'}</span>
                <button className="text-madder hover:underline" onClick={() => setRevoking(k)}>
                  Revoke
                </button>
              </span>
            </li>
          ))}
        </ul>
      )}
      <Confirm
        open={!!revoking}
        onClose={() => {
          setRevoking(null)
          revoke.reset()
        }}
        title={`Revoke ${revoking?.name}?`}
        action="Revoke key"
        busy={revoke.isPending}
        error={revoke.error}
        onConfirm={() => revoking && revoke.mutate(revoking)}
      >
        Anything using this key is refused from now on. This cannot be undone.
      </Confirm>
    </div>
  )
}

export default function Account() {
  const { me } = useSession()
  const user = me?.user
  if (!user)
    return (
      <div className="mx-auto max-w-3xl px-6 py-10 lg:px-12">
        <PageHead
          title="Account"
          lead="You are connected as the bootstrap admin, which has no account. Create a named admin account under People, then sign in with it."
        />
      </div>
    )
  return (
    <div className="mx-auto max-w-3xl px-6 py-10 lg:px-12">
      <PageHead title={user.name} lead={user.email || 'Access keys only'} />
      <dl className="mb-10 grid grid-cols-[9rem_1fr] gap-y-2 text-sm">
        <dt className="text-graphite">Role on this server</dt>
        <dd>{user.role === 'admin' ? 'Admin: everything, in every workspace' : 'Member: the workspaces below'}</dd>
        <dt className="text-graphite">Workspaces</dt>
        <dd className="space-y-0.5">
          {me.workspaces.map((w) => (
            <span key={w.id} className="block">
              {w.personal_of ? 'Personal' : w.name} <span className="text-graphite">({ROLE_COPY[w.role].label.toLowerCase()})</span>
            </span>
          ))}
        </dd>
        <dt className="text-graphite">Signed in with</dt>
        <dd>
          {me.kind === 'session' ? 'Email and password' : 'An access key'}
          {user.last_login_at && <span className="text-graphite">, last sign-in {ago(user.last_login_at)}</span>}
        </dd>
        <dt className="text-graphite">Member since</dt>
        <dd>{ago(user.created_at)}</dd>
      </dl>

      <section className="mb-10">
        <h2 className="mb-4 font-read text-xl font-semibold">Password</h2>
        <Password />
      </section>

      <section>
        <h2 className="mb-1 font-read text-xl font-semibold">Access keys</h2>
        <p className="mb-4 text-sm text-graphite">For scripts and other programs. A key can do what you can do; revoke it when it is no longer needed.</p>
        <OwnKeys />
      </section>
    </div>
  )
}
