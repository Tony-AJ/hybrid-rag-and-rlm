// People: the accounts on this server. Admins create them (sign-up is closed unless ALLOW_SIGNUP is on),
// change roles, reset passwords, disable and erase them.

import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Copy } from 'lucide-react'
import { del, get, patch, post, type Page, type User } from '../../lib/api'
import { useSession } from '../../lib/session'
import { ago } from '../../lib/format'
import { Confirm, Dialog, Field, Loading, PageHead, Problem, Stamp, Toggle, useToast } from '../../components/ui'

function CopyOnce({ label, value }: { label: string; value: string }) {
  const [copied, setCopied] = useState(false)
  return (
    <div className="flex items-center gap-2 rounded-md border border-rule bg-paper px-3 py-2">
      <code className="min-w-0 flex-1 break-all text-sm">{value}</code>
      <button
        className="g-btn-quiet p-1.5"
        aria-label={label}
        onClick={async () => {
          await navigator.clipboard.writeText(value)
          setCopied(true)
        }}
      >
        {copied ? <Check size={15} /> : <Copy size={15} />}
      </button>
    </div>
  )
}

function NewPerson({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [role, setRole] = useState<'user' | 'admin'>('user')
  const [password, setPassword] = useState('')
  const client = useQueryClient()
  const create = useMutation({
    mutationFn: () => post<User>('/v1/admin/users', { email: email.trim(), name: name.trim(), role, password: password || undefined }),
    onSuccess: () => client.invalidateQueries({ queryKey: ['users'] }),
  })
  function close() {
    setEmail('')
    setName('')
    setRole('user')
    setPassword('')
    create.reset()
    onClose()
  }
  function submit(e: FormEvent) {
    e.preventDefault()
    if (email.trim() && name.trim()) create.mutate()
  }
  const made = create.data
  return (
    <Dialog
      open={open}
      onClose={close}
      title={made ? `${made.name} can sign in` : 'Add a person'}
      footer={
        made ? (
          <button className="g-btn-ink" onClick={close}>
            Done
          </button>
        ) : (
          <>
            <button className="g-btn-quiet" onClick={close}>
              Cancel
            </button>
            <button className="g-btn-ink" form="new-person" disabled={!email.trim() || !name.trim() || create.isPending}>
              Add person
            </button>
          </>
        )
      }
    >
      {made ? (
        <div className="space-y-3 text-ink">
          <p className="text-graphite">
            They sign in as <span className="text-ink">{made.email}</span>. They have a personal workspace; add them to shared ones under Workspaces.
          </p>
          {made.password && (
            <>
              <p className="text-graphite">Their first password, shown only once. Ask them to change it under Account.</p>
              <CopyOnce label="Copy password" value={made.password} />
            </>
          )}
        </div>
      ) : (
        <form id="new-person" onSubmit={submit} className="space-y-4 text-ink">
          <Field label="Name" htmlFor="p-name">
            <input id="p-name" className="g-input" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Email" htmlFor="p-email">
            <input id="p-email" className="g-input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} />
          </Field>
          <Field label="Role on this server" htmlFor="p-role" hint="Members reach the workspaces they are added to. Admins reach everything.">
            <select id="p-role" className="g-input" value={role} onChange={(e) => setRole(e.target.value as 'user' | 'admin')}>
              <option value="user">Member</option>
              <option value="admin">Admin</option>
            </select>
          </Field>
          <Field label="First password" htmlFor="p-pw" hint="Leave empty to generate one.">
            <input id="p-pw" className="g-input" type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} />
          </Field>
          {create.error ? <Problem error={create.error} compact /> : null}
        </form>
      )}
    </Dialog>
  )
}

function ResetPassword({ user, onClose }: { user: User | null; onClose: () => void }) {
  const [password, setPassword] = useState('')
  const toast = useToast()
  const reset = useMutation({
    mutationFn: () => patch<User>(`/v1/admin/users/${user!.id}`, { password }),
    onSuccess: () => {
      toast(`New password set for ${user!.name}. Their sessions ended.`)
      close()
    },
  })
  function close() {
    setPassword('')
    reset.reset()
    onClose()
  }
  return (
    <Dialog
      open={!!user}
      onClose={close}
      title={`New password for ${user?.name}`}
      footer={
        <>
          <button className="g-btn-quiet" onClick={close}>
            Cancel
          </button>
          <button className="g-btn-ink" form="reset-pw" disabled={password.length < 10 || reset.isPending}>
            Set password
          </button>
        </>
      }
    >
      <form
        id="reset-pw"
        className="space-y-3 text-ink"
        onSubmit={(e) => {
          e.preventDefault()
          if (password.length >= 10) reset.mutate()
        }}
      >
        <Field
          label="New password"
          htmlFor="reset-pw-input"
          hint="At least 10 characters. This also lifts a lock after failed sign-ins and signs them out everywhere."
        >
          <input
            id="reset-pw-input"
            className="g-input"
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </Field>
        {reset.error ? <Problem error={reset.error} compact /> : null}
      </form>
    </Dialog>
  )
}

export default function Users() {
  const { me } = useSession()
  const [adding, setAdding] = useState(false)
  const [resetting, setResetting] = useState<User | null>(null)
  const [erasing, setErasing] = useState<User | null>(null)
  const [withData, setWithData] = useState(false)
  const client = useQueryClient()
  const toast = useToast()
  const { data, isLoading, error, refetch } = useQuery({ queryKey: ['users'], queryFn: () => get<Page<'users', User>>('/v1/admin/users', { limit: 500 }) })
  const change = useMutation({
    mutationFn: ({ user, body }: { user: User; body: Record<string, unknown> }) => patch<User>(`/v1/admin/users/${user.id}`, body),
    onSuccess: (u) => {
      toast(`Updated ${u.name}`)
      client.invalidateQueries({ queryKey: ['users'] })
    },
    onError: (e: Error) => toast(e.message, 'error'),
  })
  const erase = useMutation({
    mutationFn: (u: User) => del<Record<string, number>>(`/v1/admin/users/${u.id}${withData ? '?delete_data=true' : ''}`),
    onSuccess: (_, u) => {
      toast(`Erased ${u.name}`)
      setErasing(null)
      setWithData(false)
      client.invalidateQueries({ queryKey: ['users'] })
    },
  })
  const people = (data?.users || []).filter((u) => u.email)
  const services = (data?.users || []).filter((u) => !u.email)

  function rows(list: User[]) {
    return list.map((u) => (
      <tr key={u.id} className={u.disabled_at ? 'text-graphite' : ''}>
        <td className="px-4 py-2.5 font-medium">
          {u.name}
          {u.id === me?.user?.id && <span className="ml-1.5 font-normal text-graphite">(you)</span>}
        </td>
        <td className="px-4 py-2.5 text-graphite">{u.email || 'Access keys only'}</td>
        <td className="px-4 py-2.5">
          <select
            aria-label={`Role of ${u.name}`}
            className="g-input py-1"
            value={u.role}
            disabled={change.isPending || u.id === me?.user?.id}
            onChange={(e) => change.mutate({ user: u, body: { role: e.target.value } })}
          >
            <option value="user">Member</option>
            <option value="admin">Admin</option>
          </select>
        </td>
        <td className="px-4 py-2.5">
          {u.disabled_at ? (
            <Stamp label="Disabled" tone="blocked" title={`Disabled ${ago(u.disabled_at)}`} />
          ) : u.last_login_at ? (
            ago(u.last_login_at)
          ) : (
            'Never'
          )}
        </td>
        <td className="whitespace-nowrap px-4 py-2.5 text-right">
          {u.id !== me?.user?.id && (
            <span className="inline-flex gap-4">
              {u.email && (
                <button className="text-sm text-graphite hover:text-ink hover:underline" onClick={() => setResetting(u)}>
                  New password
                </button>
              )}
              <button
                className="text-sm text-graphite hover:text-ink hover:underline"
                onClick={() => change.mutate({ user: u, body: { disabled: !u.disabled_at } })}
              >
                {u.disabled_at ? 'Enable' : 'Disable'}
              </button>
              <button className="text-sm text-madder hover:underline" onClick={() => setErasing(u)}>
                Erase
              </button>
            </span>
          )}
        </td>
      </tr>
    ))
  }

  function table(list: User[]) {
    return (
      <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-rule text-left text-xs text-graphite">
              <th className="px-4 py-2.5 font-medium">Name</th>
              <th className="px-4 py-2.5 font-medium">Email</th>
              <th className="px-4 py-2.5 font-medium">Role</th>
              <th className="px-4 py-2.5 font-medium">Last sign-in</th>
              <th />
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">{rows(list)}</tbody>
        </table>
      </div>
    )
  }

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="People"
        lead={
          me?.server.signup
            ? 'Anyone can create an account on this server (ALLOW_SIGNUP is on). You can still add people here.'
            : 'Accounts on this server. People cannot sign up on their own; add them here and give them their first password.'
        }
        actions={
          <button className="g-btn-ink" onClick={() => setAdding(true)}>
            Add a person
          </button>
        }
      />
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && people.length === 0 && (
        <p className="mb-6 text-sm text-graphite">No one signs in with a password yet. Add the first person, then sign in as them.</p>
      )}
      {people.length > 0 && table(people)}
      {services.length > 0 && (
        <section className="mt-10">
          <h2 className="mb-1 font-read text-xl font-semibold">Key-only accounts</h2>
          <p className="mb-4 text-sm text-graphite">Made for access keys created without a person, including keys from before accounts existed.</p>
          {table(services)}
        </section>
      )}
      <NewPerson open={adding} onClose={() => setAdding(false)} />
      <ResetPassword user={resetting} onClose={() => setResetting(null)} />
      <Confirm
        open={!!erasing}
        onClose={() => {
          setErasing(null)
          setWithData(false)
          erase.reset()
        }}
        title={`Erase ${erasing?.name}?`}
        action="Erase for good"
        busy={erase.isPending}
        error={erase.error}
        onConfirm={() => erasing && erase.mutate(erasing)}
      >
        <p className="mb-4">
          This removes their account, sessions, access keys, workspace memberships, conversations, ratings and reports. Knowledge bases in shared workspaces
          stay. It cannot be undone; to stop access for now, disable the account instead.
        </p>
        <Toggle
          id="erase-data"
          checked={withData}
          onChange={setWithData}
          label="Also delete their personal knowledge bases"
          hint="With every document, file and passage in them. Without this, a personal workspace that still has knowledge bases stops the erasure."
        />
      </Confirm>
    </div>
  )
}
