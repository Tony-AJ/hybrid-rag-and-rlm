// Access keys: who may use this server, and with which role.

import { useState, type FormEvent } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Copy } from 'lucide-react'
import { del, get, post, type ApiKey, type Page } from '../../lib/api'
import { useSession } from '../../lib/session'
import { ago } from '../../lib/format'
import { Confirm, Dialog, Empty, Field, Loading, PageHead, Problem, Stamp, useToast } from '../../components/ui'

function NewKey({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [name, setName] = useState('')
  const [role, setRole] = useState<'user' | 'admin'>('user')
  const [copied, setCopied] = useState(false)
  const client = useQueryClient()
  const create = useMutation({
    mutationFn: () => post<ApiKey>('/v1/admin/api-keys', { name: name.trim(), role }),
    onSuccess: () => client.invalidateQueries({ queryKey: ['keys'] }),
  })
  function close() {
    setName('')
    setRole('user')
    setCopied(false)
    create.reset()
    onClose()
  }
  function submit(e: FormEvent) {
    e.preventDefault()
    if (name.trim()) create.mutate()
  }
  const made = create.data
  return (
    <Dialog
      open={open}
      onClose={close}
      title={made ? 'Key created' : 'New access key'}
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
            <button className="g-btn-ink" form="new-key" disabled={!name.trim() || create.isPending}>
              Create key
            </button>
          </>
        )
      }
    >
      {made ? (
        <div className="text-ink">
          <p className="mb-3 text-graphite">Copy it now. It is shown only once; the server keeps only a fingerprint of it.</p>
          <div className="flex items-center gap-2 rounded-md border border-rule bg-paper px-3 py-2">
            <code className="min-w-0 flex-1 break-all text-sm">{made.key}</code>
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
          <p className="mt-3 text-xs text-graphite">
            Give it to {made.name}. They paste it on the Connect page, or send it as <code>Authorization: Bearer …</code>.
          </p>
        </div>
      ) : (
        <form id="new-key" onSubmit={submit} className="space-y-4 text-ink">
          <Field label="Who it is for" htmlFor="key-name" hint="A person or a service, such as “analyst” or “nightly report”.">
            <input id="key-name" className="g-input" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Role" htmlFor="key-role" hint="Members ask questions and manage documents. Admins also review reports and manage keys.">
            <select id="key-role" className="g-input" value={role} onChange={(e) => setRole(e.target.value as 'user' | 'admin')}>
              <option value="user">Member</option>
              <option value="admin">Admin</option>
            </select>
          </Field>
          {create.error ? <Problem error={create.error} compact /> : null}
        </form>
      )}
    </Dialog>
  )
}

export default function Keys() {
  const { me } = useSession()
  const [creating, setCreating] = useState(false)
  const [revoking, setRevoking] = useState<ApiKey | null>(null)
  const client = useQueryClient()
  const toast = useToast()
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['keys'],
    queryFn: () => get<Page<'api_keys', ApiKey>>('/v1/admin/api-keys', { limit: 500 }),
  })
  const revoke = useMutation({
    mutationFn: (k: ApiKey) => del(`/v1/admin/api-keys/${k.id}`),
    onSuccess: (_, k) => {
      toast(`Revoked the key for ${k.name}`)
      setRevoking(null)
      client.invalidateQueries({ queryKey: ['keys'] })
    },
  })

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="Access keys"
        lead="Each person or service gets its own key, so it can be revoked on its own."
        actions={
          <button className="g-btn-ink" onClick={() => setCreating(true)}>
            New key
          </button>
        }
      />
      {!me?.server.auth_enabled && (
        <p className="mb-6 rounded-md bg-ochre-wash px-4 py-3 text-sm">This server runs with open access (AUTH_ENABLED is off), so keys are not checked yet.</p>
      )}
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && data.api_keys.length === 0 && <Empty title="No keys yet">The server's ADMIN_API_KEY works until you create keys for people.</Empty>}
      {data && data.api_keys.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-graphite">
                <th className="px-4 py-2.5 font-medium">For</th>
                <th className="px-4 py-2.5 font-medium">Role</th>
                <th className="px-4 py-2.5 font-medium">Starts with</th>
                <th className="px-4 py-2.5 font-medium">Last used</th>
                <th className="px-4 py-2.5 font-medium">Created</th>
                <th />
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {data.api_keys.map((k) => (
                <tr key={k.id} className={k.revoked_at ? 'text-graphite' : ''}>
                  <td className="px-4 py-2.5 font-medium">{k.name}</td>
                  <td className="px-4 py-2.5">{k.role === 'admin' ? 'Admin' : 'Member'}</td>
                  <td className="px-4 py-2.5">
                    <code className="text-xs">{k.prefix}…</code>
                  </td>
                  <td className="px-4 py-2.5">{k.last_used_at ? ago(k.last_used_at) : 'Never'}</td>
                  <td className="px-4 py-2.5">{ago(k.created_at)}</td>
                  <td className="px-4 py-2.5 text-right">
                    {k.revoked_at ? (
                      <Stamp label="Revoked" tone="neutral" title={`Revoked ${ago(k.revoked_at)}`} />
                    ) : (
                      <button className="text-sm text-madder hover:underline" onClick={() => setRevoking(k)}>
                        Revoke
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <NewKey open={creating} onClose={() => setCreating(false)} />
      <Confirm
        open={!!revoking}
        onClose={() => {
          setRevoking(null)
          revoke.reset()
        }}
        title={`Revoke the key for ${revoking?.name}?`}
        action="Revoke key"
        busy={revoke.isPending}
        error={revoke.error}
        onConfirm={() => revoking && revoke.mutate(revoking)}
      >
        Requests with this key are refused from now on. Their conversations stay. This cannot be undone; create a new key instead.
      </Confirm>
    </div>
  )
}
