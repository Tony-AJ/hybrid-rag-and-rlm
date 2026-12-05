// Workspaces: who shares which knowledge bases. A workspace's members have one of three roles:
// viewers read and ask, editors also change documents and settings, owners also delete and manage people.

import { useState, type FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { del, get, patch, post, put, type KnowledgeBase, type Member, type Page, type Workspace, type WorkspaceDetail, type WorkspaceRole } from '../lib/api'
import { useSession } from '../lib/session'
import { ago, count, ROLE_COPY } from '../lib/format'
import { Confirm, Empty, Field, Loading, PageHead, Problem, Stamp, useToast } from '../components/ui'

function kindOf(w: Pick<Workspace, 'id' | 'personal_of'>): string | null {
  if (w.personal_of) return 'Personal'
  if (w.id === 'ws_shared') return 'Everyone from before accounts'
  return null
}

export function Workspaces() {
  const { me, refresh } = useSession()
  const [name, setName] = useState('')
  const navigate = useNavigate()
  const toast = useToast()
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['workspaces'],
    queryFn: () => get<{ workspaces: Workspace[] }>('/v1/workspaces'),
  })
  const create = useMutation({
    mutationFn: () => post<Workspace>('/v1/workspaces', { name: name.trim() }),
    onSuccess: (ws) => {
      toast(`Created ${ws.name}`)
      setName('')
      refresh()
      navigate(`/workspaces/${ws.id}`)
    },
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    if (name.trim()) create.mutate()
  }
  const mine = new Set((me?.workspaces || []).map((w) => w.id))

  return (
    <div className="mx-auto max-w-4xl px-6 py-10 lg:px-12">
      <PageHead
        title="Workspaces"
        lead="Knowledge bases live in workspaces. Everyone in a workspace can read its documents; their role decides what else they can do. Conversations always stay private."
      />
      <form onSubmit={submit} className="mb-8 flex flex-wrap items-end gap-3">
        <div className="min-w-[16rem] flex-1">
          <label className="g-label" htmlFor="ws-name">
            New workspace
          </label>
          <input
            id="ws-name"
            className="g-input"
            placeholder="For example: Rail operations"
            maxLength={100}
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
        </div>
        <button className="g-btn-ink" disabled={!name.trim() || create.isPending}>
          {create.isPending ? 'Creating…' : 'Create workspace'}
        </button>
      </form>
      {create.error ? (
        <div className="mb-6">
          <Problem error={create.error} compact />
        </div>
      ) : null}
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && data.workspaces.length === 0 && <Empty title="No workspaces yet">Create one to share knowledge bases with other people.</Empty>}
      {data && data.workspaces.length > 0 && (
        <ul className="divide-y divide-rule rounded-lg border border-rule bg-sheet">
          {data.workspaces.map((w) => (
            <li key={w.id}>
              <Link to={`/workspaces/${w.id}`} className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 px-5 py-4 hover:bg-paper/60">
                <span className="min-w-0">
                  <span className="block font-read text-lg font-semibold text-ink">{w.name}</span>
                  <span className="text-sm text-graphite">
                    {[kindOf(w), count(w.knowledge_bases, 'knowledge base'), count(w.members, 'person', 'people')].filter(Boolean).join(', ')}
                  </span>
                </span>
                <span className="text-sm text-graphite">{mine.has(w.id) ? ROLE_COPY[w.role].label : 'Admin access'}</span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function Rename({ ws }: { ws: WorkspaceDetail }) {
  const [name, setName] = useState(ws.name)
  const [editing, setEditing] = useState(false)
  const client = useQueryClient()
  const { refresh } = useSession()
  const save = useMutation({
    mutationFn: () => patch<Workspace>(`/v1/workspaces/${ws.id}`, { name: name.trim() }),
    onSuccess: () => {
      setEditing(false)
      refresh()
      client.invalidateQueries({ queryKey: ['workspaces'] })
    },
  })
  if (!editing)
    return (
      <button className="g-btn-quiet" onClick={() => setEditing(true)}>
        Rename
      </button>
    )
  return (
    <form
      className="flex flex-wrap items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (name.trim()) save.mutate()
      }}
    >
      <input className="g-input w-64" aria-label="Workspace name" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} autoFocus />
      <button className="g-btn-ink" disabled={!name.trim() || save.isPending}>
        Save
      </button>
      <button type="button" className="g-btn-quiet" onClick={() => setEditing(false)}>
        Cancel
      </button>
      {save.error ? <Problem error={save.error} compact /> : null}
    </form>
  )
}

function AddPerson({ ws }: { ws: WorkspaceDetail }) {
  const [email, setEmail] = useState('')
  const [role, setRole] = useState<WorkspaceRole>('viewer')
  const client = useQueryClient()
  const toast = useToast()
  const add = useMutation({
    mutationFn: () => put<WorkspaceDetail>(`/v1/workspaces/${ws.id}/members`, { email: email.trim(), role }),
    onSuccess: () => {
      toast(`Added ${email.trim()} as ${ROLE_COPY[role].label.toLowerCase()}`)
      setEmail('')
      client.invalidateQueries({ queryKey: ['workspace', ws.id] })
    },
  })
  return (
    <form
      className="mt-4 grid gap-3 sm:grid-cols-[1fr_10rem_auto] sm:items-end"
      onSubmit={(e) => {
        e.preventDefault()
        if (email.trim()) add.mutate()
      }}
    >
      <Field label="Add a person" htmlFor="member-email" hint="They need an account on this server; an admin creates accounts.">
        <input id="member-email" className="g-input" type="email" placeholder="name@example.com" value={email} onChange={(e) => setEmail(e.target.value)} />
      </Field>
      <Field label="Role" htmlFor="member-role">
        <select id="member-role" className="g-input" value={role} onChange={(e) => setRole(e.target.value as WorkspaceRole)}>
          {(['viewer', 'editor', 'owner'] as const)
            .filter((r) => !(ws.personal_of && r === 'owner'))
            .map((r) => (
              <option key={r} value={r}>
                {ROLE_COPY[r].label}
              </option>
            ))}
        </select>
      </Field>
      <button className="g-btn-ink sm:mb-[1.35rem]" disabled={!email.trim() || add.isPending}>
        {add.isPending ? 'Adding…' : 'Add'}
      </button>
      {add.error ? (
        <div className="sm:col-span-3">
          <Problem error={add.error} compact />
        </div>
      ) : null}
    </form>
  )
}

export function WorkspacePage() {
  const { wsId = '' } = useParams()
  const { me, refresh } = useSession()
  const [removing, setRemoving] = useState<Member | null>(null)
  const [deleting, setDeleting] = useState(false)
  const client = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const {
    data: ws,
    isLoading,
    error,
    refetch,
  } = useQuery({
    queryKey: ['workspace', wsId],
    queryFn: () => get<WorkspaceDetail>(`/v1/workspaces/${wsId}`),
    retry: false,
  })
  const kbs = useQuery({
    queryKey: ['kbs', 'workspace', wsId],
    queryFn: () => get<Page<'knowledge_bases', KnowledgeBase>>('/v1/knowledge-bases', { workspace_id: wsId, limit: 200 }),
    enabled: !!ws,
  })
  const setRole = useMutation({
    mutationFn: ({ member, role }: { member: Member; role: WorkspaceRole }) =>
      put<WorkspaceDetail>(`/v1/workspaces/${wsId}/members`, { user_id: member.user_id, role }),
    onSuccess: (_, v) => {
      toast(`${v.member.name} is now ${ROLE_COPY[v.role].label.toLowerCase()}`)
      client.invalidateQueries({ queryKey: ['workspace', wsId] })
      if (v.member.user_id === me?.user?.id) refresh()
    },
    onError: (e: Error) => toast(e.message, 'error'),
  })
  const remove = useMutation({
    mutationFn: (m: Member) => del(`/v1/workspaces/${wsId}/members/${m.user_id}`),
    onSuccess: (_, m) => {
      setRemoving(null)
      if (m.user_id === me?.user?.id) {
        toast(`You left ${ws?.name}`)
        refresh()
        navigate('/workspaces')
      } else {
        toast(`Removed ${m.name}`)
        client.invalidateQueries({ queryKey: ['workspace', wsId] })
      }
    },
  })
  const destroy = useMutation({
    mutationFn: () => del(`/v1/workspaces/${wsId}`),
    onSuccess: () => {
      toast(`Deleted ${ws?.name}`)
      refresh()
      client.invalidateQueries({ queryKey: ['workspaces'] })
      navigate('/workspaces')
    },
  })

  if (isLoading) return <Loading />
  if (error || !ws)
    return (
      <div className="mx-auto max-w-4xl px-6 py-10 lg:px-12">
        <Problem error={error} onRetry={refetch} />
      </div>
    )
  const owner = ws.role === 'owner'
  const owners = ws.member_list.filter((m) => m.role === 'owner').length
  const mineMember = ws.member_list.find((m) => m.user_id === me?.user?.id)
  const canLeave = !!mineMember && !(mineMember.role === 'owner' && owners === 1)
  const deletable = owner && !ws.personal_of && ws.id !== 'ws_shared'

  return (
    <div className="mx-auto max-w-4xl px-6 py-10 lg:px-12">
      <p className="mb-2 text-sm">
        <Link to="/workspaces" className="text-graphite hover:text-ink hover:underline">
          Workspaces
        </Link>
      </p>
      <PageHead
        title={ws.name}
        lead={[kindOf(ws), `Your role: ${ROLE_COPY[ws.role].label.toLowerCase()}. ${ROLE_COPY[ws.role].explain}`].filter(Boolean).join('. ')}
        actions={owner ? <Rename key={ws.name} ws={ws} /> : null}
      />

      <section className="mb-10">
        <h2 className="mb-3 font-read text-xl font-semibold">Knowledge bases</h2>
        {kbs.data && kbs.data.knowledge_bases.length === 0 && (
          <p className="text-sm text-graphite">
            None yet.{' '}
            {ws.role !== 'viewer' && (
              <Link className="text-viridian-deep hover:underline" to={`/library?new=1&workspace=${ws.id}`}>
                Create one here
              </Link>
            )}
          </p>
        )}
        {kbs.data && kbs.data.knowledge_bases.length > 0 && (
          <ul className="divide-y divide-rule rounded-lg border border-rule bg-sheet">
            {kbs.data.knowledge_bases.map((k) => (
              <li key={k.id} className="flex items-baseline justify-between gap-4 px-5 py-3">
                <Link to={`/kb/${k.id}`} className="font-medium text-ink hover:underline">
                  {k.name}
                </Link>
                <span className="text-sm text-graphite">{count(k.stats?.documents, 'document')}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="mb-10">
        <h2 className="mb-1 font-read text-xl font-semibold">People</h2>
        <p className="mb-4 text-sm text-graphite">Each person sees only their own conversations, even here.</p>
        <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-graphite">
                <th className="px-4 py-2.5 font-medium">Name</th>
                <th className="px-4 py-2.5 font-medium">Email</th>
                <th className="px-4 py-2.5 font-medium">Role</th>
                <th className="px-4 py-2.5 font-medium">Since</th>
                <th />
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {ws.member_list.map((m) => {
                const lastOwner = m.role === 'owner' && owners === 1
                return (
                  <tr key={m.user_id}>
                    <td className="px-4 py-2.5 font-medium">
                      {m.name}
                      {m.user_id === me?.user?.id && <span className="ml-1.5 font-normal text-graphite">(you)</span>}
                      {m.disabled_at && <Stamp label="Disabled" tone="neutral" />}
                    </td>
                    <td className="px-4 py-2.5 text-graphite">{m.email || 'Access key only'}</td>
                    <td className="px-4 py-2.5">
                      {owner && !lastOwner && !(ws.personal_of && m.user_id === ws.personal_of) ? (
                        <select
                          aria-label={`Role of ${m.name}`}
                          className="g-input py-1"
                          value={m.role}
                          disabled={setRole.isPending}
                          onChange={(e) => setRole.mutate({ member: m, role: e.target.value as WorkspaceRole })}
                        >
                          {(['viewer', 'editor', 'owner'] as const)
                            .filter((r) => !(ws.personal_of && r === 'owner'))
                            .map((r) => (
                              <option key={r} value={r}>
                                {ROLE_COPY[r].label}
                              </option>
                            ))}
                        </select>
                      ) : (
                        <span title={lastOwner ? 'A workspace keeps at least one owner.' : undefined}>{ROLE_COPY[m.role].label}</span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-graphite">{ago(m.created_at)}</td>
                    <td className="px-4 py-2.5 text-right">
                      {owner && m.user_id !== me?.user?.id && !lastOwner && (
                        <button className="text-sm text-madder hover:underline" onClick={() => setRemoving(m)}>
                          Remove
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {owner && <AddPerson ws={ws} />}
      </section>

      {(canLeave || deletable) && (
        <section className="flex flex-wrap gap-3 border-t border-rule pt-6">
          {canLeave && mineMember && !ws.personal_of && (
            <button className="g-btn-quiet" onClick={() => setRemoving(mineMember)}>
              Leave this workspace
            </button>
          )}
          {deletable && (
            <button className="g-btn-danger" onClick={() => setDeleting(true)}>
              Delete workspace
            </button>
          )}
        </section>
      )}

      <Confirm
        open={!!removing}
        onClose={() => {
          setRemoving(null)
          remove.reset()
        }}
        title={removing?.user_id === me?.user?.id ? `Leave ${ws.name}?` : `Remove ${removing?.name}?`}
        action={removing?.user_id === me?.user?.id ? 'Leave' : 'Remove'}
        busy={remove.isPending}
        error={remove.error}
        onConfirm={() => removing && remove.mutate(removing)}
      >
        {removing?.user_id === me?.user?.id
          ? 'You lose access to its knowledge bases at once, including your own conversations about them. An owner can add you back.'
          : 'They lose access at once, including to their own conversations here. Their account stays.'}
      </Confirm>
      <Confirm
        open={deleting}
        onClose={() => {
          setDeleting(false)
          destroy.reset()
        }}
        title={`Delete ${ws.name}?`}
        action="Delete workspace"
        busy={destroy.isPending}
        error={destroy.error}
        onConfirm={() => destroy.mutate()}
      >
        Only an empty workspace can be deleted. Delete its knowledge bases first. Members keep their accounts.
      </Confirm>
    </div>
  )
}
