// Knowledge bases: every collection the caller can read, under its workspace, and a new one.

import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { post, type KnowledgeBase } from '../lib/api'
import { keys, useKbs } from '../lib/queries'
import { useSession } from '../lib/session'
import { ago, count, ROLE_COPY } from '../lib/format'
import { Dialog, Empty, Field, Loading, PageHead, Problem, useToast } from '../components/ui'

export function NewKbDialog({ open, onClose, workspace }: { open: boolean; onClose: () => void; workspace?: string | null }) {
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const { setKbId, me } = useSession()
  // only workspaces where the caller may create (editor or owner)
  const places = (me?.workspaces || []).filter((w) => w.role !== 'viewer')
  const [workspaceId, setWorkspaceId] = useState('')
  const client = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const create = useMutation({
    mutationFn: () =>
      post<KnowledgeBase>('/v1/knowledge-bases', { name: name.trim(), description: description.trim(), workspace_id: workspaceId || undefined }),
    onSuccess: (kb) => {
      client.invalidateQueries({ queryKey: keys.kbs })
      setKbId(kb.id)
      toast(`Created ${kb.name}`)
      onClose()
      navigate(`/kb/${kb.id}`)
    },
  })
  useEffect(() => {
    if (open) {
      setName('')
      setDescription('')
      const wanted = places.find((w) => w.id === workspace) || places.find((w) => w.id === me?.default_workspace) || places[0]
      setWorkspaceId(wanted?.id || '')
      create.reset()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  function submit(e: FormEvent) {
    e.preventDefault()
    if (name.trim()) create.mutate()
  }
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="New knowledge base"
      footer={
        <>
          <button className="g-btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="g-btn-ink" form="new-kb" disabled={!name.trim() || create.isPending}>
            {create.isPending ? 'Creating…' : 'Create'}
          </button>
        </>
      }
    >
      <form id="new-kb" onSubmit={submit} className="space-y-4 text-ink">
        <Field label="Name" htmlFor="kb-name" hint="Shown in the menu. You can rename it later.">
          <input id="kb-name" className="g-input" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} placeholder="Product sheets" />
        </Field>
        {places.length > 1 && (
          <Field label="Workspace" htmlFor="kb-ws" hint="Everyone in the workspace can read it. You can share a workspace under Workspaces.">
            <select id="kb-ws" className="g-input" value={workspaceId} onChange={(e) => setWorkspaceId(e.target.value)}>
              {places.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.personal_of ? 'Personal (only you)' : w.name}
                </option>
              ))}
            </select>
          </Field>
        )}
        <Field label="Description" htmlFor="kb-desc" hint="Optional. What the documents are about.">
          <textarea id="kb-desc" className="g-input min-h-20" maxLength={1000} value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        {create.error ? <Problem error={create.error} compact /> : null}
      </form>
    </Dialog>
  )
}

export default function Library() {
  const { data, isLoading, error, refetch } = useKbs()
  const [params, setParams] = useSearchParams()
  const open = params.get('new') === '1'
  const { setKbId, me } = useSession()
  const setOpen = (v: boolean) =>
    setParams(v ? { new: '1', ...(params.get('workspace') ? { workspace: params.get('workspace')! } : {}) } : {}, { replace: true })
  const kbs = useMemo(() => data?.knowledge_bases || [], [data])
  const canCreate = (me?.workspaces || []).some((w) => w.role !== 'viewer')
  // one section per workspace, in the order of /v1/me (personal first)
  const sections = useMemo(() => {
    const spaces = me?.workspaces || []
    const out = spaces
      .map((w) => ({ id: w.id, title: w.personal_of ? 'Personal' : w.name, role: w.role, items: kbs.filter((k) => k.workspace_id === w.id) }))
      .filter((s) => s.items.length)
    const known = new Set(spaces.map((w) => w.id))
    const rest = kbs.filter((k) => !known.has(k.workspace_id))
    if (rest.length) out.push({ id: 'other', title: 'Other workspaces', role: 'owner' as const, items: rest })
    return out
  }, [kbs, me])

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="Knowledge bases"
        lead="Each one is a separate collection of documents. Questions are answered from one collection at a time."
        actions={
          canCreate ? (
            <button className="g-btn-ink" onClick={() => setOpen(true)}>
              New knowledge base
            </button>
          ) : null
        }
      />
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && !kbs.length && (
        <Empty
          title="No knowledge bases yet"
          action={
            canCreate ? (
              <button className="g-btn-ink" onClick={() => setOpen(true)}>
                New knowledge base
              </button>
            ) : null
          }
        >
          {canCreate ? 'Create one, then add documents to it.' : 'Ask a workspace owner to add you to a workspace.'}
        </Empty>
      )}
      {sections.map((section) => (
        <section key={section.id} className="mb-10">
          {sections.length > 1 && (
            <h2 className="mb-1 flex items-baseline justify-between gap-4 font-read text-lg font-semibold text-graphite">
              {section.id === 'other' ? (
                section.title
              ) : (
                <Link to={`/workspaces/${section.id}`} className="hover:text-ink hover:underline">
                  {section.title}
                </Link>
              )}
              <span className="font-ui text-xs font-normal">{section.id !== 'other' && ROLE_COPY[section.role].label}</span>
            </h2>
          )}
          <ul className="divide-y divide-rule border-y border-rule">
            {section.items.map((k) => (
              <li key={k.id} className="grid gap-x-8 gap-y-1 py-5 sm:grid-cols-[1fr_auto] sm:items-center">
                <div className="min-w-0">
                  <Link to={`/kb/${k.id}`} onClick={() => setKbId(k.id)} className="font-read text-xl font-semibold hover:text-viridian-deep">
                    {k.name}
                  </Link>
                  {k.description && <p className="mt-0.5 line-clamp-2 max-w-measure text-sm text-graphite">{k.description}</p>}
                  <p className="mt-1 text-xs text-graphite">
                    {count(k.stats?.documents, 'document')}, {count(k.stats?.chunks, 'passage')}, {count(k.stats?.relations, 'stated link')}. Changed{' '}
                    {ago(k.updated_at || k.created_at)}.
                  </p>
                </div>
                <div className="mt-2 flex gap-2 sm:mt-0">
                  <Link to={`/kb/${k.id}/ask`} onClick={() => setKbId(k.id)} className="g-btn-line">
                    Ask
                  </Link>
                  <Link to={`/kb/${k.id}`} onClick={() => setKbId(k.id)} className="g-btn-quiet">
                    Documents
                  </Link>
                </div>
              </li>
            ))}
          </ul>
        </section>
      ))}
      <NewKbDialog open={open} onClose={() => setOpen(false)} workspace={params.get('workspace')} />
    </div>
  )
}
