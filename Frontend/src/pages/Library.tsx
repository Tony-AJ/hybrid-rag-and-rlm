// Knowledge bases: every collection, and a new one.

import { useEffect, useState, type FormEvent } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { post, type KnowledgeBase } from '../lib/api'
import { keys, useKbs } from '../lib/queries'
import { useSession } from '../lib/session'
import { ago, count } from '../lib/format'
import { Dialog, Empty, Field, Loading, PageHead, Problem, useToast } from '../components/ui'

export function NewKbDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const client = useQueryClient()
  const navigate = useNavigate()
  const { setKbId } = useSession()
  const toast = useToast()
  const create = useMutation({
    mutationFn: () => post<KnowledgeBase>('/v1/knowledge-bases', { name: name.trim(), description: description.trim() }),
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
  const { setKbId } = useSession()
  const setOpen = (v: boolean) => setParams(v ? { new: '1' } : {}, { replace: true })
  const kbs = data?.knowledge_bases || []

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="Knowledge bases"
        lead="Each one is a separate collection of documents. Questions are answered from one collection at a time."
        actions={
          <button className="g-btn-ink" onClick={() => setOpen(true)}>
            New knowledge base
          </button>
        }
      />
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && !kbs.length && (
        <Empty
          title="No knowledge bases yet"
          action={
            <button className="g-btn-ink" onClick={() => setOpen(true)}>
              New knowledge base
            </button>
          }
        >
          Create one, then add documents to it.
        </Empty>
      )}
      {kbs.length > 0 && (
        <ul className="divide-y divide-rule border-y border-rule">
          {kbs.map((k) => (
            <li key={k.id} className="grid gap-x-8 gap-y-1 py-5 sm:grid-cols-[1fr_auto] sm:items-center">
              <div className="min-w-0">
                <Link to={`/kb/${k.id}`} onClick={() => setKbId(k.id)} className="font-read text-xl font-semibold hover:text-viridian-deep">
                  {k.name}
                </Link>
                {k.description && <p className="mt-0.5 line-clamp-2 max-w-measure text-sm text-graphite">{k.description}</p>}
                <p className="mt-1 text-xs text-graphite">
                  {count(k.stats?.documents, 'document')}, {count(k.stats?.chunks, 'passage')}, {count(k.stats?.relations, 'stated link')}. Changed {ago(k.updated_at || k.created_at)}.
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
      )}
      <NewKbDialog open={open} onClose={() => setOpen(false)} />
    </div>
  )
}
