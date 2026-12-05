// One knowledge base: its documents (upload, reading status, passages) and its answer settings.

import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { FileText, MoreHorizontal, Upload } from 'lucide-react'
import { ApiError, del, get, patch, request, upload, type Chunk, type DocumentRow, type KBSettings, type KnowledgeBase } from '../lib/api'
import { keys, useDocs, useKb } from '../lib/queries'
import { useSession } from '../lib/session'
import { ago, bytes, count, DOC_STATUS_COPY, humanise, ROLE_COPY, sentence } from '../lib/format'
import { Confirm, Dialog, Dot, Drawer, Empty, Field, Loading, PageHead, Problem, Tabs, useToast } from '../components/ui'

const EXTENSIONS = ['.pdf', '.docx', '.md', '.markdown', '.txt']

// ------------------------------------------------------------------ upload

interface Sending {
  id: string
  name: string
  progress: number
  error?: string
  done?: 'added' | 'duplicate'
}

function DropZone({ kbId }: { kbId: string }) {
  const { me } = useSession()
  const maxMb = me?.server.max_upload_mb ?? 25
  const [over, setOver] = useState(false)
  const [sending, setSending] = useState<Sending[]>([])
  const input = useRef<HTMLInputElement>(null)
  const client = useQueryClient()

  const set = (id: string, patch: Partial<Sending>) => setSending((s) => s.map((x) => (x.id === id ? { ...x, ...patch } : x)))

  const send = useCallback(
    (files: FileList | File[]) => {
      for (const file of Array.from(files)) {
        const id = `${file.name}-${Date.now()}-${Math.random()}`
        const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase()
        const entry: Sending = { id, name: file.name, progress: 0 }
        if (!EXTENSIONS.includes(ext)) entry.error = 'Not a supported type. Use PDF, Word (.docx), Markdown or plain text.'
        else if (file.size > maxMb * 1024 * 1024) entry.error = `Larger than the ${maxMb} MB limit.`
        else if (file.size === 0) entry.error = 'The file is empty.'
        setSending((s) => [entry, ...s].slice(0, 12))
        if (entry.error) continue
        upload(file, kbId, (p) => set(id, { progress: p }))
          .then((res) => {
            set(id, { progress: 1, done: res.duplicate ? 'duplicate' : 'added' })
            client.invalidateQueries({ queryKey: keys.docs(kbId) })
            client.invalidateQueries({ queryKey: keys.kbs })
            setTimeout(() => setSending((s) => s.filter((x) => x.id !== id || x.error)), res.duplicate ? 6000 : 2500)
          })
          .catch((e: ApiError) => set(id, { error: sentence(e.message) }))
      }
    },
    [kbId, maxMb, client],
  )

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setOver(false)
    if (e.dataTransfer.files.length) send(e.dataTransfer.files)
  }

  return (
    <div className="mb-8">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={clsx(
          'flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors',
          over ? 'border-viridian bg-viridian-wash/50' : 'border-rule bg-sheet/60',
        )}
      >
        <Upload size={20} className="text-graphite" />
        <p className="text-sm">
          Drop files here or{' '}
          <button className="font-medium text-viridian-deep underline underline-offset-2" onClick={() => input.current?.click()}>
            choose files
          </button>
        </p>
        <p className="g-hint">PDF, Word, Markdown or plain text, up to {maxMb} MB each. Reading starts as soon as a file arrives.</p>
        <input
          ref={input}
          type="file"
          multiple
          accept={EXTENSIONS.join(',')}
          className="sr-only"
          onChange={(e) => {
            if (e.target.files) send(e.target.files)
            e.target.value = ''
          }}
        />
      </div>
      {sending.length > 0 && (
        <ul className="mt-3 space-y-1.5" aria-live="polite">
          {sending.map((s) => (
            <li key={s.id} className="flex items-center gap-3 text-sm">
              <span className="w-56 truncate">{s.name}</span>
              {s.error ? (
                <>
                  <span className="flex-1 text-madder">{s.error}</span>
                  <button className="text-xs text-graphite hover:text-ink" onClick={() => setSending((x) => x.filter((y) => y.id !== s.id))}>
                    Dismiss
                  </button>
                </>
              ) : s.done === 'duplicate' ? (
                <span className="flex-1 text-ochre">Already in this knowledge base, so it was not added again.</span>
              ) : s.done ? (
                <span className="flex-1 text-viridian-deep">Added</span>
              ) : (
                <span className="relative h-1 flex-1 overflow-hidden rounded bg-rule">
                  <span className="absolute inset-y-0 left-0 bg-ink transition-[width]" style={{ width: `${Math.round(s.progress * 100)}%` }} />
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

// ------------------------------------------------------------------ one document

interface DocDetail extends DocumentRow {
  stale: string[]
  jobs: { id: string; kind: string; status: string; error?: string; created_at: string }[]
}

function DocumentDrawer({ id, onClose }: { id: string | null; onClose: () => void }) {
  const doc = useQuery({ queryKey: ['doc', id], queryFn: () => get<DocDetail>(`/v1/documents/${id}`), enabled: !!id })
  const chunks = useQuery({
    queryKey: ['chunks', id],
    queryFn: () => get<{ count: number; chunks: Chunk[] }>(`/v1/documents/${id}/chunks`),
    enabled: !!id && doc.data?.status === 'completed',
  })
  const history = useQuery({
    queryKey: ['doc-history', id],
    queryFn: () => get<{ events: { at: string; event: string; detail?: string | null }[] }>(`/v1/documents/${id}/history`),
    enabled: !!id,
  })
  const d = doc.data
  return (
    <Drawer open={!!id} onClose={onClose} title={d ? d.title || d.filename : 'Document'} wide>
      {doc.isLoading && <Loading />}
      {doc.error ? <Problem error={doc.error} /> : null}
      {d && (
        <div className="space-y-8">
          <dl className="grid grid-cols-[8rem_1fr] gap-y-1.5 text-sm">
            <dt className="text-graphite">File</dt>
            <dd className="break-all">{d.filename}</dd>
            <dt className="text-graphite">Status</dt>
            <dd>{DOC_STATUS_COPY[d.status] || d.status}</dd>
            <dt className="text-graphite">Size</dt>
            <dd>{bytes(d.size_bytes)}</dd>
            {d.page_count ? (
              <>
                <dt className="text-graphite">Pages</dt>
                <dd>{d.page_count}</dd>
              </>
            ) : null}
            <dt className="text-graphite">Passages</dt>
            <dd>{d.chunk_count}</dd>
            <dt className="text-graphite">Added</dt>
            <dd>{new Date(d.created_at).toLocaleString()}</dd>
          </dl>
          {d.error && <Problem error={{ message: d.error }} />}
          {d.stale?.length > 0 && (
            <p className="rounded-md bg-ochre-wash px-3 py-2 text-sm text-ink">
              Read with an older {d.stale.map((s) => humanise(s.replace(/_version$/, '')).toLowerCase()).join(', ')}. Read it again to use the current one.
            </p>
          )}

          {history.data && history.data.events.length > 0 && (
            <section>
              <h3 className="mb-2 font-read text-lg font-semibold">What happened</h3>
              <ol className="space-y-1 border-l border-rule pl-4 text-sm">
                {history.data.events.map((e, i) => (
                  <li key={i} className="text-graphite">
                    <span className="text-ink">{humanise(e.event.replace(/^step:/, ''))}</span>
                    {e.detail ? `, ${e.detail}` : ''} <span className="text-xs">{ago(e.at)}</span>
                  </li>
                ))}
              </ol>
            </section>
          )}

          {d.status === 'completed' && (
            <section>
              <h3 className="mb-3 font-read text-lg font-semibold">Passages</h3>
              {chunks.isLoading && <Loading />}
              {chunks.error ? <Problem error={chunks.error} compact /> : null}
              <ol className="space-y-5">
                {chunks.data?.chunks.map((c) => (
                  <li key={c.id} className="border-l-2 border-rule pl-4">
                    <p className="mb-1 text-xs text-graphite">
                      Passage {c.ordinal + 1}
                      {c.page != null && `, page ${c.page}`}
                      {c.section && `, ${c.section}`}
                    </p>
                    <p className="whitespace-pre-wrap font-read text-[15px] leading-7">{c.text}</p>
                    {c.relations && c.relations.some((r) => r.relation !== 'co_mentioned') && (
                      <ul className="mt-2 flex flex-wrap gap-1.5" aria-label="Links stated in this passage">
                        {c.relations
                          .filter((r) => r.relation !== 'co_mentioned')
                          .map((r, i) => (
                            <li
                              key={i}
                              title={r.verification === 'supported' ? 'Stated in this passage' : 'Extracted, not confirmed by the text'}
                              className={clsx(
                                'rounded-[3px] border px-1.5 py-px text-xs',
                                r.verification === 'supported' ? 'border-viridian/40 text-viridian-deep' : 'border-rule text-graphite',
                              )}
                            >
                              {r.subject} <span className="text-graphite">{humanise(r.relation).toLowerCase()}</span> {r.object}
                            </li>
                          ))}
                      </ul>
                    )}
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>
      )}
    </Drawer>
  )
}

// ------------------------------------------------------------------ document list

function DocMenu({ doc, onOpen, onDelete, canEdit }: { doc: DocumentRow; onOpen: () => void; onDelete: () => void; canEdit: boolean }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const client = useQueryClient()
  const toast = useToast()
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false)
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])
  const run = useMutation({
    mutationFn: (action: 'retry' | 'reingest') =>
      action === 'retry' ? request('POST', `/v1/documents/${doc.id}/retry`, {}) : request('POST', `/v1/documents/${doc.id}/reingest`, {}, { force: true }),
    onSuccess: (_, action) => {
      toast(action === 'retry' ? `Reading ${doc.filename} again` : `Re-reading ${doc.filename}`)
      client.invalidateQueries({ queryKey: keys.docs(doc.kb_id) })
    },
    onError: (e: ApiError) => toast(e.message, 'error'),
  })
  const busy = doc.status === 'pending' || doc.status === 'processing'
  return (
    <div ref={ref} className="relative">
      <button className="g-btn-quiet p-1.5" aria-label={`Actions for ${doc.filename}`} aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <MoreHorizontal size={16} />
      </button>
      {open && (
        <div className="absolute right-0 z-20 mt-1 w-48 rounded-md border border-rule bg-sheet py-1 text-sm shadow-lift" onClick={() => setOpen(false)}>
          <button className="block w-full px-3 py-1.5 text-left hover:bg-paper" onClick={onOpen}>
            Open
          </button>
          {canEdit && doc.status === 'failed' && (
            <button className="block w-full px-3 py-1.5 text-left hover:bg-paper" onClick={() => run.mutate('retry')}>
              Try again
            </button>
          )}
          {canEdit && doc.status === 'completed' && (
            <button className="block w-full px-3 py-1.5 text-left hover:bg-paper" onClick={() => run.mutate('reingest')}>
              Read again
            </button>
          )}
          {canEdit && (
            <button
              className="block w-full px-3 py-1.5 text-left text-madder hover:bg-madder-wash disabled:opacity-50"
              disabled={doc.status === 'processing'}
              onClick={onDelete}
            >
              Remove
            </button>
          )}
          {canEdit && busy && <p className="px-3 pb-1 pt-1 text-xs text-graphite">Removing is possible once reading finishes.</p>}
        </div>
      )}
    </div>
  )
}

function StatusCell({ doc }: { doc: DocumentRow }) {
  const tone = doc.status === 'completed' ? 'fact' : doc.status === 'failed' ? 'blocked' : 'busy'
  return (
    <span className="flex items-center gap-2">
      <Dot tone={tone} />
      <span className={clsx(doc.status === 'failed' && 'text-madder')}>{DOC_STATUS_COPY[doc.status] || doc.status}</span>
    </span>
  )
}

function Documents({ kbId, canEdit }: { kbId: string; canEdit: boolean }) {
  const { data, isLoading, error, refetch } = useDocs(kbId)
  const [openId, setOpenId] = useState<string | null>(null)
  const [removing, setRemoving] = useState<DocumentRow | null>(null)
  const [filter, setFilter] = useState('')
  const client = useQueryClient()
  const toast = useToast()
  const remove = useMutation({
    mutationFn: (d: DocumentRow) => del(`/v1/documents/${d.id}`),
    onSuccess: (_, d) => {
      toast(`Removed ${d.filename}`)
      setRemoving(null)
      client.invalidateQueries({ queryKey: keys.docs(kbId) })
      client.invalidateQueries({ queryKey: keys.kbs })
    },
  })
  const docs = (data?.documents || []).filter((d) => !filter || (d.title || d.filename).toLowerCase().includes(filter.toLowerCase()))
  const paged = (data?.documents || []).some((d) => d.page_count)
  const failed = data?.documents.filter((d) => d.status === 'failed').length || 0
  const reading = data?.documents.filter((d) => d.status === 'pending' || d.status === 'processing').length || 0
  // when reading finishes, the knowledge base counts (passages, links) have changed
  const wasReading = useRef(reading)
  useEffect(() => {
    if (wasReading.current > reading) client.invalidateQueries({ queryKey: keys.kbs })
    wasReading.current = reading
  }, [reading, client])

  return (
    <>
      {canEdit ? (
        <DropZone kbId={kbId} />
      ) : (
        <p className="mb-6 rounded-md border border-rule bg-sheet px-4 py-3 text-sm text-graphite">
          You can read these documents and ask about them. Adding or removing documents needs the editor role in this workspace.
        </p>
      )}
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && data.documents.length === 0 && (
        <Empty title="No documents yet">Drop files above. Each is split into passages, indexed, and its named things and links extracted.</Empty>
      )}
      {data && data.documents.length > 0 && (
        <>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-graphite">
              {count(data.total, 'document')}
              {reading > 0 && `, ${reading} being read`}
              {failed > 0 && <span className="text-madder">, {failed} failed</span>}
            </p>
            {data.documents.length > 6 && (
              <input
                className="g-input w-56 py-1.5 text-sm"
                placeholder="Filter by name"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                aria-label="Filter documents"
              />
            )}
          </div>
          <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-rule text-left text-xs text-graphite">
                  <th className="px-4 py-2.5 font-medium">Document</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  {paged && <th className="hidden px-4 py-2.5 text-right font-medium md:table-cell">Pages</th>}
                  <th className="hidden px-4 py-2.5 text-right font-medium md:table-cell">Passages</th>
                  <th className="hidden px-4 py-2.5 text-right font-medium sm:table-cell">Size</th>
                  <th className="hidden px-4 py-2.5 font-medium lg:table-cell">Added</th>
                  <th className="w-10" />
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {docs.map((d) => (
                  <tr key={d.id} className="group hover:bg-paper/60">
                    <td className="max-w-xs px-4 py-2.5">
                      <button className="flex min-w-0 max-w-full items-start gap-2 text-left hover:text-viridian-deep" onClick={() => setOpenId(d.id)}>
                        <FileText size={15} className="mt-0.5 shrink-0 text-graphite" />
                        <span className="min-w-0">
                          <span className="block truncate font-medium">{d.title || d.filename}</span>
                          {d.title && d.title !== d.filename && <span className="block truncate text-xs text-graphite">{d.filename}</span>}
                        </span>
                      </button>
                      {d.error && (
                        <p className="truncate pl-6 text-xs text-madder" title={d.error}>
                          {d.error}
                        </p>
                      )}
                    </td>
                    <td className="px-4 py-2.5">
                      <StatusCell doc={d} />
                    </td>
                    {paged && <td className="hidden px-4 py-2.5 text-right tabular-nums md:table-cell">{d.page_count ?? ''}</td>}
                    <td className="hidden px-4 py-2.5 text-right tabular-nums md:table-cell">{d.status === 'completed' ? d.chunk_count : ''}</td>
                    <td className="hidden px-4 py-2.5 text-right tabular-nums text-graphite sm:table-cell">{bytes(d.size_bytes)}</td>
                    <td className="hidden px-4 py-2.5 text-graphite lg:table-cell">{ago(d.created_at)}</td>
                    <td className="px-2">
                      <DocMenu doc={d} canEdit={canEdit} onOpen={() => setOpenId(d.id)} onDelete={() => setRemoving(d)} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <DocumentDrawer id={openId} onClose={() => setOpenId(null)} />
      <Confirm
        open={!!removing}
        onClose={() => {
          setRemoving(null)
          remove.reset()
        }}
        title="Remove this document?"
        action="Remove document"
        busy={remove.isPending}
        error={remove.error}
        onConfirm={() => removing && remove.mutate(removing)}
      >
        <span className="font-medium text-ink">{removing?.filename}</span> and its passages leave the knowledge base. Links between things that only this
        document stated go too. Past answers keep their text.
      </Confirm>
    </>
  )
}

// ------------------------------------------------------------------ settings

type Tri = '' | 'on' | 'off'
const tri = (v?: boolean): Tri => (v === undefined || v === null ? '' : v ? 'on' : 'off')
const untri = (v: Tri) => (v === '' ? undefined : v === 'on')

function TriSelect({ id, value, onChange }: { id: string; value: Tri; onChange: (v: Tri) => void }) {
  return (
    <select id={id} className="g-input" value={value} onChange={(e) => onChange(e.target.value as Tri)}>
      <option value="">Server default</option>
      <option value="on">On</option>
      <option value="off">Off</option>
    </select>
  )
}

function NumberField({
  id,
  label,
  hint,
  value,
  onChange,
  min,
  max,
  step = 1,
}: {
  id: string
  label: string
  hint: string
  value: string
  onChange: (v: string) => void
  min: number
  max: number
  step?: number
}) {
  return (
    <Field label={label} htmlFor={id} hint={hint}>
      <input
        id={id}
        className="g-input"
        type="number"
        inputMode="decimal"
        min={min}
        max={max}
        step={step}
        placeholder="Server default"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </Field>
  )
}

function Settings({ kb, canEdit }: { kb: KnowledgeBase; canEdit: boolean }) {
  const s = kb.settings || {}
  const str = (v?: number) => (v == null ? '' : String(v))
  const [form, setForm] = useState({
    top_k: str(s.top_k),
    min_confidence: str(s.min_confidence),
    max_steps: str(s.max_steps),
    max_retrievals: str(s.max_retrievals),
    verify: tri(s.verify),
    relation_verify: tri(s.relation_verify),
    verified_only: tri(s.verified_only),
  })
  const client = useQueryClient()
  const toast = useToast()
  const set = (k: keyof typeof form) => (v: string) => setForm((f) => ({ ...f, [k]: v }))
  const save = useMutation({
    mutationFn: () => {
      const num = (v: string) => (v.trim() === '' ? undefined : Number(v))
      const settings: KBSettings = {
        top_k: num(form.top_k),
        min_confidence: num(form.min_confidence),
        max_steps: num(form.max_steps),
        max_retrievals: num(form.max_retrievals),
        verify: untri(form.verify as Tri),
        relation_verify: untri(form.relation_verify as Tri),
        verified_only: untri(form.verified_only as Tri),
      }
      Object.keys(settings).forEach((k) => settings[k as keyof KBSettings] === undefined && delete settings[k as keyof KBSettings])
      return patch<KnowledgeBase>(`/v1/knowledge-bases/${kb.id}`, { settings })
    },
    onSuccess: () => {
      toast('Saved answer settings')
      client.invalidateQueries({ queryKey: keys.kbs })
    },
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    save.mutate()
  }
  return (
    <form onSubmit={submit} className="max-w-2xl space-y-8">
      <p className="text-sm text-graphite">
        Defaults for questions asked of {kb.name}. Leave a field empty to use the server's value. A question can still set its own.
      </p>
      <fieldset className="grid gap-5 sm:grid-cols-2" disabled={!canEdit}>
        <legend className="mb-3 font-read text-lg font-semibold">Searching</legend>
        <NumberField
          id="top_k"
          label="Passages per search"
          hint="1 to 20. More gives the model more to read."
          value={form.top_k}
          onChange={set('top_k')}
          min={1}
          max={20}
        />
        <NumberField
          id="max_retrievals"
          label="Searches per question"
          hint="1 to 10."
          value={form.max_retrievals}
          onChange={set('max_retrievals')}
          min={1}
          max={10}
        />
        <NumberField
          id="max_steps"
          label="Reasoning steps"
          hint="1 to 10. Each step may search again."
          value={form.max_steps}
          onChange={set('max_steps')}
          min={1}
          max={10}
        />
        <NumberField
          id="min_confidence"
          label="Lowest link confidence"
          hint="0 to 1. Graph links below it are ignored."
          value={form.min_confidence}
          onChange={set('min_confidence')}
          min={0}
          max={1}
          step={0.05}
        />
      </fieldset>
      <fieldset className="grid gap-5 sm:grid-cols-2" disabled={!canEdit}>
        <legend className="mb-3 font-read text-lg font-semibold">Checking</legend>
        <Field label="Check each sentence" htmlFor="verify" hint="Mark sentences no passage states, and remove unsupported answers.">
          <TriSelect id="verify" value={form.verify as Tri} onChange={set('verify')} />
        </Field>
        <Field label="Check stated links" htmlFor="relation_verify" hint="Confirm that links between things are written in a passage.">
          <TriSelect id="relation_verify" value={form.relation_verify as Tri} onChange={set('relation_verify')} />
        </Field>
        <Field label="Use only confirmed links" htmlFor="verified_only" hint="Follow only graph links a passage states.">
          <TriSelect id="verified_only" value={form.verified_only as Tri} onChange={set('verified_only')} />
        </Field>
      </fieldset>
      {save.error ? <Problem error={save.error} compact /> : null}
      {canEdit ? (
        <button className="g-btn-ink" disabled={save.isPending}>
          {save.isPending ? 'Saving…' : 'Save settings'}
        </button>
      ) : (
        <p className="text-sm text-graphite">Changing these needs the editor role in this workspace.</p>
      )}
    </form>
  )
}

// ------------------------------------------------------------------ page

function RenameDialog({ kb, open, onClose }: { kb: KnowledgeBase; open: boolean; onClose: () => void }) {
  const [name, setName] = useState(kb.name)
  const [description, setDescription] = useState(kb.description)
  const client = useQueryClient()
  const toast = useToast()
  const save = useMutation({
    mutationFn: () => patch(`/v1/knowledge-bases/${kb.id}`, { name: name.trim(), description: description.trim() }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: keys.kbs })
      toast('Saved')
      onClose()
    },
  })
  useEffect(() => {
    if (open) {
      setName(kb.name)
      setDescription(kb.description)
    }
  }, [open, kb])
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Name and description"
      footer={
        <>
          <button className="g-btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="g-btn-ink" form="rename-kb" disabled={!name.trim() || save.isPending}>
            Save
          </button>
        </>
      }
    >
      <form
        id="rename-kb"
        className="space-y-4 text-ink"
        onSubmit={(e) => {
          e.preventDefault()
          save.mutate()
        }}
      >
        <Field label="Name" htmlFor="rn-name">
          <input id="rn-name" className="g-input" maxLength={100} value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label="Description" htmlFor="rn-desc">
          <textarea id="rn-desc" className="g-input min-h-20" maxLength={1000} value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        {save.error ? <Problem error={save.error} compact /> : null}
      </form>
    </Dialog>
  )
}

function DeleteKb({ kb, open, onClose }: { kb: KnowledgeBase; open: boolean; onClose: () => void }) {
  const [typed, setTyped] = useState('')
  const client = useQueryClient()
  const toast = useToast()
  const navigate = useNavigate()
  const { setKbId } = useSession()
  const remove = useMutation({
    mutationFn: () => del(`/v1/knowledge-bases/${kb.id}`),
    onSuccess: () => {
      toast(`Deleted ${kb.name}`)
      setKbId(null)
      client.invalidateQueries({ queryKey: keys.kbs })
      client.invalidateQueries({ queryKey: ['conversations'] })
      navigate('/library')
    },
  })
  useEffect(() => {
    if (open) setTyped('')
  }, [open])
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={`Delete ${kb.name}?`}
      footer={
        <>
          <button className="g-btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="g-btn-danger" disabled={typed !== kb.name || remove.isPending} onClick={() => remove.mutate()}>
            {remove.isPending ? 'Deleting…' : 'Delete knowledge base'}
          </button>
        </>
      }
    >
      <p>
        This removes {count(kb.stats?.documents, 'document')}, their passages and links, and every conversation, answer and rating in this knowledge base. It
        cannot be undone.
      </p>
      <label className="g-label mt-4 text-ink" htmlFor="confirm-name">
        Type <span className="font-semibold">{kb.name}</span> to confirm
      </label>
      <input id="confirm-name" className="g-input" value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" />
      {remove.error ? (
        <div className="mt-3">
          <Problem error={remove.error} compact />
        </div>
      ) : null}
    </Dialog>
  )
}

export default function KnowledgeBasePage() {
  const { kbId = '' } = useParams()
  const { setKbId, kbId: current, can, me } = useSession()
  const { data: kb, isLoading, error, refetch } = useKb(kbId)
  const [tab, setTab] = useState<'documents' | 'settings'>('documents')
  const [renaming, setRenaming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  useEffect(() => {
    if (kbId && kbId !== current) setKbId(kbId)
  }, [kbId, current, setKbId])

  if (isLoading)
    return (
      <div className="px-12 py-10">
        <Loading />
      </div>
    )
  if (error || !kb)
    return (
      <div className="mx-auto max-w-2xl px-6 py-16">
        <Problem error={error || { message: 'Knowledge base not found' }} onRetry={refetch} />
        <Link to="/library" className="mt-4 inline-block text-sm text-viridian-deep underline">
          All knowledge bases
        </Link>
      </div>
    )
  const canEdit = can(kb, 'editor')
  const workspace = me?.workspaces.find((w) => w.id === kb.workspace_id)
  return (
    <div className="mx-auto max-w-6xl px-6 py-10 lg:px-12">
      <PageHead
        title={kb.name}
        lead={
          <>
            {kb.description && <span className="block">{kb.description}</span>}
            {workspace && (
              <span className="block text-sm">
                In{' '}
                <Link to={`/workspaces/${workspace.id}`} className="underline-offset-2 hover:underline">
                  {workspace.personal_of ? 'your personal workspace' : workspace.name}
                </Link>
                , where you are {ROLE_COPY[workspace.role].label.toLowerCase()}.
              </span>
            )}
            <span className="text-sm">
              {count(kb.stats?.documents, 'document')}, {count(kb.stats?.chunks, 'passage')}, {count(kb.stats?.entities, 'named thing')},{' '}
              {count(kb.stats?.relations, 'link')}.
            </span>
          </>
        }
        actions={
          <>
            <Link to={`/kb/${kb.id}/ask`} className="g-btn-ink">
              Ask {kb.name}
            </Link>
            {canEdit && (
              <button className="g-btn-line" onClick={() => setRenaming(true)}>
                Rename
              </button>
            )}
            {can(kb, 'owner') && (
              <button className="g-btn-danger" onClick={() => setDeleting(true)}>
                Delete
              </button>
            )}
          </>
        }
      />
      <Tabs
        value={tab}
        onChange={setTab}
        items={[
          { id: 'documents', label: 'Documents', count: kb.stats?.documents },
          { id: 'settings', label: 'Answer settings' },
        ]}
      />
      {tab === 'documents' ? <Documents kbId={kb.id} canEdit={canEdit} /> : <Settings key={kb.updated_at} kb={kb} canEdit={canEdit} />}
      <RenameDialog kb={kb} open={renaming} onClose={() => setRenaming(false)} />
      <DeleteKb kb={kb} open={deleting} onClose={() => setDeleting(false)} />
    </div>
  )
}
