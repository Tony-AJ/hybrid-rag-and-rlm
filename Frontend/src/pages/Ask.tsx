// Ask: conversations on the left, the thread in the middle, the composer at the foot.
// Questions stream: the progress trail grows while the answer is worked out.

import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { FileText, MoreHorizontal, PanelLeft, Plus, Square } from 'lucide-react'
import { ApiError, del, get, patch, stream, type Answer, type Conversation, type Message } from '../lib/api'
import { keys, useConversations, useDocs, useKb } from '../lib/queries'
import { useSession } from '../lib/session'
import { ago } from '../lib/format'
import { Confirm, Dialog, Empty, Loading, Problem, useToast } from '../components/ui'
import Turn, { type ProgressEvent, type TurnData } from '../components/answer/Turn'

interface Detail extends Conversation {
  messages: Message[]
  messages_total: number
}

function fromMessage(m: Message): TurnData {
  return {
    key: m.id,
    question: m.question,
    answer: { ...m.response, status: m.status, reason: m.reason, answer: m.answer } as Partial<Answer>,
    messageId: m.id,
    effective: m.effective_question,
    contextFrom: m.context_from,
    feedback: m.feedback,
  }
}

// ------------------------------------------------------------------ conversation list

function ConversationItem({ c, kbId, active }: { c: Conversation; kbId: string; active: boolean }) {
  const [menu, setMenu] = useState(false)
  const [renaming, setRenaming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [title, setTitle] = useState(c.title)
  const client = useQueryClient()
  const navigate = useNavigate()
  const toast = useToast()
  const rename = useMutation({
    mutationFn: () => patch(`/v1/conversations/${c.id}`, { title: title.trim() }),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['conversations'] })
      client.invalidateQueries({ queryKey: keys.conversation(c.id) })
      setRenaming(false)
    },
  })
  const remove = useMutation({
    mutationFn: () => del(`/v1/conversations/${c.id}`),
    onSuccess: () => {
      toast('Conversation deleted')
      setDeleting(false)
      client.invalidateQueries({ queryKey: ['conversations'] })
      client.invalidateQueries({ queryKey: ['history'] })
      if (active) navigate(`/kb/${kbId}/ask`)
    },
  })
  return (
    <li className="group relative">
      <Link
        to={`/kb/${kbId}/ask/${c.id}`}
        className={clsx(
          'block rounded-md py-2 pl-3 pr-8 text-sm',
          active ? 'bg-sheet font-medium text-ink shadow-[inset_2px_0_0_#1C2333]' : 'text-graphite hover:bg-sheet/70 hover:text-ink',
        )}
      >
        <span className="line-clamp-2">{c.title}</span>
        <span className="mt-0.5 block text-xs font-normal text-graphite">{ago(c.updated_at)}</span>
      </Link>
      <button
        className={clsx(
          'absolute right-1 top-1.5 rounded p-1 text-graphite hover:bg-rule/60 focus:opacity-100',
          menu ? 'opacity-100' : 'opacity-0 group-hover:opacity-100',
        )}
        aria-label={`Options for ${c.title}`}
        onClick={() => setMenu((m) => !m)}
        onBlur={() => setTimeout(() => setMenu(false), 150)}
      >
        <MoreHorizontal size={15} />
      </button>
      {menu && (
        <div className="absolute right-1 top-8 z-20 w-36 rounded-md border border-rule bg-sheet py-1 text-sm shadow-lift">
          <button className="block w-full px-3 py-1.5 text-left hover:bg-paper" onMouseDown={() => (setTitle(c.title), setRenaming(true))}>
            Rename
          </button>
          <button className="block w-full px-3 py-1.5 text-left text-madder hover:bg-madder-wash" onMouseDown={() => setDeleting(true)}>
            Delete
          </button>
        </div>
      )}
      <Dialog
        open={renaming}
        onClose={() => setRenaming(false)}
        title="Rename conversation"
        footer={
          <>
            <button className="g-btn-quiet" onClick={() => setRenaming(false)}>
              Cancel
            </button>
            <button className="g-btn-ink" disabled={!title.trim() || rename.isPending} onClick={() => rename.mutate()}>
              Save
            </button>
          </>
        }
      >
        <input
          className="g-input text-ink"
          maxLength={200}
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && title.trim() && rename.mutate()}
          aria-label="Title"
        />
        {rename.error ? <Problem error={rename.error} compact /> : null}
      </Dialog>
      <Confirm
        open={deleting}
        onClose={() => setDeleting(false)}
        title="Delete this conversation?"
        action="Delete conversation"
        busy={remove.isPending}
        error={remove.error}
        onConfirm={() => remove.mutate()}
      >
        Its questions, answers and your ratings are removed. Reports already sent stay with the admins until reviewed.
      </Confirm>
    </li>
  )
}

function Conversations({ kbId, activeId }: { kbId: string; activeId?: string }) {
  const { data, isLoading, error } = useConversations(kbId)
  return (
    <div className="flex h-full flex-col">
      <div className="px-3 pb-3 pt-5">
        <Link to={`/kb/${kbId}/ask`} className="g-btn-line w-full justify-center">
          <Plus size={15} /> New conversation
        </Link>
      </div>
      <div className="flex-1 overflow-y-auto px-2 pb-6">
        {isLoading && <Loading />}
        {error ? <Problem error={error} compact /> : null}
        {data && data.conversations.length === 0 && <p className="px-3 text-sm text-graphite">Your conversations will be listed here.</p>}
        <ul className="space-y-0.5">
          {data?.conversations.map((c) => (
            <ConversationItem key={c.id} c={c} kbId={kbId} active={c.id === activeId} />
          ))}
        </ul>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------ scope

function Scope({ kbId, value, onChange }: { kbId: string; value: string[]; onChange: (ids: string[]) => void }) {
  const { data } = useDocs(kbId)
  const [open, setOpen] = useState(false)
  const docs = (data?.documents || []).filter((d) => d.status === 'completed')
  const label =
    value.length === 0
      ? 'All documents'
      : value.length === 1
        ? docs.find((d) => d.id === value[0])?.title || docs.find((d) => d.id === value[0])?.filename || '1 document'
        : `${value.length} documents`
  return (
    <>
      <button type="button" className="g-btn-quiet px-2 py-1 text-xs text-graphite" onClick={() => setOpen(true)}>
        <FileText size={13} />
        <span className="max-w-[14rem] truncate">{label}</span>
      </button>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        title="Answer from"
        footer={
          <>
            <button className="g-btn-quiet" onClick={() => onChange([])}>
              All documents
            </button>
            <button className="g-btn-ink" onClick={() => setOpen(false)}>
              Done
            </button>
          </>
        }
      >
        <p className="mb-3">Choose documents to limit the answer to. With none chosen, every document is searched.</p>
        <ul className="max-h-72 space-y-1.5 overflow-y-auto">
          {docs.map((d) => (
            <li key={d.id}>
              <label className="flex cursor-pointer items-center gap-2.5 text-ink">
                <input
                  type="checkbox"
                  className="accent-ink"
                  checked={value.includes(d.id)}
                  onChange={(e) => onChange(e.target.checked ? [...value, d.id] : value.filter((x) => x !== d.id))}
                />
                <span className="truncate">{d.title || d.filename}</span>
              </label>
            </li>
          ))}
        </ul>
      </Dialog>
    </>
  )
}

// ------------------------------------------------------------------ page

const SUGGEST_HINT = 'Ask about something your documents describe. Follow-up questions can refer to the last thing you asked about.'

export default function Ask() {
  const { kbId = '', convId } = useParams()
  const { setKbId, kbId: current } = useSession()
  const { data: kb } = useKb(kbId)
  const navigate = useNavigate()
  const location = useLocation()
  const client = useQueryClient()
  const [question, setQuestion] = useState('')
  const [scope, setScope] = useState<string[]>([])
  const [pending, setPending] = useState<TurnData | null>(null)
  const [listOpen, setListOpen] = useState(false)
  const abort = useRef<AbortController | null>(null)
  const end = useRef<HTMLDivElement>(null)
  const box = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    if (kbId && kbId !== current) setKbId(kbId)
  }, [kbId, current, setKbId])

  const conv = useQuery({
    queryKey: keys.conversation(convId || ''),
    queryFn: () => get<Detail>(`/v1/conversations/${convId}`, { limit: 500 }),
    enabled: !!convId,
  })

  // a new conversation (no id) starts empty; a finished pending turn stays until the stored copy arrives
  useEffect(() => {
    if (!convId && !pending?.pending) setPending(null)
    setListOpen(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [convId])
  const stored = useMemo(() => (conv.data?.messages || []).map(fromMessage), [conv.data])
  useEffect(() => {
    if (pending?.messageId && stored.some((t) => t.key === pending.messageId)) setPending(null)
  }, [stored, pending])
  const turns = pending && !(pending.messageId && stored.some((t) => t.key === pending.messageId)) ? [...stored, pending] : stored

  const ask = useCallback(
    async (text: string) => {
      const q = text.trim()
      if (!q || pending?.pending) return
      const controller = new AbortController()
      abort.current = controller
      const turn: TurnData = { key: `pending-${Date.now()}`, question: q, events: [], pending: true }
      setPending(turn)
      setQuestion('')
      setTimeout(() => end.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }), 30)
      const update = (patch: Partial<TurnData>) => setPending((p) => (p ? { ...p, ...patch } : p))
      const events: ProgressEvent[] = []
      let finalConv = convId
      try {
        await stream(
          `/v1/kb/${kbId}/ask`,
          { question: q, conversation_id: convId || null, stream: true, document_ids: scope.length ? scope : null },
          (event, data) => {
            if (event === 'progress') {
              events.push(data)
              update({ events: [...events] })
            } else if (event === 'answer') {
              const a = data as Answer
              finalConv = a.conversation_id
              update({ answer: a, pending: false, fresh: true, messageId: a.message_id, effective: a.effective_question, contextFrom: a.context_from })
            } else if (event === 'error') {
              update({ pending: false, error: new ApiError(data.status || 500, data.code || 'error', data.message || 'The answer failed') })
            }
          },
          controller.signal,
        )
        setPending((p) =>
          p && p.pending ? { ...p, pending: false, error: new ApiError(0, 'interrupted', 'The connection closed before the answer arrived.') } : p,
        )
      } catch (e) {
        if ((e as Error).name === 'AbortError') update({ pending: false, error: { message: 'Stopped. Ask again when ready.' } })
        else update({ pending: false, error: e })
      } finally {
        abort.current = null
        client.invalidateQueries({ queryKey: ['conversations'] })
        client.invalidateQueries({ queryKey: ['history'] })
        if (finalConv) {
          client.invalidateQueries({ queryKey: keys.conversation(finalConv) })
          if (finalConv !== convId) navigate(`/kb/${kbId}/ask/${finalConv}`, { replace: true })
        }
      }
    },
    [kbId, convId, scope, pending, client, navigate],
  )

  // a question handed over from the overview page
  const handed = useRef(false)
  useEffect(() => {
    const q = (location.state as { question?: string } | null)?.question
    if (q && !handed.current) {
      handed.current = true
      navigate(location.pathname, { replace: true, state: null })
      ask(q)
    }
  }, [location, ask, navigate])

  function submit(e?: FormEvent) {
    e?.preventDefault()
    ask(question)
  }
  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      submit()
    }
  }
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 200) + 'px'
  }, [question])

  const busy = !!pending?.pending
  const noPassages = kb && (kb.stats?.chunks ?? 0) === 0

  return (
    <div className="flex h-[calc(100vh-3.5rem)] lg:h-screen">
      <aside
        className={clsx(
          'w-64 shrink-0 border-r border-rule bg-paper',
          listOpen ? 'fixed inset-y-0 left-0 z-30 pt-14 shadow-lift lg:static lg:pt-0 lg:shadow-none' : 'hidden xl:block',
        )}
      >
        <Conversations kbId={kbId} activeId={convId} />
      </aside>

      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center gap-3 border-b border-rule px-6 py-3 lg:px-10">
          <button className="g-btn-quiet p-1.5 xl:hidden" aria-label="Conversations" onClick={() => setListOpen((o) => !o)}>
            <PanelLeft size={17} />
          </button>
          <p className="min-w-0 truncate text-sm text-graphite">
            <Link to={`/kb/${kbId}`} className="hover:text-ink">
              {kb?.name || 'Knowledge base'}
            </Link>
            {conv.data && (
              <span className="text-ink">
                {' / '}
                {conv.data.title}
              </span>
            )}
          </p>
        </div>

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-[62rem] px-6 lg:px-10">
            {convId && conv.isLoading && <Loading />}
            {convId && conv.error ? (
              <div className="py-10">
                <Problem error={conv.error} />
              </div>
            ) : null}
            {turns.length === 0 && !conv.isLoading && (
              <div className="py-16">
                {noPassages ? (
                  <Empty
                    title={`${kb?.name} has no readable passages yet`}
                    action={
                      <Link to={`/kb/${kbId}`} className="g-btn-ink">
                        Add documents
                      </Link>
                    }
                  >
                    Questions are answered only from documents in this knowledge base.
                  </Empty>
                ) : (
                  <div className="max-w-measure">
                    <h1 className="font-read text-3xl font-semibold tracking-tight">Ask {kb?.name}</h1>
                    <p className="mt-3 text-graphite">{SUGGEST_HINT}</p>
                    <p className="mt-6 text-sm text-graphite">
                      In the answer, <span className="mark-fact text-ink">a solid line</span> means a cited passage states the sentence, and{' '}
                      <span className="mark-uncertain text-ink">a wavy line</span> means no passage does. Select a number to read its source.
                    </p>
                  </div>
                )}
              </div>
            )}
            {turns.map((t) => (
              <Turn key={t.key} turn={t} onRetry={t.error && t === pending ? () => ask(t.question) : undefined} />
            ))}
            <div ref={end} className="h-6" />
          </div>
        </div>

        <form onSubmit={submit} className="border-t border-rule bg-paper px-6 py-4 lg:px-10">
          <div className="mx-auto max-w-[62rem]">
            <div className="flex items-end gap-3 rounded-lg border border-rule bg-sheet px-4 py-3 focus-within:border-viridian focus-within:ring-2 focus-within:ring-viridian/15">
              <textarea
                ref={box}
                rows={1}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={onKey}
                maxLength={2000}
                disabled={!!noPassages}
                placeholder={convId ? 'Ask a follow-up' : 'Ask a question'}
                aria-label="Question"
                className="max-h-[200px] min-h-[28px] flex-1 resize-none bg-transparent font-read text-lg leading-7 text-ink placeholder:text-graphite/60 focus:outline-none"
              />
              {busy ? (
                <button type="button" className="g-btn-line shrink-0" onClick={() => abort.current?.abort()}>
                  <Square size={12} fill="currentColor" /> Stop
                </button>
              ) : (
                <button className="g-btn-ink shrink-0" disabled={!question.trim() || !!noPassages}>
                  Ask
                </button>
              )}
            </div>
            <div className="mt-1.5 flex items-center justify-between">
              <Scope kbId={kbId} value={scope} onChange={setScope} />
              <span className="hidden text-xs text-graphite sm:block">Enter to ask, Shift and Enter for a new line</span>
            </div>
          </div>
        </form>
      </section>
    </div>
  )
}
