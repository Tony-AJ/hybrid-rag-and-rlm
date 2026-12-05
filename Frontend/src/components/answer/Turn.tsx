// One question and its answer: the progress trail while it is worked out, then the marked
// answer with its status, sources and the reader's actions (copy, rate, report).

import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import clsx from 'clsx'
import { Check, Copy, Flag, ThumbsDown, ThumbsUp } from 'lucide-react'
import { ApiError, post, type Answer, type Feedback } from '../../lib/api'
import { count, ms, progressLabel, reasonText, STATUS_COPY } from '../../lib/format'
import { Dialog, Problem, Stamp, useToast } from '../ui'
import MarkedAnswer from './MarkedAnswer'
import { segment, sourceLabel } from '../../lib/marks'
import SourceDrawer from './SourceDrawer'

export interface ProgressEvent {
  event: string
  t_ms?: number
  [k: string]: unknown
}

export interface TurnData {
  key: string
  question: string
  answer?: Partial<Answer> & { latency_ms?: number }
  messageId?: string
  effective?: string
  contextFrom?: string | null
  events?: ProgressEvent[]
  error?: unknown
  pending?: boolean
  fresh?: boolean
  feedback?: Feedback[]
}

// ------------------------------------------------------------------ trail

const SHOWN = new Set(['request', 'search', 'search_blocked', 'fetch_failed', 'generation', 'loop_done', 'checks', 'citations', 'abstained', 'failed'])

export function Trail({ events, live }: { events: ProgressEvent[]; live: boolean }) {
  const shown = events.filter((e) => SHOWN.has(e.event))
  return (
    <ol className="relative ml-1 space-y-2 border-l border-rule pl-5 text-sm" aria-live="polite">
      {shown.map((e, i) => {
        const last = i === shown.length - 1
        return (
          <li key={i} className="relative animate-[step_220ms_ease-out_both]">
            <span
              aria-hidden
              className={clsx(
                'absolute -left-[23.5px] top-1.5 h-2 w-2 rounded-full border-2 border-paper',
                live && last ? 'animate-pulse bg-ochre' : e.event === 'failed' ? 'bg-madder' : 'bg-graphite/50',
              )}
            />
            <span className={clsx(live && last ? 'text-ink' : 'text-graphite')}>{progressLabel(e as never)}</span>
            {e.t_ms != null && <span className="ml-2 text-xs tabular-nums text-graphite/70">{ms(e.t_ms)}</span>}
          </li>
        )
      })}
      {live && shown.length === 0 && <li className="text-graphite">Starting</li>}
    </ol>
  )
}

function HowAnswered({ turn }: { turn: TurnData }) {
  const a = turn.answer!
  const parts: string[] = []
  const searches = a.usage?.retrieval_calls ?? a.loop?.steps
  if (searches != null) parts.push(count(searches, 'search', 'searches'))
  if (a.usage?.generation_calls != null) parts.push(count(a.usage.generation_calls, 'model call'))
  if (a.citations?.length) parts.push(count(a.citations.length, 'source'))
  if (a.latency_ms) parts.push(ms(a.latency_ms))
  return (
    <details className="group mt-6 text-sm text-graphite">
      <summary className="cursor-pointer list-none select-none hover:text-ink">
        <span className="underline decoration-rule underline-offset-4 group-open:decoration-graphite">How this was answered</span>
        {parts.length > 0 && <span className="ml-2 text-xs">{parts.join(', ')}</span>}
      </summary>
      <div className="mt-3 space-y-3 pl-1">
        {turn.events && turn.events.length > 0 && <Trail events={turn.events} live={false} />}
        {a.loop?.stop_reason && <p className="text-xs">Search ended: {reasonText(a.loop.stop_reason).replace(/\.$/, '').toLowerCase()}.</p>}
        {checkRows(a.checks).length > 0 && (
          <ul className="space-y-0.5 text-xs">
            {checkRows(a.checks).map(([name, verdict]) => (
              <li key={name}>
                {name}: <span className="text-ink">{verdict}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </details>
  )
}

const CHECK_NAMES: Record<string, string> = {
  gate: 'Sentence check',
  relver: 'Link check',
  ambiguity: 'Ambiguity check',
  conflict: 'Conflict check',
}
const VERDICTS: Record<string, string> = { pass: 'passed', keep: 'passed', abstain: 'stopped the answer', correct: 'corrected the answer', flag: 'flagged' }

/** The named checks and what each decided, in words. */
function checkRows(checks?: Record<string, unknown>): [string, string][] {
  if (!checks || checks.applied === false) return checks?.skipped ? [['Checks', String(checks.skipped)]] : []
  return Object.entries(CHECK_NAMES)
    .filter(([k]) => k in checks)
    .map(([k, label]) => {
      const v = checks[k] as Record<string, unknown> | string
      const d = typeof v === 'object' && v ? String(v.decision ?? v.status ?? 'ran') : String(v)
      return [label, VERDICTS[d] || d.replace(/_/g, ' ')]
    })
}

function claimsBySource(a: Partial<Answer>): Map<number, string[]> {
  const out = new Map<number, string[]>()
  for (const f of a.facts || []) for (const id of f.citations) out.set(id, [...(out.get(id) || []), f.text])
  return out
}

// ------------------------------------------------------------------ actions

function ReportDialog({ open, onClose, messageId, answer }: { open: boolean; onClose: () => void; messageId: string; answer: Partial<Answer> }) {
  const sentences = segment(answer.answer || '', answer.facts, answer.uncertain).filter((s) => s.kind)
  const [claim, setClaim] = useState<string>('')
  const [comment, setComment] = useState('')
  const toast = useToast()
  const send = useMutation({
    mutationFn: () => post<Feedback>(`/v1/messages/${messageId}/report`, { claim: claim || null, comment: comment.trim() }),
    onSuccess: () => {
      toast('Report sent to the review queue')
      onClose()
    },
  })
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title="Report an unsupported claim"
      footer={
        <>
          <button className="g-btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button className="g-btn-ink" disabled={send.isPending || (!claim && !comment.trim())} onClick={() => send.mutate()}>
            {send.isPending ? 'Sending…' : 'Send report'}
          </button>
        </>
      }
    >
      <p className="mb-4">Which sentence is not backed by its source? An admin reviews every report.</p>
      <fieldset className="max-h-56 space-y-2 overflow-y-auto pr-1">
        {sentences.map((s) => (
          <label key={s.mark} className="flex cursor-pointer gap-2.5 text-ink">
            <input type="radio" name="claim" className="mt-1 accent-ink" checked={claim === s.sentence!.text} onChange={() => setClaim(s.sentence!.text)} />
            <span className="font-read text-[15px] leading-6">{s.sentence!.text}</span>
          </label>
        ))}
        <label className="flex cursor-pointer gap-2.5 text-ink">
          <input type="radio" name="claim" className="mt-1 accent-ink" checked={claim === ''} onChange={() => setClaim('')} />
          <span>Something else, described below</span>
        </label>
      </fieldset>
      <label className="g-label mt-4 text-ink" htmlFor="report-comment">
        What is wrong
      </label>
      <textarea
        id="report-comment"
        className="g-input min-h-20"
        maxLength={2000}
        value={comment}
        onChange={(e) => setComment(e.target.value)}
        placeholder="For example: page 2 gives 400 kW, not 440 kW."
      />
      {send.error ? (
        <div className="mt-3">
          <Problem
            error={(send.error as ApiError).status === 409 ? { message: 'You already reported this answer. It is waiting for review.' } : send.error}
            compact
          />
        </div>
      ) : null}
    </Dialog>
  )
}

function Actions({ turn }: { turn: TurnData }) {
  const a = turn.answer!
  const initial = turn.feedback?.find((f) => f.kind === 'rating')?.rating || null
  const [rating, setRating] = useState<'up' | 'down' | null>(initial)
  const [copied, setCopied] = useState(false)
  const [reporting, setReporting] = useState(false)
  const toast = useToast()
  const rate = useMutation({
    mutationFn: (r: 'up' | 'down') => post<Feedback>(`/v1/messages/${turn.messageId}/feedback`, { rating: r }),
    onMutate: (r) => setRating(r),
    onError: (e: ApiError) => {
      setRating(initial)
      toast(e.message, 'error')
    },
  })

  async function copy() {
    const notes = (a.citations || []).map((c) => `[${c.id}] ${sourceLabel(c)}: "${c.quote}"`).join('\n')
    await navigator.clipboard.writeText(`${a.answer}${notes ? '\n\nSources\n' + notes : ''}`)
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  const btn = 'g-btn-quiet px-2 py-1.5 text-graphite'
  return (
    <div className="mt-5 flex flex-wrap items-center gap-1">
      <button className={btn} onClick={copy}>
        {copied ? <Check size={15} /> : <Copy size={15} />}
        {copied ? 'Copied' : 'Copy with sources'}
      </button>
      {turn.messageId && (
        <>
          <span className="mx-1 h-4 w-px bg-rule" aria-hidden />
          <button
            className={clsx(btn, rating === 'up' && 'bg-viridian-wash text-viridian-deep')}
            aria-pressed={rating === 'up'}
            aria-label="Helpful"
            onClick={() => rate.mutate('up')}
          >
            <ThumbsUp size={15} />
          </button>
          <button
            className={clsx(btn, rating === 'down' && 'bg-madder-wash text-madder')}
            aria-pressed={rating === 'down'}
            aria-label="Not helpful"
            onClick={() => rate.mutate('down')}
          >
            <ThumbsDown size={15} />
          </button>
          <button className={btn} onClick={() => setReporting(true)}>
            <Flag size={15} />
            Report a claim
          </button>
          <ReportDialog open={reporting} onClose={() => setReporting(false)} messageId={turn.messageId} answer={a} />
        </>
      )}
    </div>
  )
}

// ------------------------------------------------------------------ the turn

export default function Turn({ turn, onRetry }: { turn: TurnData; onRetry?: () => void }) {
  const [openCite, setOpenCite] = useState<number | null>(null)
  const a = turn.answer
  const status = a?.status
  const copy = status ? STATUS_COPY[status] : undefined
  const earlier =
    turn.contextFrom && turn.effective && turn.effective !== turn.question
      ? turn.effective
          .slice(turn.question.length)
          .replace(/^\s*\(Earlier question in this conversation:\s*/, '')
          .replace(/\)\s*$/, '')
      : null

  return (
    <article className="border-b border-rule py-10 last:border-b-0">
      <h2 className="max-w-measure font-read text-2xl font-semibold leading-snug tracking-tight text-ink">{turn.question}</h2>
      {earlier && <p className="mt-1.5 max-w-measure text-sm text-graphite">Read together with your earlier question: “{earlier}”</p>}

      {turn.pending && (
        <div className="mt-6">
          <Trail events={turn.events || []} live />
        </div>
      )}

      {turn.error ? (
        <div className="mt-6 max-w-measure">
          <Problem error={turn.error} onRetry={onRetry} />
        </div>
      ) : null}

      {a && (
        <div className="mt-6">
          {status && status !== 'answered' && (
            <div className={clsx('mb-5 max-w-measure border-l-2 py-1 pl-4', copy?.tone === 'blocked' ? 'border-madder' : 'border-ochre')}>
              <Stamp status={status} />
              <p className="mt-1.5 text-sm text-graphite">
                {copy?.explain} {a.reason && status !== 'conflict' && reasonText(a.reason)}
              </p>
            </div>
          )}
          <MarkedAnswer answer={a} fresh={turn.fresh} onOpenCitation={setOpenCite} />

          {a.multi_document && a.documents && a.documents.length > 1 && (
            <p className="mt-4 max-w-measure text-sm text-graphite">
              Drawn from {a.documents.length} documents: {a.documents.map((d) => d.title || d.filename).join('; ')}.
            </p>
          )}
          {status === 'corrected' && a.loop?.draft && (
            <details className="mt-4 max-w-measure text-sm">
              <summary className="cursor-pointer text-graphite hover:text-ink">What the first draft said</summary>
              <p className="mt-2 border-l-2 border-rule pl-4 font-read text-graphite line-through decoration-madder/50">{a.loop.draft}</p>
            </details>
          )}
          {a.warnings && a.warnings.length > 0 && (
            <ul className="mt-4 max-w-measure space-y-1 text-sm text-ochre">
              {a.warnings.map((w) => (
                <li key={w}>{w.charAt(0).toUpperCase() + w.slice(1)}.</li>
              ))}
            </ul>
          )}
          <Actions turn={turn} />
          <HowAnswered turn={turn} />
          <SourceDrawer citations={a.citations || []} claims={claimsBySource(a)} openId={openCite} onChange={setOpenCite} />
        </div>
      )}
    </article>
  )
}
