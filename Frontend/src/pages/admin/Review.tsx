// Review queue: reports that an answer says something its sources do not, and the ratings.

import { useState } from 'react'
import { Link } from 'react-router-dom'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { get, patch, type Citation, type Feedback } from '../../lib/api'
import { useSession } from '../../lib/session'
import { ago, count } from '../../lib/format'
import { sourceLabel } from '../../lib/marks'
import { Empty, Loading, PageHead, Problem, Stamp, Tabs, useToast } from '../../components/ui'

interface Item extends Feedback {
  kb_id: string
  conversation_id: string
  answer_status: string
  owner?: string
  reviewed_by?: string | null
}
interface Queue {
  total: number
  summary: { ratings: { up: number; down: number }; reports: { open: number; reviewed: number; dismissed: number } }
  feedback: Item[]
}

function ReportCard({ item }: { item: Item }) {
  const [note, setNote] = useState(item.review_note || '')
  const { me } = useSession()
  const client = useQueryClient()
  const toast = useToast()
  const decide = useMutation({
    mutationFn: (status: 'reviewed' | 'dismissed' | 'open') => patch(`/v1/admin/feedback/${item.id}`, { status, note: note.trim() || undefined }),
    onSuccess: (_, status) => {
      toast(status === 'open' ? 'Reopened' : status === 'reviewed' ? 'Marked as reviewed' : 'Dismissed')
      client.invalidateQueries({ queryKey: ['review'] })
    },
  })
  const claim = item.claim
  return (
    <article className="rounded-lg border border-rule bg-sheet p-6">
      <div className="mb-3 flex flex-wrap items-center gap-2 text-xs text-graphite">
        <Stamp
          label={item.status === 'open' ? 'Open' : item.status === 'reviewed' ? 'Reviewed' : 'Dismissed'}
          tone={item.status === 'open' ? 'uncertain' : 'neutral'}
        />
        <span>Reported {ago(item.created_at)}</span>
        {item.owner && <span>by {item.owner}</span>}
        <span>
          on an answer marked <Stamp status={item.answer_status} />
        </span>
      </div>
      <h3 className="font-read text-xl font-semibold">{item.question}</h3>
      <p className="mt-3 max-w-measure whitespace-pre-wrap font-read text-[16px] leading-7 text-ink">
        {claim && item.answer?.includes(claim) ? (
          <>
            {item.answer.slice(0, item.answer.indexOf(claim))}
            <span className="bg-madder-wash decoration-madder underline decoration-2 underline-offset-4">{claim}</span>
            {item.answer.slice(item.answer.indexOf(claim) + claim.length)}
          </>
        ) : (
          item.answer
        )}
      </p>
      {claim && !item.answer?.includes(claim) && <p className="mt-2 text-sm">Claim reported: “{claim}”</p>}
      {item.comment && <p className="mt-3 border-l-2 border-madder pl-3 text-sm text-ink">{item.comment}</p>}

      {item.citations && item.citations.length > 0 && (
        <details className="mt-4 text-sm">
          <summary className="cursor-pointer text-graphite hover:text-ink">The {count(item.citations.length, 'source')} it cited</summary>
          <ol className="mt-2 space-y-2">
            {(item.citations as Citation[]).map((c) => (
              <li key={c.id} className="border-l-2 border-viridian/40 pl-3">
                <p className="text-xs text-graphite">
                  {c.id} {sourceLabel(c)}
                </p>
                <p className="font-read text-[14.5px] leading-6">{c.quote}</p>
              </li>
            ))}
          </ol>
        </details>
      )}

      <div className="mt-5 flex flex-wrap items-end gap-3 border-t border-rule pt-4">
        <label className="min-w-[16rem] flex-1">
          <span className="g-label">Note</span>
          <input className="g-input py-1.5" value={note} onChange={(e) => setNote(e.target.value)} placeholder="What you found or changed" />
        </label>
        {item.status === 'open' ? (
          <>
            <button className="g-btn-ink" disabled={decide.isPending} onClick={() => decide.mutate('reviewed')}>
              Mark reviewed
            </button>
            <button className="g-btn-line" disabled={decide.isPending} onClick={() => decide.mutate('dismissed')}>
              Dismiss
            </button>
          </>
        ) : (
          <button className="g-btn-line" disabled={decide.isPending} onClick={() => decide.mutate('open')}>
            Reopen
          </button>
        )}
        {me?.server.debug_routes && item.trace_id && (
          <Link to={`/admin/traces?id=${item.trace_id}`} className="g-btn-quiet">
            Open trace
          </Link>
        )}
      </div>
      {decide.error ? <Problem error={decide.error} compact /> : null}
      {item.review_note && item.status !== 'open' && <p className="mt-2 text-xs text-graphite">Note: {item.review_note}</p>}
    </article>
  )
}

export default function Review() {
  const [tab, setTab] = useState<'open' | 'closed' | 'ratings'>('open')
  const params = tab === 'ratings' ? { kind: 'rating' } : { kind: 'unsupported', status: tab === 'open' ? 'open' : undefined }
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['review', tab],
    queryFn: () => get<Queue>('/v1/admin/feedback', { ...params, limit: 200 }),
    placeholderData: keepPreviousData,
  })
  const s = data?.summary
  const items = (data?.feedback || []).filter((f) => tab !== 'closed' || f.status !== 'open')

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="Review queue"
        lead="Readers report sentences their sources do not back. Check each against its sources, then mark it reviewed or dismiss it."
      />
      {s && (
        <Tabs
          value={tab}
          onChange={setTab}
          items={[
            { id: 'open', label: 'Open reports', count: s.reports.open },
            { id: 'closed', label: 'Closed', count: s.reports.reviewed + s.reports.dismissed },
            { id: 'ratings', label: 'Ratings', count: s.ratings.up + s.ratings.down },
          ]}
        />
      )}
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && items.length === 0 && (
        <Empty title={tab === 'open' ? 'Nothing waiting for review' : tab === 'closed' ? 'No closed reports yet' : 'No ratings yet'} />
      )}
      {tab === 'ratings' && s && items.length > 0 && (
        <>
          <p className="mb-4 text-sm text-graphite">
            {count(s.ratings.up, 'reader')} found answers helpful, {count(s.ratings.down, 'reader')} did not.
          </p>
          <ul className="divide-y divide-rule border-y border-rule">
            {items.map((f) => (
              <li key={f.id} className="grid gap-x-6 py-3 sm:grid-cols-[3rem_1fr_8rem]">
                <span className={clsx('text-sm font-medium', f.rating === 'up' ? 'text-viridian-deep' : 'text-madder')}>
                  {f.rating === 'up' ? 'Helpful' : 'Not'}
                </span>
                <span className="min-w-0">
                  <span className="block truncate font-read">{f.question}</span>
                  {f.comment && <span className="block text-sm text-graphite">{f.comment}</span>}
                </span>
                <span className="text-xs text-graphite sm:text-right">{ago(f.created_at)}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      {tab !== 'ratings' && (
        <div className="space-y-5">
          {items.map((f) => (
            <ReportCard key={f.id} item={f} />
          ))}
        </div>
      )}
    </div>
  )
}
