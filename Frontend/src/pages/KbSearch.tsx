// Search passages: what retrieval finds for a query, ranked, with why each passage scored as it
// did. No model is called, so this is the quick way to see what an answer would be built from.

import { useState, type FormEvent } from 'react'
import { useParams } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import clsx from 'clsx'
import { post, type Evidence } from '../lib/api'
import { useKb } from '../lib/queries'
import { count, humanise, ms } from '../lib/format'
import { Empty, Field, PageHead, Problem, Toggle } from '../components/ui'

interface Result {
  query: string
  mode: string
  evidence: (Evidence & {
    scores?: Record<string, number>
    similarity?: number
    relations?: { subject: string; relation: string; object: string; verification: string }[]
    path?: unknown[]
  })[]
  warnings: string[]
  truncated: boolean
  timings_ms: Record<string, number>
  counts?: Record<string, number>
}

const ORIGIN: Record<string, string> = {
  vector: 'Similar wording',
  graph: 'Reached through a link',
  entity: 'Names the thing asked about',
  exact_id: 'Exact identifier match',
  hybrid: 'Similar wording and links',
}

function ScoreBar({ value }: { value: number }) {
  return (
    <span className="relative inline-block h-1 w-20 overflow-hidden rounded bg-rule align-middle" aria-hidden>
      <span className="absolute inset-y-0 left-0 bg-ink" style={{ width: `${Math.max(2, Math.min(100, value * 100))}%` }} />
    </span>
  )
}

export default function KbSearch() {
  const { kbId = '' } = useParams()
  const kb = useKb(kbId)
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<'hybrid' | 'vector' | 'graph'>('hybrid')
  const [topK, setTopK] = useState(8)
  const [verifiedOnly, setVerifiedOnly] = useState(false)
  const [open, setOpen] = useState<string | null>(null)
  const search = useMutation({
    mutationFn: () => post<Result>('/v1/retrieval/search', { kb_id: kbId, query: query.trim(), mode, top_k: topK, verified_only: verifiedOnly }),
  })
  function submit(e: FormEvent) {
    e.preventDefault()
    if (query.trim()) search.mutate()
  }
  const r = search.data

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead
        title="Search passages"
        lead={`See which passages of ${kb.data?.name || 'this knowledge base'} a question reaches, and why, without asking the model.`}
      />
      <form onSubmit={submit} className="mb-8 space-y-4">
        <div className="flex gap-3">
          <input className="g-input font-read text-lg" placeholder="Search for…" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search" />
          <button className="g-btn-ink shrink-0" disabled={!query.trim() || search.isPending}>
            {search.isPending ? 'Searching…' : 'Search'}
          </button>
        </div>
        <div className="flex flex-wrap items-end gap-6">
          <Field label="Method" htmlFor="mode">
            <select id="mode" className="g-input w-48 py-1.5" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}>
              <option value="hybrid">Wording and links</option>
              <option value="vector">Wording only</option>
              <option value="graph">Links only</option>
            </select>
          </Field>
          <Field label="Passages" htmlFor="topk">
            <input
              id="topk"
              type="number"
              min={1}
              max={20}
              className="g-input w-24 py-1.5"
              value={topK}
              onChange={(e) => setTopK(Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
            />
          </Field>
          <div className="pb-2">
            <Toggle id="vo" checked={verifiedOnly} onChange={setVerifiedOnly} label="Follow only stated links" />
          </div>
        </div>
      </form>

      {search.error ? <Problem error={search.error} /> : null}
      {r && r.evidence.length === 0 && <Empty title="No passage matches">Try other words, or check that the documents have been read.</Empty>}
      {r && r.evidence.length > 0 && (
        <>
          <p className="mb-3 text-sm text-graphite">
            {count(r.evidence.length, 'passage')} in {ms(r.timings_ms.total)}
            {r.counts?.candidates != null && `, chosen from ${r.counts.candidates} candidates`}.{r.truncated && ' The graph walk stopped at its size limit.'}
          </p>
          {r.warnings.length > 0 && (
            <ul className="mb-4 text-sm text-ochre">
              {r.warnings.map((w) => (
                <li key={w}>{humanise(w)}.</li>
              ))}
            </ul>
          )}
          <ol className="divide-y divide-rule border-y border-rule">
            {r.evidence.map((e, i) => {
              const s = e.scores || {}
              const expanded = open === e.node_id
              return (
                <li key={e.node_id + i} className="py-4">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <p className="text-sm">
                      <span className="mr-2 font-read text-lg text-graphite">{i + 1}</span>
                      <span className="font-medium">{e.source?.title || e.source?.filename || e.node_id}</span>
                      {e.source?.section && <span className="text-graphite">, {e.source.section.split(' > ').slice(-1)[0]}</span>}
                      {e.source?.page != null && <span className="text-graphite">, page {e.source.page}</span>}
                    </p>
                    <p className="flex items-center gap-2 text-xs text-graphite">
                      {ORIGIN[e.origin] || humanise(e.origin)}
                      {e.hop ? `, ${e.hop} ${e.hop === 1 ? 'step' : 'steps'} away` : ''}
                      <ScoreBar value={e.score ?? 0} />
                      <span className="tabular-nums">{(e.score ?? 0).toFixed(2)}</span>
                    </p>
                  </div>
                  <p className={clsx('mt-2 font-read text-[15.5px] leading-7 text-ink', !expanded && 'line-clamp-3')}>{e.text}</p>
                  <button
                    className="mt-1 text-xs text-graphite underline-offset-2 hover:text-ink hover:underline"
                    onClick={() => setOpen(expanded ? null : e.node_id)}
                  >
                    {expanded ? 'Less' : 'Why this passage'}
                  </button>
                  {expanded && (
                    <div className="mt-3 grid gap-4 text-xs text-graphite sm:grid-cols-2">
                      <dl className="grid grid-cols-[9rem_1fr] gap-y-1">
                        <dt>Wording similarity</dt>
                        <dd className="tabular-nums text-ink">{e.similarity != null ? e.similarity.toFixed(3) : 'not used'}</dd>
                        <dt>Wording share</dt>
                        <dd className="tabular-nums text-ink">{s.vector_part?.toFixed(3) ?? '0'}</dd>
                        <dt>Link share</dt>
                        <dd className="tabular-nums text-ink">{s.graph_part?.toFixed(3) ?? '0'}</dd>
                        <dt>Penalty</dt>
                        <dd className="tabular-nums text-ink">{s.penalty?.toFixed(3) ?? '0'}</dd>
                        <dt>Final score</dt>
                        <dd className="tabular-nums font-medium text-ink">{(e.score ?? 0).toFixed(3)}</dd>
                      </dl>
                      {e.relations && e.relations.filter((x) => x.relation !== 'co_mentioned').length > 0 && (
                        <div>
                          <p className="mb-1">Links stated here</p>
                          <ul className="space-y-0.5">
                            {e.relations
                              .filter((x) => x.relation !== 'co_mentioned')
                              .map((x, j) => (
                                <li key={j} className={x.verification === 'supported' ? 'text-viridian-deep' : ''}>
                                  {x.subject} {humanise(x.relation).toLowerCase()} {x.object}
                                </li>
                              ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
                </li>
              )
            })}
          </ol>
        </>
      )}
    </div>
  )
}
