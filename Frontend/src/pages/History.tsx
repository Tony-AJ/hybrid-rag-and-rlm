// Every question the caller asked, newest first, across knowledge bases.

import { useState } from 'react'
import { Link } from 'react-router-dom'
import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { get, type Message, type Page } from '../lib/api'
import { useKbs } from '../lib/queries'
import { ago, STATUS_COPY } from '../lib/format'
import { Empty, Loading, PageHead, Problem, Stamp } from '../components/ui'

const PAGE = 25

export default function History() {
  const [status, setStatus] = useState('')
  const [kbId, setKbId] = useState('')
  const [offset, setOffset] = useState(0)
  const kbs = useKbs()
  const names = new Map((kbs.data?.knowledge_bases || []).map((k) => [k.id, k.name]))
  const { data, isLoading, error, refetch, isFetching } = useQuery({
    queryKey: ['history', status, kbId, offset],
    queryFn: () => get<Page<'messages', Message>>('/v1/history', { status, kb_id: kbId, limit: PAGE, offset }),
    placeholderData: keepPreviousData,
  })

  return (
    <div className="mx-auto max-w-5xl px-6 py-10 lg:px-12">
      <PageHead title="History" lead="Every question you asked and how it was answered." />
      <div className="mb-6 flex flex-wrap gap-3">
        <select className="g-input w-auto" value={kbId} onChange={(e) => (setKbId(e.target.value), setOffset(0))} aria-label="Knowledge base">
          <option value="">All knowledge bases</option>
          {kbs.data?.knowledge_bases.map((k) => (
            <option key={k.id} value={k.id}>
              {k.name}
            </option>
          ))}
        </select>
        <select className="g-input w-auto" value={status} onChange={(e) => (setStatus(e.target.value), setOffset(0))} aria-label="Outcome">
          <option value="">Any outcome</option>
          {Object.entries(STATUS_COPY)
            .filter(([k]) => k !== 'error')
            .map(([k, v]) => (
              <option key={k} value={k}>
                {v.label}
              </option>
            ))}
        </select>
      </div>
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && data.messages.length === 0 && (
        <Empty title={status || kbId ? 'Nothing matches these filters' : 'No questions yet'}>
          {status || kbId ? 'Try another outcome or knowledge base.' : 'Ask a question and it will be listed here.'}
        </Empty>
      )}
      {data && data.messages.length > 0 && (
        <>
          <ol className={isFetching ? 'opacity-60 transition-opacity' : ''}>
            {data.messages.map((m) => (
              <li key={m.id} className="border-b border-rule">
                <Link to={`/kb/${m.kb_id}/ask/${m.conversation_id}`} className="group grid gap-x-6 py-4 sm:grid-cols-[1fr_11rem]">
                  <div className="min-w-0">
                    <p className="font-read text-lg text-ink group-hover:text-viridian-deep">{m.question}</p>
                    <p className="mt-1 line-clamp-2 max-w-measure text-sm text-graphite">{m.answer}</p>
                  </div>
                  <div className="mt-2 flex flex-wrap items-start gap-2 text-xs text-graphite sm:mt-1 sm:flex-col sm:items-end">
                    <Stamp status={m.status} />
                    <span>{names.get(m.kb_id) || 'Removed knowledge base'}</span>
                    <span>{ago(m.created_at)}</span>
                  </div>
                </Link>
              </li>
            ))}
          </ol>
          {data.total > PAGE && (
            <div className="mt-6 flex items-center justify-between text-sm">
              <button className="g-btn-line" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
                Newer
              </button>
              <span className="text-graphite">
                {offset + 1} to {Math.min(offset + PAGE, data.total)} of {data.total}
              </span>
              <button className="g-btn-line" disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>
                Older
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}
