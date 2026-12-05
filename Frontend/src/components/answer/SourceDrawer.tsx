// The source behind a citation: the passage, with the quoted words marked, between its neighbours.

import { useEffect, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import { get, type Chunk, type Citation } from '../../lib/api'
import { Drawer, Loading, Problem } from '../ui'
import { sourceLabel } from '../../lib/marks'

const NUM = /\d+(?:[.,]\d+)*/g
const SENT = /[^.!?;\n]+[.!?;]?\s*/g

/** The passage with the sentences that back the claims marked: the quoted sentence, and any
 *  sentence stating a number the claims state. */
function Highlighted({ text, quote, claims }: { text: string; quote: string; claims: string[] }) {
  const first = useRef<HTMLElement | null>(null)
  const q = quote.replace(/…$/, '').trim()
  const numbers = new Set(claims.flatMap((c) => c.match(NUM) || []))
  const parts = text.match(SENT) || [text]
  const hit = parts.map((p) => (q.length > 8 && (p.includes(q) || q.includes(p.trim()))) || (p.match(NUM) || []).some((n) => numbers.has(n)))
  useEffect(() => {
    first.current?.scrollIntoView({ block: 'center' })
  }, [text])
  let marked = false
  return (
    <>
      {parts.map((p, i) => {
        if (!hit[i]) return <span key={i}>{p}</span>
        const ref = marked ? undefined : (el: HTMLElement | null) => (first.current = el)
        marked = true
        return (
          <mark key={i} ref={ref} className="rounded-sm bg-viridian-wash px-0.5 text-ink shadow-[inset_0_-2px_0_#1F7A6B]">
            {p}
          </mark>
        )
      })}
    </>
  )
}

export default function SourceDrawer({
  citations,
  claims,
  openId,
  onChange,
}: {
  citations: Citation[]
  claims: Map<number, string[]>
  openId: number | null
  onChange: (id: number | null) => void
}) {
  const index = citations.findIndex((c) => c.id === openId)
  const c = index >= 0 ? citations[index] : undefined
  const chunks = useQuery({
    queryKey: ['chunks-plain', c?.document_id],
    queryFn: () => get<{ chunks: Chunk[] }>(`/v1/documents/${c!.document_id}/chunks`, { with_relations: false }),
    enabled: !!c?.document_id,
    staleTime: 60_000,
  })
  const list = chunks.data?.chunks || []
  const at = list.findIndex((x) => x.id === c?.chunk_id)
  const before = at > 0 ? list[at - 1] : undefined
  const after = at >= 0 && at < list.length - 1 ? list[at + 1] : undefined

  return (
    <Drawer
      open={!!c}
      onClose={() => onChange(null)}
      wide
      title={
        c ? (
          <span>
            <span className="mr-2 font-ui text-sm font-semibold text-viridian-deep">Source {c.id}</span>
            {sourceLabel(c)}
          </span>
        ) : (
          'Source'
        )
      }
    >
      {c && (
        <div>
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3 text-sm text-graphite">
            <p>
              {c.filename}
              {c.section && <span className="block text-xs">{c.section}</span>}
            </p>
            {citations.length > 1 && (
              <div className="flex items-center gap-1">
                <button className="g-btn-quiet p-1.5" aria-label="Previous source" disabled={index <= 0} onClick={() => onChange(citations[index - 1].id)}>
                  <ChevronLeft size={16} />
                </button>
                <span className="text-xs tabular-nums">
                  {index + 1} of {citations.length}
                </span>
                <button
                  className="g-btn-quiet p-1.5"
                  aria-label="Next source"
                  disabled={index >= citations.length - 1}
                  onClick={() => onChange(citations[index + 1].id)}
                >
                  <ChevronRight size={16} />
                </button>
              </div>
            )}
          </div>

          {(claims.get(c.id) || []).length > 0 && (
            <div className="mb-5">
              <p className="mb-1.5 text-xs text-graphite">Cited for</p>
              <ul className="space-y-1">
                {claims.get(c.id)!.map((t) => (
                  <li key={t} className="mark-fact inline font-read text-[15px] leading-7 text-ink">
                    {t}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {chunks.isLoading && <Loading label="Opening the passage" />}
          {chunks.error ? <Problem error={chunks.error} compact /> : null}
          {chunks.data && at < 0 && (
            <>
              <p className="mb-3 text-sm text-ochre">This passage is no longer in the document (it was read again or removed). The quote as cited:</p>
              <blockquote className="border-l-2 border-viridian pl-4 font-read text-read">{c.quote}</blockquote>
            </>
          )}
          {at >= 0 && (
            <div className="space-y-5 font-read text-[16.5px] leading-8">
              {before && <p className="whitespace-pre-wrap text-graphite/70">{before.text}</p>}
              <p className="whitespace-pre-wrap rounded-md border border-rule bg-paper/60 px-4 py-3 text-ink">
                <Highlighted text={list[at].text} quote={c.quote} claims={claims.get(c.id) || []} />
              </p>
              {after && <p className="whitespace-pre-wrap text-graphite/70">{after.text}</p>}
            </div>
          )}
          {!c.document_id && <blockquote className="border-l-2 border-viridian pl-4 font-read text-read">{c.quote}</blockquote>}
        </div>
      )}
    </Drawer>
  )
}
