// The signature view: an answer set like a proofread page.
// Sentences a cited passage states get a solid viridian rule; sentences nothing states get a wavy
// ochre rule. The right margin carries the gloss: each note sits level with its sentence and
// names the source, or says that none states it. Hovering either side lights up the pair.

import { Fragment, useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react'
import clsx from 'clsx'
import type { Answer, Citation } from '../../lib/api'
import { segment, sourceLabel, type Segment } from '../../lib/marks'

function Note({
  seg,
  cites,
  active,
  onHover,
  onOpen,
  style,
  noteRef,
}: {
  seg: Segment
  cites: Map<number, Citation>
  active: boolean
  onHover: (m: number | null) => void
  onOpen: (id: number) => void
  style?: React.CSSProperties
  noteRef?: (el: HTMLDivElement | null) => void
}) {
  const ids = seg.sentence?.citations || []
  return (
    <div
      ref={noteRef}
      style={style}
      onMouseEnter={() => onHover(seg.mark!)}
      onMouseLeave={() => onHover(null)}
      className={clsx(
        'gloss-note border-l-2 pl-3 text-xs leading-5 transition-colors',
        seg.kind === 'fact' ? (active ? 'border-viridian' : 'border-viridian/30') : active ? 'border-ochre' : 'border-ochre/30',
      )}
    >
      {seg.kind === 'fact' ? (
        <ul className="space-y-0.5">
          {ids.map((id) => (
            <li key={id}>
              <button onClick={() => onOpen(id)} className="text-left text-graphite hover:text-ink">
                <span className="mr-1 font-semibold text-viridian-deep">{id}</span>
                <span className="underline decoration-rule underline-offset-2 hover:decoration-graphite">{sourceLabel(cites.get(id))}</span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-ochre">
          No passage states this.
          {seg.sentence?.why && seg.sentence.why !== 'not_stated' && <span className="block text-graphite">{seg.sentence.why.replace(/_/g, ' ')}</span>}
          {ids.length > 0 && (
            <span className="block text-graphite">
              Closest:{' '}
              {ids.map((id, i) => (
                <Fragment key={id}>
                  {i > 0 && ', '}
                  <button className="underline underline-offset-2 hover:text-ink" onClick={() => onOpen(id)}>
                    {id}
                  </button>
                </Fragment>
              ))}
            </span>
          )}
        </p>
      )}
    </div>
  )
}

export default function MarkedAnswer({ answer, fresh, onOpenCitation }: { answer: Partial<Answer>; fresh?: boolean; onOpenCitation: (id: number) => void }) {
  const segs = useMemo(() => segment(answer.answer || '', answer.facts, answer.uncertain), [answer.answer, answer.facts, answer.uncertain])
  const cites = useMemo(() => new Map((answer.citations || []).map((c) => [c.id, c])), [answer.citations])
  const marked = segs.filter((s) => s.kind)
  const [active, setActive] = useState<number | null>(null)

  // margin layout: each note level with its sentence, pushed down when notes would overlap
  const box = useRef<HTMLDivElement>(null)
  const sentRefs = useRef<(HTMLSpanElement | null)[]>([])
  const noteRefs = useRef<(HTMLDivElement | null)[]>([])
  const [tops, setTops] = useState<number[]>([])
  const layout = useCallback(() => {
    const root = box.current?.getBoundingClientRect()
    if (!root) return
    let floor = 0
    const next = marked.map((_, i) => {
      const r = sentRefs.current[i]?.getClientRects()[0]
      const want = r ? r.top - root.top : floor
      const top = Math.max(want, floor)
      floor = top + (noteRefs.current[i]?.offsetHeight || 20) + 10
      return Math.round(top)
    })
    setTops((prev) => (prev.length === next.length && prev.every((v, i) => v === next[i]) ? prev : next))
  }, [marked])
  useLayoutEffect(() => {
    layout()
    const ro = new ResizeObserver(layout)
    if (box.current) ro.observe(box.current)
    document.fonts?.ready.then(layout)
    return () => ro.disconnect()
  }, [layout])
  const marginHeight = tops.length ? tops[tops.length - 1] + (noteRefs.current[tops.length - 1]?.offsetHeight || 0) : 0

  return (
    <div ref={box} className="relative grid gap-x-8 lg:grid-cols-[minmax(0,1fr)_14rem]">
      <div className="max-w-measure whitespace-pre-wrap font-read text-read text-ink" style={{ minHeight: marginHeight || undefined }}>
        {segs.map((s, i) => {
          if (!s.kind) return <Fragment key={i}>{s.text}</Fragment>
          const m = s.mark!
          return (
            <Fragment key={i}>
              <span
                ref={(el) => (sentRefs.current[m] = el)}
                onMouseEnter={() => setActive(m)}
                onMouseLeave={() => setActive(null)}
                className={clsx(
                  'rounded-sm transition-colors',
                  s.kind === 'fact' ? 'mark-fact' : 'mark-uncertain',
                  fresh && (s.kind === 'fact' ? 'animate-ink' : 'mark-uncertain-in'),
                  active === m && (s.kind === 'fact' ? 'bg-viridian-wash/70' : 'bg-ochre-wash/70'),
                )}
                style={fresh ? { animationDelay: `${120 + m * 140}ms` } : undefined}
              >
                {s.text}
              </span>
              {s.kind === 'fact' &&
                s.sentence!.citations.map((id) => (
                  <button
                    key={id}
                    onClick={() => onOpenCitation(id)}
                    aria-label={`Source ${id}: ${sourceLabel(cites.get(id))}`}
                    className="ml-0.5 align-super font-ui text-[11px] font-semibold text-viridian-deep hover:underline"
                  >
                    {id}
                  </button>
                ))}
            </Fragment>
          )
        })}
      </div>

      {/* the margin: beside the text on wide screens, below it on narrow ones */}
      <aside aria-label="Sources by sentence" className="relative mt-6 space-y-3 lg:mt-0 lg:space-y-0">
        {marked.map((s, i) => (
          <Note
            key={i}
            seg={s}
            cites={cites}
            active={active === s.mark}
            onHover={setActive}
            onOpen={onOpenCitation}
            noteRef={(el) => (noteRefs.current[i] = el)}
            style={tops[i] != null ? ({ ['--top' as string]: `${tops[i]}px` } as React.CSSProperties) : undefined}
          />
        ))}
      </aside>
    </div>
  )
}
