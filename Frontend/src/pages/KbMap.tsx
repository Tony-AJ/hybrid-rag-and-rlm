// Map: the named things in a knowledge base and the links between them, each link with the
// sentence that states it. Loaded on demand (vis-network is large).

import { useEffect, useMemo, useRef, useState } from 'react'
import { useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { DataSet, Network } from 'vis-network/standalone'
import { get, type Entity, type Relation } from '../lib/api'
import { useKb } from '../lib/queries'
import { count, humanise } from '../lib/format'
import { Empty, Loading, PageHead, Problem, Toggle } from '../components/ui'

interface Graph {
  entities: Entity[]
  relations: Relation[]
  totals: { entities: number; relations: number }
}

// muted, distinct type colours that stay clear of the three status marks
const TYPE_COLOURS = ['#2F4B7C', '#4F7A93', '#7A5C8A', '#8C6D46', '#5E7D5A', '#9A5B4F', '#5A6170', '#3D6B6E']

export default function KbMap() {
  const { kbId = '' } = useParams()
  const kb = useKb(kbId)
  const [verifiedOnly, setVerifiedOnly] = useState(false)
  const [showCo, setShowCo] = useState(false)
  const [find, setFind] = useState('')
  const [selected, setSelected] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)
  const net = useRef<Network | null>(null)
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['graph', kbId, verifiedOnly],
    queryFn: () => get<Graph>(`/v1/knowledge-bases/${kbId}/graph`, { limit: 2000, verified_only: verifiedOnly }),
    enabled: !!kbId,
  })

  // with few typed links, the map is only legible with mentioned-together links shown: start that way
  const decided = useRef(false)
  useEffect(() => {
    if (!data || decided.current) return
    decided.current = true
    if (data.relations.filter((r) => r.relation !== 'co_mentioned').length < 15) setShowCo(true)
  }, [data])

  const types = useMemo(() => [...new Set((data?.entities || []).map((e) => e.type))].sort(), [data])
  const colour = (t: string) => TYPE_COLOURS[types.indexOf(t) % TYPE_COLOURS.length]
  const relations = useMemo(() => (data?.relations || []).filter((r) => showCo || r.relation !== 'co_mentioned'), [data, showCo])
  const linked = useMemo(() => new Set(relations.flatMap((r) => [r.subject_id, r.object_id])), [relations])
  const entities = useMemo(() => (data?.entities || []).filter((e) => linked.has(e.id)), [data, linked])

  useEffect(() => {
    if (!box.current || !data) return
    const nodes = new DataSet(
      entities.map((e) => ({
        id: e.id,
        label: e.name,
        title: `${e.name} (${humanise(e.type).toLowerCase()}), mentioned ${e.mentions}×`,
        color: {
          background: colour(e.type),
          border: colour(e.type),
          highlight: { background: '#1F7A6B', border: '#135247' },
          hover: { background: colour(e.type), border: '#1C2333' },
        },
        font: { color: '#1C2333', face: 'Schibsted Grotesk Variable, system-ui', size: 13 },
        size: 6 + Math.min(14, Math.sqrt(e.mentions) * 3),
        shape: 'dot',
      })),
    )
    const edges = new DataSet(
      relations.map((r) => ({
        id: r.id,
        from: r.subject_id,
        to: r.object_id,
        label: r.relation === 'co_mentioned' ? undefined : humanise(r.relation).toLowerCase(),
        arrows: r.relation === 'co_mentioned' ? undefined : { to: { enabled: true, scaleFactor: 0.4 } },
        dashes: r.verification !== 'supported',
        color: { color: r.verification === 'supported' ? '#1F7A6B' : '#9AA0A6', opacity: r.relation === 'co_mentioned' ? 0.25 : 0.8 },
        font: { size: 10, color: '#5A6170', strokeWidth: 3, strokeColor: '#FBFBF8' },
        width: r.relation === 'co_mentioned' ? 0.5 : 1.2,
      })),
    )
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const network = new Network(
      box.current,
      { nodes, edges },
      {
        physics: {
          enabled: !reduce,
          solver: 'forceAtlas2Based',
          forceAtlas2Based: { gravitationalConstant: -40, springLength: 90 },
          stabilization: { iterations: 250 },
        },
        interaction: { hover: true, tooltipDelay: 150, navigationButtons: false, keyboard: { enabled: true, bindToWindow: false } },
        edges: { smooth: { enabled: true, type: 'continuous', roundness: 0.3 } },
      },
    )
    network.on('click', (p: { nodes: string[] }) => setSelected(p.nodes[0] || null))
    network.once('stabilizationIterationsDone', () => network.setOptions({ physics: false }))
    net.current = network
    return () => {
      network.destroy()
      net.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [entities, relations])

  function locate(e: React.FormEvent) {
    e.preventDefault()
    const hit = entities.find((x) => x.name.toLowerCase().includes(find.trim().toLowerCase()))
    if (hit && net.current) {
      net.current.selectNodes([hit.id])
      net.current.focus(hit.id, { scale: 1.4, animation: !window.matchMedia('(prefers-reduced-motion: reduce)').matches })
      setSelected(hit.id)
    }
  }

  const entity = entities.find((e) => e.id === selected)
  const links = relations.filter((r) => r.subject_id === selected || r.object_id === selected)

  return (
    <div className="mx-auto max-w-7xl px-6 py-10 lg:px-12">
      <PageHead
        title="Map"
        lead={`The named things in ${kb.data?.name || 'this knowledge base'} and how the documents link them. Select a dot to read the sentences behind its links.`}
      />
      <div className="mb-4 flex flex-wrap items-center gap-x-8 gap-y-3">
        <form onSubmit={locate} className="flex gap-2">
          <input className="g-input w-60 py-1.5" placeholder="Find a name" value={find} onChange={(e) => setFind(e.target.value)} aria-label="Find a name" />
          <button className="g-btn-line">Find</button>
        </form>
        <Toggle id="verified" checked={verifiedOnly} onChange={setVerifiedOnly} label="Only stated links" />
        <Toggle id="co" checked={showCo} onChange={setShowCo} label="Show mentioned-together" />
        {data && (
          <p className="text-sm text-graphite">
            {count(entities.length, 'thing')}, {count(relations.length, 'link')}
            {data.totals.entities > data.entities.length && ` (first ${data.entities.length} of ${data.totals.entities})`}
          </p>
        )}
      </div>
      {isLoading && <Loading label="Drawing the map" />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && entities.length === 0 && (
        <Empty title="Nothing linked yet">Links appear when documents name things and say how they relate, for example which line serves a station.</Empty>
      )}
      <div className={clsx('grid gap-6 lg:grid-cols-[1fr_20rem]', (!data || entities.length === 0) && 'hidden')}>
        <div ref={box} className="h-[620px] rounded-lg border border-rule bg-sheet" role="img" aria-label="Graph of named things and their links" />
        <aside className="max-h-[620px] overflow-y-auto">
          {entity ? (
            <div>
              <p className="text-xs text-graphite">{humanise(entity.type)}</p>
              <h2 className="font-read text-2xl font-semibold">{entity.name}</h2>
              <p className="mt-1 text-sm text-graphite">
                Mentioned in {count(entity.mentions, 'passage')}, {count(links.length, 'link')}.
              </p>
              <ul className="mt-5 space-y-4">
                {links.map((r) => (
                  <li key={r.id} className="border-l-2 pl-3 text-sm" style={{ borderColor: r.verification === 'supported' ? '#1F7A6B' : '#D5D8D0' }}>
                    <p>
                      <button className="font-medium hover:underline" onClick={() => setSelected(r.subject_id)}>
                        {r.subject}
                      </button>{' '}
                      <span className="text-graphite">{humanise(r.relation).toLowerCase()}</span>{' '}
                      <button className="font-medium hover:underline" onClick={() => setSelected(r.object_id)}>
                        {r.object}
                      </button>
                    </p>
                    {r.evidence && <p className="mt-1 font-read text-[14.5px] leading-6 text-graphite">“{r.evidence}”</p>}
                    <p className="mt-1 text-xs text-graphite">
                      {r.verification === 'supported' ? 'Stated in the passage' : 'Extracted, not confirmed by the text'}
                    </p>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <div className="text-sm text-graphite">
              <p className="mb-3">Select a dot to see its links.</p>
              <p className="mb-2 text-xs">Kinds of thing</p>
              <ul className="space-y-1.5">
                {types.map((t) => (
                  <li key={t} className="flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: colour(t) }} />
                    {humanise(t)}
                  </li>
                ))}
              </ul>
              <p className="mt-5 flex items-center gap-2 text-xs">
                <span className="inline-block h-0.5 w-6 bg-viridian" /> stated in a passage
              </p>
              <p className="mt-1 flex items-center gap-2 text-xs">
                <span className="inline-block w-6 border-t border-dashed border-graphite" /> extracted only
              </p>
            </div>
          )}
        </aside>
      </div>
    </div>
  )
}
