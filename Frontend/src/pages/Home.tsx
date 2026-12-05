// Overview: ask straight away, then what happened recently, what is in the library, and whether the server is well.

import { useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { get, readiness, type Message, type Page } from '../lib/api'
import { useKbs } from '../lib/queries'
import { useSession } from '../lib/session'
import { ago, count, humanise } from '../lib/format'
import { Dot, Loading, Problem, Stamp } from '../components/ui'
import { Specimen } from './Connect'

function AskBox() {
  const { kbId } = useSession()
  const { data } = useKbs()
  const kb = data?.knowledge_bases.find((k) => k.id === kbId)
  const [q, setQ] = useState('')
  const navigate = useNavigate()
  if (!kb) return null
  const ready = (kb.stats?.chunks ?? 0) > 0

  function submit(e: FormEvent) {
    e.preventDefault()
    if (!q.trim()) return
    navigate(`/kb/${kb!.id}/ask`, { state: { question: q.trim() } })
  }
  return (
    <form onSubmit={submit} className="mb-14">
      <label htmlFor="home-ask" className="mb-3 block text-sm text-graphite">
        Ask {kb.name}
      </label>
      <div className="flex items-end gap-3 border-b-2 border-ink pb-2 focus-within:border-viridian">
        <input
          id="home-ask"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={ready ? 'What would you like to know?' : 'Add documents first, then ask here'}
          disabled={!ready}
          className="min-w-0 flex-1 bg-transparent font-read text-2xl text-ink placeholder:text-graphite/60 focus:outline-none sm:text-3xl"
        />
        <button className="g-btn-ink shrink-0" disabled={!ready || !q.trim()}>
          Ask
        </button>
      </div>
      {!ready && (
        <p className="mt-2 text-sm text-graphite">
          {kb.name} has no readable passages yet.{' '}
          <Link className="text-viridian-deep underline underline-offset-2" to={`/kb/${kb.id}`}>
            Add documents
          </Link>
          .
        </p>
      )}
    </form>
  )
}

function Recent() {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['history', 'recent'],
    queryFn: () => get<Page<'messages', Message>>('/v1/history', { limit: 6 }),
  })
  if (isLoading) return <Loading />
  if (error) return <Problem error={error} onRetry={refetch} compact />
  if (!data?.messages.length) return <p className="text-sm text-graphite">Questions you ask will be listed here.</p>
  return (
    <ul className="divide-y divide-rule">
      {data.messages.map((m) => (
        <li key={m.id}>
          <Link to={`/kb/${m.kb_id}/ask/${m.conversation_id}`} className="group block py-3">
            <p className="font-read text-ink group-hover:text-viridian-deep">{m.question}</p>
            <p className="mt-1 flex items-center gap-2 text-xs text-graphite">
              <Stamp status={m.status} />
              <span>{ago(m.created_at)}</span>
            </p>
          </Link>
        </li>
      ))}
    </ul>
  )
}

function Library() {
  const { data, isLoading, error, refetch } = useKbs()
  const { setKbId } = useSession()
  if (isLoading) return <Loading />
  if (error) return <Problem error={error} onRetry={refetch} compact />
  const kbs = data?.knowledge_bases || []
  return (
    <ul className="space-y-3">
      {kbs.map((k) => (
        <li key={k.id}>
          <Link to={`/kb/${k.id}`} onClick={() => setKbId(k.id)} className="block rounded-md border border-rule bg-sheet px-4 py-3 hover:border-graphite">
            <p className="font-medium">{k.name}</p>
            <p className="mt-0.5 text-xs text-graphite">
              {count(k.stats?.documents, 'document')}, {count(k.stats?.chunks, 'passage')}, {count(k.stats?.entities, 'named thing')}
            </p>
          </Link>
        </li>
      ))}
    </ul>
  )
}

const CHECK_NAMES: Record<string, string> = {
  service: 'Search index',
  metadata_db: 'Library database',
  ingestion_worker: 'Document reader',
  kb_store: 'Knowledge base storage',
  vector_store: 'Vector store',
  graph_store: 'Graph store',
  upload_dir: 'Upload folder',
}

function Health() {
  const { me } = useSession()
  const { data, error, isLoading } = useQuery({ queryKey: ['ready'], queryFn: readiness, refetchInterval: 30000 })
  if (isLoading) return <Loading />
  if (error) return <Problem error={error} compact />
  const failing = Object.entries(data!.checks).filter(([, c]) => !c.ok)
  return (
    <div className="text-sm">
      <p className="flex items-center gap-2 font-medium">
        <Dot tone={failing.length ? 'blocked' : 'fact'} />
        {failing.length ? `${count(failing.length, 'part')} not working` : 'Everything is working'}
      </p>
      <ul className="mt-3 space-y-1.5 text-graphite">
        {Object.entries(data!.checks).map(([name, c]) => (
          <li key={name} className="flex items-start gap-2">
            <Dot tone={c.ok ? 'fact' : 'blocked'} />
            <span className="-mt-1">
              {CHECK_NAMES[name] || humanise(name)}
              {!c.ok && c.detail && <span className="block text-xs text-madder">{c.detail}</span>}
              {name === 'metadata_db' && c.ok && typeof c.jobs_waiting === 'number' && c.jobs_waiting > 0 && (
                <span className="block text-xs">{count(c.jobs_waiting as number, 'document')} waiting to be read</span>
              )}
            </span>
          </li>
        ))}
      </ul>
      {me && (
        <p className="mt-4 text-xs text-graphite">
          Answers by {me.server.llm_provider}. Sentence checks {me.server.verifier_enabled ? 'on' : 'off'}. Uploads up to {me.server.max_upload_mb} MB.
        </p>
      )}
    </div>
  )
}

export default function Home() {
  const { data, isLoading } = useKbs()
  const none = !isLoading && (data?.knowledge_bases.length ?? 0) === 0

  return (
    <div className="mx-auto max-w-6xl px-6 py-10 lg:px-12">
      {none ? (
        <div className="grid items-start gap-16 xl:grid-cols-[1fr_26rem]">
          <div className="max-w-2xl">
            <h1 className="font-read text-4xl font-semibold tracking-tight">Start with your documents.</h1>
            <p className="mt-3 text-graphite">Three steps, then every answer comes back marked against its sources.</p>
            <ol className="mt-10 space-y-6">
              {[
                ['Create a knowledge base', 'A named collection, such as “Product sheets” or “Contracts 2026”.'],
                ['Add documents', 'PDF, Word, Markdown or plain text. They are read into passages in the background.'],
                ['Ask a question', 'The answer cites passages. Sentences no passage states are marked.'],
              ].map(([t, d], i) => (
                <li key={t} className="grid grid-cols-[2.5rem_1fr] items-baseline">
                  <span className="font-read text-2xl text-graphite">{i + 1}</span>
                  <span>
                    <span className="block font-medium">{t}</span>
                    <span className="text-sm text-graphite">{d}</span>
                  </span>
                </li>
              ))}
            </ol>
            <Link to="/library?new=1" className="g-btn-ink mt-10">
              Create a knowledge base
            </Link>
          </div>
          <aside className="hidden rounded-lg border border-rule bg-sheet p-6 xl:block">
            <p className="mb-5 text-sm text-graphite">What an answer looks like</p>
            <Specimen />
          </aside>
        </div>
      ) : (
        <>
          <AskBox />
          <div className="grid gap-12 lg:grid-cols-[1.4fr_1fr_0.9fr]">
            <section>
              <h2 className="mb-3 font-read text-xl font-semibold">Recent questions</h2>
              <Recent />
              <Link to="/history" className="mt-3 inline-block text-sm text-viridian-deep underline-offset-2 hover:underline">
                All history
              </Link>
            </section>
            <section>
              <h2 className="mb-3 font-read text-xl font-semibold">Knowledge bases</h2>
              {isLoading ? <Loading /> : <Library />}
            </section>
            <section>
              <h2 className="mb-3 font-read text-xl font-semibold">Server</h2>
              <Health />
            </section>
          </div>
        </>
      )}
    </div>
  )
}
