// Traces and model: every answer's full record (events, prompts, evidence, checks) and the
// model's health and usage. Admin only, and only when the server has debug routes on.

import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { keepPreviousData, useMutation, useQuery } from '@tanstack/react-query'
import { get, type TraceRow } from '../../lib/api'
import { ago, count, ms, progressLabel } from '../../lib/format'
import { Drawer, Empty, Loading, PageHead, Problem, Stamp } from '../../components/ui'

interface Usage {
  providers: {
    provider: string
    model: string
    calls: number
    input_tokens: number
    output_tokens: number
    latency_ms: number
    errors: Record<string, number>
  }[]
  totals: { calls: number; input_tokens: number; output_tokens: number; errors: number }
}
interface TraceDetail extends TraceRow {
  record: {
    events?: { event: string; t_ms?: number; [k: string]: unknown }[]
    prompts?: string[]
    evidence?: unknown[]
    steps?: unknown[]
    request?: unknown
    response?: Record<string, unknown>
  }
}

function Model() {
  const usage = useQuery({ queryKey: ['llm-usage'], queryFn: () => get<Usage>('/v1/llm/usage'), refetchInterval: 15000 })
  const health = useMutation({ mutationFn: () => get<{ configured: Record<string, unknown>; health: Record<string, unknown> }>('/v1/llm/health') })
  const t = usage.data?.totals
  return (
    <section className="mb-10 grid gap-8 lg:grid-cols-[1fr_20rem]">
      <div>
        <h2 className="mb-3 font-read text-xl font-semibold">Model use since the server started</h2>
        {usage.error ? <Problem error={usage.error} compact /> : null}
        {t && (
          <p className="mb-3 text-sm text-graphite">
            {count(t.calls, 'call')}, {t.input_tokens.toLocaleString()} tokens in, {t.output_tokens.toLocaleString()} out
            {t.errors ? <span className="text-madder">, {count(t.errors, 'error')}</span> : null}.
          </p>
        )}
        {usage.data && usage.data.providers.length > 0 && (
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-graphite">
                <th className="py-2 font-medium">Model</th>
                <th className="py-2 text-right font-medium">Calls</th>
                <th className="py-2 text-right font-medium">Tokens in / out</th>
                <th className="py-2 text-right font-medium">Average time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {usage.data.providers.map((p) => (
                <tr key={p.provider + p.model}>
                  <td className="py-2">
                    {p.model} <span className="text-graphite">({p.provider})</span>
                    {Object.keys(p.errors).length > 0 && (
                      <span className="block text-xs text-madder">
                        {Object.entries(p.errors)
                          .map(([k, v]) => `${v} ${k}`)
                          .join(', ')}
                      </span>
                    )}
                  </td>
                  <td className="py-2 text-right tabular-nums">{p.calls}</td>
                  <td className="py-2 text-right tabular-nums">
                    {p.input_tokens.toLocaleString()} / {p.output_tokens.toLocaleString()}
                  </td>
                  <td className="py-2 text-right tabular-nums">{ms(p.calls ? p.latency_ms / p.calls : 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      <div className="rounded-lg border border-rule bg-sheet p-5 text-sm">
        <h3 className="font-medium">Check the model now</h3>
        <p className="mt-1 text-graphite">Calls the provider to confirm the key is accepted and the model is listed. Uses no tokens.</p>
        <button className="g-btn-line mt-3" disabled={health.isPending} onClick={() => health.mutate()}>
          {health.isPending ? 'Checking…' : 'Check model'}
        </button>
        {health.error ? (
          <div className="mt-3">
            <Problem error={health.error} compact />
          </div>
        ) : null}
        {health.data && (
          <pre className="mt-3 max-h-48 overflow-auto whitespace-pre-wrap rounded bg-paper p-2 text-xs">{JSON.stringify(health.data, null, 2)}</pre>
        )}
      </div>
    </section>
  )
}

function TraceDrawer({ id, onClose }: { id: string | null; onClose: () => void }) {
  const { data, isLoading, error } = useQuery({ queryKey: ['trace', id], queryFn: () => get<TraceDetail>(`/v1/traces/${id}`), enabled: !!id })
  const r = data?.record
  return (
    <Drawer open={!!id} onClose={onClose} title={data ? data.question : 'Trace'} wide>
      {isLoading && <Loading />}
      {error ? <Problem error={error} /> : null}
      {data && (
        <div className="space-y-7 text-sm">
          <p className="flex flex-wrap items-center gap-2 text-graphite">
            <Stamp status={data.status} /> {data.model} {ms(data.latency_ms)}, {data.input_tokens + data.output_tokens} tokens, {ago(data.created_at)}
          </p>
          {data.error && <Problem error={{ message: data.error }} compact />}
          {r?.events && (
            <section>
              <h3 className="mb-2 font-read text-lg font-semibold">Events</h3>
              <ol className="space-y-1 border-l border-rule pl-4">
                {r.events.map((e, i) => (
                  <li key={i}>
                    <span className="mr-2 inline-block w-16 text-right text-xs tabular-nums text-graphite">{ms(e.t_ms)}</span>
                    {progressLabel(e as never)}
                    <span className="ml-1 text-xs text-graphite">({e.event})</span>
                  </li>
                ))}
              </ol>
            </section>
          )}
          {r?.prompts && r.prompts.length > 0 && (
            <section>
              <h3 className="mb-2 font-read text-lg font-semibold">Prompts</h3>
              {r.prompts.map((p, i) => (
                <details key={i} className="mb-2">
                  <summary className="cursor-pointer text-graphite hover:text-ink">
                    Prompt {i + 1} ({p.length.toLocaleString()} characters)
                  </summary>
                  <pre className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap rounded bg-paper p-3 text-xs leading-5">{p}</pre>
                </details>
              ))}
            </section>
          )}
          {(['steps', 'response', 'request'] as const).map(
            (k) =>
              r?.[k] != null && (
                <details key={k}>
                  <summary className="cursor-pointer font-read text-lg font-semibold">
                    {k === 'steps' ? 'Loop steps' : k === 'response' ? 'Response' : 'Request'}
                  </summary>
                  <pre className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap rounded bg-paper p-3 text-xs leading-5">{JSON.stringify(r[k], null, 2)}</pre>
                </details>
              ),
          )}
        </div>
      )}
    </Drawer>
  )
}

const PAGE = 30

export default function Traces() {
  const [params, setParams] = useSearchParams()
  const [status, setStatus] = useState('')
  const [offset, setOffset] = useState(0)
  const openId = params.get('id')
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['traces', status, offset],
    queryFn: () => get<{ total: number; items: TraceRow[] }>('/v1/traces', { status, limit: PAGE, offset }),
    placeholderData: keepPreviousData,
  })
  return (
    <div className="mx-auto max-w-6xl px-6 py-10 lg:px-12">
      <PageHead title="Traces and model" lead="The full record of every answer, for finding out why it came out as it did." />
      <Model />
      <div className="mb-4 flex items-center justify-between">
        <h2 className="font-read text-xl font-semibold">Answers</h2>
        <select className="g-input w-auto py-1.5" value={status} onChange={(e) => (setStatus(e.target.value), setOffset(0))} aria-label="Outcome">
          <option value="">Any outcome</option>
          {['answered', 'corrected', 'abstained', 'ambiguous', 'conflict', 'error'].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && data.items.length === 0 && <Empty title="No traces yet">Each answer leaves one here.</Empty>}
      {data && data.items.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-graphite">
                <th className="px-4 py-2.5 font-medium">Question</th>
                <th className="px-4 py-2.5 font-medium">Outcome</th>
                <th className="px-4 py-2.5 text-right font-medium">Tokens</th>
                <th className="px-4 py-2.5 text-right font-medium">Time</th>
                <th className="px-4 py-2.5 font-medium">When</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {data.items.map((t) => (
                <tr key={t.id} className="cursor-pointer hover:bg-paper/60" onClick={() => setParams({ id: t.id })}>
                  <td className="max-w-md px-4 py-2.5">
                    <button className="block max-w-full truncate text-left hover:text-viridian-deep">{t.question}</button>
                    {t.error && <span className="block truncate text-xs text-madder">{t.error}</span>}
                  </td>
                  <td className="px-4 py-2.5">
                    <Stamp status={t.status} />
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{(t.input_tokens + t.output_tokens).toLocaleString()}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{ms(t.latency_ms)}</td>
                  <td className="px-4 py-2.5 text-graphite">{ago(t.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data && data.total > PAGE && (
        <div className="mt-4 flex items-center justify-between text-sm">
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
      <TraceDrawer id={openId} onClose={() => setParams({})} />
    </div>
  )
}
