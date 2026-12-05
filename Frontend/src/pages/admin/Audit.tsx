// Audit log: who did what, and what was refused. Ids and outcomes only; never passwords,
// tokens, questions or document text. Below it, what retention keeps and a purge.

import { useMemo, useState } from 'react'
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { get, post, type AuditEvent, type Page, type User } from '../../lib/api'
import { auditText, count } from '../../lib/format'
import { Confirm, Dot, Empty, Loading, PageHead, Problem, useToast } from '../../components/ui'

const AREAS = [
  ['', 'Everything'],
  ['auth', 'Sign-in and sign-out'],
  ['access', 'Refused requests'],
  ['user', 'Accounts'],
  ['key', 'Access keys'],
  ['workspace', 'Workspaces and members'],
  ['kb', 'Knowledge bases'],
  ['document', 'Documents'],
  ['feedback', 'Report reviews'],
  ['retention', 'Retention'],
] as const

const PAGE = 100

interface Retention {
  retention_days: number
  audit_retention_days: number
  log_content: boolean
  would_remove: Record<string, number>
}

function when(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' })
}

function detail(e: AuditEvent): string {
  const d = e.details || {}
  if (e.action === 'access.denied') return `${d.method ?? ''} ${d.path ?? ''} (${d.status})`
  const parts: string[] = []
  if (typeof d.reason === 'string') parts.push(d.reason)
  if (typeof d.role === 'string') parts.push(`role ${d.role}${typeof d.previous === 'string' ? `, was ${d.previous}` : ''}`)
  if (Array.isArray(d.changes) && d.changes.length) parts.push(`changed ${d.changes.join(', ')}`)
  if (Array.isArray(d.changed) && d.changed.length) parts.push(`changed ${d.changed.join(', ')}`)
  if (typeof d.documents === 'number') parts.push(count(d.documents, 'document'))
  if (typeof d.sessions_ended === 'number' && d.sessions_ended) parts.push(`${d.sessions_ended} session(s) ended`)
  return parts.join('; ')
}

function RetentionPanel() {
  const [confirm, setConfirm] = useState(false)
  const client = useQueryClient()
  const toast = useToast()
  const { data } = useQuery({ queryKey: ['retention'], queryFn: () => get<Retention>('/v1/admin/retention') })
  const purge = useMutation({
    mutationFn: () => post<{ removed: Record<string, number> }>('/v1/admin/retention/purge', {}),
    onSuccess: (out) => {
      const total = Object.values(out.removed).reduce((a, b) => a + b, 0)
      toast(total ? `Purged ${total} old item(s)` : 'Nothing was past retention')
      setConfirm(false)
      client.invalidateQueries({ queryKey: ['retention'] })
      client.invalidateQueries({ queryKey: ['audit'] })
    },
  })
  if (!data) return null
  const pending = Object.entries(data.would_remove).filter(([, n]) => n > 0)
  return (
    <section className="mt-12 border-t border-rule pt-8">
      <h2 className="mb-1 font-read text-xl font-semibold">What is kept</h2>
      <dl className="mt-4 grid max-w-2xl grid-cols-[14rem_1fr] gap-y-2 text-sm">
        <dt className="text-graphite">Conversations and traces</dt>
        <dd>{data.retention_days ? `${data.retention_days} days after last use` : 'Kept until deleted (RETENTION_DAYS=0)'}</dd>
        <dt className="text-graphite">Audit events</dt>
        <dd>{data.audit_retention_days ? `${data.audit_retention_days} days` : 'Kept for good'}</dd>
        <dt className="text-graphite">Question and document text in logs</dt>
        <dd>{data.log_content ? 'Yes (LOG_CONTENT=true)' : 'No, only ids, sizes and timings'}</dd>
        <dt className="text-graphite">Past retention now</dt>
        <dd>{pending.length ? pending.map(([k, n]) => `${n} ${k.replace('_', ' ')}`).join(', ') : 'Nothing'}</dd>
      </dl>
      {pending.length > 0 && (
        <button className="g-btn-quiet -ml-3 mt-3" onClick={() => setConfirm(true)}>
          Purge now
        </button>
      )}
      <Confirm
        open={confirm}
        onClose={() => setConfirm(false)}
        title="Purge what is past retention?"
        action="Purge"
        busy={purge.isPending}
        error={purge.error}
        onConfirm={() => purge.mutate()}
      >
        {pending.map(([k, n]) => `${n} ${k.replace('_', ' ')}`).join(', ')} will be deleted. The server also does this every time it starts.
      </Confirm>
    </section>
  )
}

export default function Audit() {
  const [area, setArea] = useState('')
  const [outcome, setOutcome] = useState('')
  const users = useQuery({ queryKey: ['users'], queryFn: () => get<Page<'users', User>>('/v1/admin/users', { limit: 500 }) })
  const names = useMemo(() => new Map((users.data?.users || []).map((u) => [u.id, u.name])), [users.data])
  const { data, isLoading, error, refetch, fetchNextPage, hasNextPage, isFetchingNextPage } = useInfiniteQuery({
    queryKey: ['audit', area, outcome],
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      get<Page<'events', AuditEvent>>('/v1/admin/audit', { action: area || undefined, outcome: outcome || undefined, limit: PAGE, offset: pageParam }),
    getNextPageParam: (last) => (last.offset + last.events.length < last.total ? last.offset + last.events.length : undefined),
  })
  const events = data?.pages.flatMap((p) => p.events) || []
  const total = data?.pages[0]?.total ?? 0

  function who(e: AuditEvent): string {
    if (e.actor_kind === 'bootstrap') return 'Bootstrap admin'
    if (e.actor_kind === 'anonymous') return 'Open access'
    if (!e.actor_id) return 'Someone not signed in'
    return names.get(e.actor_id) || 'Erased account'
  }

  return (
    <div className="mx-auto max-w-6xl px-6 py-10 lg:px-12">
      <PageHead
        title="Audit log"
        lead="Sign-ins, account and access changes, deletions, and every refused request. Ids and outcomes only: no passwords, questions or document text."
      />
      <div className="mb-5 flex flex-wrap gap-3">
        <select aria-label="Area" className="g-input w-auto" value={area} onChange={(e) => setArea(e.target.value)}>
          {AREAS.map(([v, label]) => (
            <option key={v} value={v}>
              {label}
            </option>
          ))}
        </select>
        <select aria-label="Outcome" className="g-input w-auto" value={outcome} onChange={(e) => setOutcome(e.target.value)}>
          <option value="">Allowed and refused</option>
          <option value="ok">Allowed</option>
          <option value="denied">Refused</option>
          <option value="locked">Locked accounts</option>
        </select>
        {data && <span className="self-center text-sm text-graphite">{count(total, 'event')}</span>}
      </div>
      {isLoading && <Loading />}
      {error ? <Problem error={error} onRetry={refetch} /> : null}
      {data && events.length === 0 && <Empty title="No events">Nothing matches these filters yet.</Empty>}
      {events.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-rule bg-sheet">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-rule text-left text-xs text-graphite">
                <th className="px-4 py-2.5 font-medium">When</th>
                <th className="px-4 py-2.5 font-medium">Who</th>
                <th className="px-4 py-2.5 font-medium">What</th>
                <th className="px-4 py-2.5 font-medium">Details</th>
                <th className="px-4 py-2.5 font-medium">From</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {events.map((e) => (
                <tr key={e.id} className="align-top">
                  <td className="whitespace-nowrap px-4 py-2.5 text-graphite" title={e.at}>
                    {when(e.at)}
                  </td>
                  <td className="px-4 py-2.5">{who(e)}</td>
                  <td className="px-4 py-2.5">
                    <span className="inline-flex items-center gap-2">
                      <Dot tone={e.outcome === 'ok' ? 'neutral' : 'blocked'} />
                      <span className={e.outcome === 'ok' ? '' : 'text-madder'}>{auditText(e.action, e.outcome)}</span>
                    </span>
                    {e.target_type && e.target_type !== 'session' && (
                      <span className="block pl-4 text-xs text-graphite">
                        {e.target_type === 'user' && e.target_id ? names.get(e.target_id) || e.target_id : e.target_id}
                      </span>
                    )}
                  </td>
                  <td className="max-w-xs px-4 py-2.5 text-graphite">{detail(e)}</td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-xs text-graphite" title={e.request_id ? `Request ${e.request_id}` : undefined}>
                    {e.ip || ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {hasNextPage && (
        <button className="g-btn-quiet mt-4" onClick={() => fetchNextPage()} disabled={isFetchingNextPage}>
          {isFetchingNextPage ? 'Loading…' : 'Show older events'}
        </button>
      )}
      <RetentionPanel />
    </div>
  )
}
