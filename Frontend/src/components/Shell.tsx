// App shell: a quiet rail (knowledge base, places, admin) and the page.

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom'
import clsx from 'clsx'
import {
  BookOpen,
  ChevronsUpDown,
  Clock,
  FileClock,
  FlaskConical,
  Home,
  KeyRound,
  Library,
  Menu,
  MessageSquare,
  Network,
  ScrollText,
  ShieldCheck,
  Search,
  UserRound,
  Users,
  UsersRound,
  X,
} from 'lucide-react'
import { useSession } from '../lib/session'
import { useKbs } from '../lib/queries'
import { count } from '../lib/format'

export function Wordmark({ className }: { className?: string }) {
  return (
    <span className={clsx('relative inline-block font-read text-[22px] font-semibold tracking-tight text-ink', className)}>
      Gloss
      <span aria-hidden className="absolute -bottom-0.5 left-0 h-[2px] w-full origin-left bg-viridian" />
    </span>
  )
}

function KbSwitcher() {
  const { kbId, setKbId, me } = useSession()
  const { data } = useKbs()
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const navigate = useNavigate()
  const kbs = useMemo(() => data?.knowledge_bases || [], [data])
  const current = kbs.find((k) => k.id === kbId) || null
  // knowledge bases under their workspace, in the order of /v1/me (personal first)
  const groups = useMemo(() => {
    const names = new Map((me?.workspaces || []).map((w) => [w.id, w.personal_of ? 'Personal' : w.name]))
    const order = (me?.workspaces || []).map((w) => w.id)
    const by = new Map<string, typeof kbs>()
    for (const k of kbs) by.set(k.workspace_id, [...(by.get(k.workspace_id) || []), k])
    return [...by.entries()]
      .sort(([a], [b]) => (order.indexOf(a) + 1 || 999) - (order.indexOf(b) + 1 || 999))
      .map(([id, items]) => ({ id, name: names.get(id) || 'Other workspace', items }))
  }, [kbs, me])
  const grouped = groups.length > 1

  useEffect(() => {
    // the remembered KB was deleted: forget it
    if (data && kbId && !current) setKbId(kbs[0]?.id || null)
    if (data && !kbId && kbs.length) setKbId(kbs[0].id)
  }, [data, kbId, current, kbs, setKbId])

  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => !ref.current?.contains(e.target as Node) && setOpen(false)
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', close)
    document.addEventListener('keydown', esc)
    return () => {
      document.removeEventListener('mousedown', close)
      document.removeEventListener('keydown', esc)
    }
  }, [open])

  return (
    <div ref={ref} className="relative">
      <button
        className="flex w-full items-center gap-2 rounded-md border border-rule bg-sheet px-3 py-2 text-left hover:border-graphite"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium">
            {current ? current.name : kbs.length ? 'Choose a knowledge base' : 'No knowledge base yet'}
          </span>
          {current?.stats && <span className="block text-xs text-graphite">{count(current.stats.documents, 'document')}</span>}
        </span>
        <ChevronsUpDown size={15} className="shrink-0 text-graphite" />
      </button>
      {open && (
        <div role="listbox" className="absolute left-0 right-0 z-30 mt-1 max-h-80 overflow-y-auto rounded-md border border-rule bg-sheet py-1 shadow-lift">
          {groups.map((g) => (
            <div key={g.id} role="group" aria-label={g.name}>
              {grouped && <p className="px-3 pb-1 pt-2 text-xs text-graphite">{g.name}</p>}
              {g.items.map((k) => (
                <button
                  key={k.id}
                  role="option"
                  aria-selected={k.id === kbId}
                  onClick={() => {
                    setKbId(k.id)
                    setOpen(false)
                    navigate(`/kb/${k.id}/ask`)
                  }}
                  className={clsx(
                    'flex w-full items-baseline justify-between gap-3 px-3 py-2 text-left text-sm hover:bg-paper',
                    k.id === kbId && 'font-medium',
                  )}
                >
                  <span className="truncate">{k.name}</span>
                  <span className="shrink-0 text-xs text-graphite">{k.stats?.documents ?? 0}</span>
                </button>
              ))}
            </div>
          ))}
          <Link to="/library?new=1" onClick={() => setOpen(false)} className="block border-t border-rule px-3 py-2 text-sm text-viridian-deep hover:bg-paper">
            New knowledge base
          </Link>
        </div>
      )}
    </div>
  )
}

function Item({ to, icon: Icon, children, end }: { to: string; icon: typeof Home; children: ReactNode; end?: boolean }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        clsx(
          'group flex items-center gap-3 rounded-md px-3 py-1.5 text-sm transition-colors',
          isActive ? 'bg-sheet font-medium text-ink shadow-[inset_2px_0_0_#1F7A6B]' : 'text-graphite hover:bg-sheet/70 hover:text-ink',
        )
      }
    >
      <Icon size={16} strokeWidth={1.75} className="shrink-0" />
      {children}
    </NavLink>
  )
}

function Rail({ onNavigate }: { onNavigate?: () => void }) {
  const { me, isAdmin, kbId, disconnect } = useSession()
  const server = me?.server
  return (
    <div className="flex h-full flex-col gap-6 px-4 py-5" onClick={(e) => (e.target as HTMLElement).closest('a') && onNavigate?.()}>
      <Link to="/" className="px-2">
        <Wordmark />
      </Link>

      <KbSwitcher />

      <nav className="space-y-0.5" aria-label="Knowledge base">
        {kbId ? (
          <>
            <Item to={`/kb/${kbId}/ask`} icon={MessageSquare}>
              Ask
            </Item>
            <Item to={`/kb/${kbId}`} icon={BookOpen} end>
              Documents
            </Item>
            <Item to={`/kb/${kbId}/map`} icon={Network}>
              Map
            </Item>
            <Item to={`/kb/${kbId}/search`} icon={Search}>
              Search passages
            </Item>
          </>
        ) : null}
      </nav>

      <nav className="space-y-0.5" aria-label="Everywhere">
        <Item to="/" icon={Home} end>
          Overview
        </Item>
        <Item to="/library" icon={Library}>
          Knowledge bases
        </Item>
        <Item to="/history" icon={Clock}>
          History
        </Item>
        <Item to="/workspaces" icon={UsersRound}>
          Workspaces
        </Item>
      </nav>

      {isAdmin && (
        <nav className="space-y-0.5" aria-label="Admin">
          <p className="px-3 pb-1 text-xs text-graphite">Admin</p>
          <Item to="/admin/review" icon={ShieldCheck}>
            Review queue
          </Item>
          <Item to="/admin/users" icon={Users}>
            People
          </Item>
          <Item to="/admin/keys" icon={KeyRound}>
            Access keys
          </Item>
          <Item to="/admin/audit" icon={FileClock}>
            Audit log
          </Item>
          {server?.debug_routes && (
            <Item to="/admin/traces" icon={ScrollText}>
              Traces and model
            </Item>
          )}
          <Item to="/lab" icon={FlaskConical}>
            Research lab
          </Item>
        </nav>
      )}

      <div className="mt-auto border-t border-rule px-2 pt-4 text-xs text-graphite">
        {me?.user ? (
          <Link to="/account" className="group flex items-center gap-2">
            <UserRound size={15} className="shrink-0 text-graphite group-hover:text-ink" />
            <span className="min-w-0">
              <span className="block truncate text-sm font-medium text-ink group-hover:underline">{me.user.name}</span>
              {me.user.email && <span className="block truncate">{me.user.email}</span>}
            </span>
          </Link>
        ) : (
          <p className="text-sm font-medium text-ink">{me?.kind === 'bootstrap' ? 'Bootstrap admin' : me?.name}</p>
        )}
        <p className="mt-1">
          {me?.role === 'admin' ? 'Admin' : 'Member'}
          {me?.kind === 'api_key' ? ' with an access key' : ''}
          {server && !server.auth_enabled ? ', open access' : ''}
          {server ? `, ${server.env} server` : ''}
        </p>
        {server?.auth_enabled && (
          <button className="mt-2 text-graphite underline-offset-2 hover:text-ink hover:underline" onClick={disconnect}>
            Sign out
          </button>
        )}
      </div>
    </div>
  )
}

export default function Shell({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const location = useLocation()
  useEffect(() => setOpen(false), [location.pathname])

  return (
    <div className="flex min-h-screen">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-sheet focus:px-3 focus:py-2">
        Skip to content
      </a>
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 border-r border-rule bg-paper lg:block">
        <Rail />
      </aside>

      {/* small screens: a top bar and a sliding rail */}
      <div className="fixed inset-x-0 top-0 z-30 flex h-14 items-center justify-between border-b border-rule bg-paper/95 px-4 backdrop-blur lg:hidden">
        <Link to="/">
          <Wordmark />
        </Link>
        <button className="g-btn-quiet p-2" aria-label="Open menu" onClick={() => setOpen(true)}>
          <Menu size={20} />
        </button>
      </div>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-ink/25" onClick={() => setOpen(false)} aria-hidden />
          <aside className="relative h-full w-72 border-r border-rule bg-paper animate-[drawer_160ms_ease-out]">
            <button className="g-btn-quiet absolute right-2 top-3 p-2" aria-label="Close menu" onClick={() => setOpen(false)}>
              <X size={18} />
            </button>
            <Rail onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <main id="main" className="min-w-0 flex-1 pt-14 lg:pt-0">
        {children}
      </main>
    </div>
  )
}
