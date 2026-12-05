// Who is signed in and what the server offers, from GET /v1/me.
// The UI shapes itself from it: admin pages, debug tools and the lab only appear when allowed, and
// changes to a knowledge base only when the caller's workspace role allows them (viewer < editor < owner).

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError, get, getKey, post, setKey, signInRequest, type KnowledgeBase, type Me, type WorkspaceRole } from './api'

type State = { phase: 'loading' } | { phase: 'ready'; me: Me } | { phase: 'locked'; reason?: string } | { phase: 'unreachable'; message: string }

interface Session {
  state: State
  me: Me | null
  isAdmin: boolean
  connect: (key: string) => Promise<void>
  signIn: (email: string, password: string) => Promise<void>
  signUp: (email: string, name: string, password: string) => Promise<void>
  disconnect: () => void
  /** the caller's role in a workspace; admins are owners everywhere */
  roleIn: (workspaceId?: string | null) => WorkspaceRole | null
  /** whether the caller's role allows `need` on this knowledge base */
  can: (kb: Pick<KnowledgeBase, 'workspace_id'> | null | undefined, need: WorkspaceRole) => boolean
  refresh: () => void
  kbId: string | null
  setKbId: (id: string | null) => void
}

const Ctx = createContext<Session | null>(null)
const KB_STORE = 'gloss.kb'
const RANK: Record<WorkspaceRole, number> = { viewer: 0, editor: 1, owner: 2 }

export function SessionProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>({ phase: 'loading' })
  const [kbId, setKbState] = useState<string | null>(() => localStorage.getItem(KB_STORE))
  const client = useQueryClient()

  const load = useCallback(async () => {
    try {
      const me = await get<Me>('/v1/me')
      setState({ phase: 'ready', me })
    } catch (e) {
      const err = e as ApiError
      if (err.status === 401) setState({ phase: 'locked', reason: getKey() ? err.message : undefined })
      else setState({ phase: 'unreachable', message: err.message })
    }
  }, [])

  useEffect(() => {
    load()
  }, [load])

  // any later 401 (session ended or key revoked while the app is open) sends the user back to sign in
  useEffect(() => {
    const onLocked = () =>
      setState((prev) => ({
        phase: 'locked',
        reason:
          prev.phase === 'ready' && prev.me.kind === 'session'
            ? 'Your session has ended. Sign in again.'
            : 'This key is no longer accepted. Sign in, or use another key.',
      }))
    window.addEventListener('gloss:locked', onLocked)
    return () => window.removeEventListener('gloss:locked', onLocked)
  }, [])

  const connect = useCallback(
    async (key: string) => {
      const previous = getKey()
      setKey(key.trim())
      try {
        const me = await get<Me>('/v1/me')
        client.clear()
        setState({ phase: 'ready', me })
      } catch (e) {
        setKey(previous)
        throw e
      }
    },
    [client],
  )

  const signIn = useCallback(
    async (email: string, password: string) => {
      const out = await signInRequest('/v1/auth/login', { email: email.trim(), password })
      await connect(out.token)
    },
    [connect],
  )

  const signUp = useCallback(
    async (email: string, name: string, password: string) => {
      const out = await signInRequest('/v1/auth/register', { email: email.trim(), name: name.trim(), password })
      await connect(out.token)
    },
    [connect],
  )

  const disconnect = useCallback(async () => {
    // a session is ended on the server too; a key stays valid (revoke it under Account)
    if (state.phase === 'ready' && state.me.kind === 'session') await post('/v1/auth/logout').catch(() => undefined)
    setKey('')
    client.clear()
    setState({ phase: 'locked' })
    load()
  }, [client, load, state])

  const setKbId = useCallback((id: string | null) => {
    if (id) localStorage.setItem(KB_STORE, id)
    else localStorage.removeItem(KB_STORE)
    setKbState(id)
  }, [])

  const me = state.phase === 'ready' ? state.me : null
  const roleIn = useCallback(
    (workspaceId?: string | null): WorkspaceRole | null => {
      if (!me || !workspaceId) return null
      if (me.role === 'admin') return 'owner'
      return me.workspaces.find((w) => w.id === workspaceId)?.role ?? null
    },
    [me],
  )
  const can = useCallback(
    (kb: Pick<KnowledgeBase, 'workspace_id'> | null | undefined, need: WorkspaceRole) => {
      const role = roleIn(kb?.workspace_id)
      return !!role && RANK[role] >= RANK[need]
    },
    [roleIn],
  )
  return (
    <Ctx.Provider value={{ state, me, isAdmin: me?.role === 'admin', connect, signIn, signUp, disconnect, roleIn, can, refresh: load, kbId, setKbId }}>
      {children}
    </Ctx.Provider>
  )
}

export function useSession(): Session {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useSession outside SessionProvider')
  return ctx
}
