// Who is connected and what the server offers, from GET /v1/me.
// The UI shapes itself from it: admin pages, debug tools and the lab only appear when allowed.

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError, get, getKey, setKey, type Me } from './api'

type State =
  | { phase: 'loading' }
  | { phase: 'ready'; me: Me }
  | { phase: 'locked'; reason?: string }
  | { phase: 'unreachable'; message: string }

interface Session {
  state: State
  me: Me | null
  isAdmin: boolean
  connect: (key: string) => Promise<void>
  disconnect: () => void
  refresh: () => void
  kbId: string | null
  setKbId: (id: string | null) => void
}

const Ctx = createContext<Session | null>(null)
const KB_STORE = 'gloss.kb'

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

  // any later 401 (key revoked while the app is open) sends the user back to connect
  useEffect(() => {
    const onLocked = () => setState({ phase: 'locked', reason: 'This key is no longer accepted. Connect with another key.' })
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

  const disconnect = useCallback(() => {
    setKey('')
    client.clear()
    setState({ phase: 'locked' })
    load()
  }, [client, load])

  const setKbId = useCallback((id: string | null) => {
    if (id) localStorage.setItem(KB_STORE, id)
    else localStorage.removeItem(KB_STORE)
    setKbState(id)
  }, [])

  const me = state.phase === 'ready' ? state.me : null
  return (
    <Ctx.Provider
      value={{ state, me, isAdmin: me?.role === 'admin', connect, disconnect, refresh: load, kbId, setKbId }}
    >
      {children}
    </Ctx.Provider>
  )
}

export function useSession(): Session {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useSession outside SessionProvider')
  return ctx
}
