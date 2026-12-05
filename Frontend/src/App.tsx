import { lazy, Suspense, type ReactNode } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { useSession } from './lib/session'
import Shell, { Wordmark } from './components/Shell'
import { Loading, Problem } from './components/ui'
import Connect from './pages/Connect'
import Home from './pages/Home'
import Library from './pages/Library'
import KnowledgeBasePage from './pages/KnowledgeBase'
import Ask from './pages/Ask'
import History from './pages/History'
import KbSearch from './pages/KbSearch'
import Review from './pages/admin/Review'
import Keys from './pages/admin/Keys'
import Traces from './pages/admin/Traces'
import Users from './pages/admin/Users'
import Audit from './pages/admin/Audit'
import Account from './pages/Account'
import { WorkspacePage, Workspaces } from './pages/Workspaces'

// the research lab is admin-only and heavy (vis-network): load it on demand
const Lab = lazy(() => import('./pages/lab/LabRoutes'))
const KbMap = lazy(() => import('./pages/KbMap'))

function Splash({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen items-center justify-center bg-paper px-6">
      <div className="w-full max-w-md">
        <Wordmark className="mb-8" />
        {children}
      </div>
    </div>
  )
}

function NotFound() {
  return (
    <div className="mx-auto max-w-2xl px-6 py-16">
      <h1 className="font-read text-3xl font-semibold">Nothing here</h1>
      <p className="mt-2 text-graphite">This address does not match a page. Use the menu to find your way.</p>
    </div>
  )
}

function AdminOnly({ children }: { children: ReactNode }) {
  const { isAdmin } = useSession()
  if (!isAdmin)
    return (
      <div className="mx-auto max-w-2xl px-6 py-16">
        <h1 className="font-read text-3xl font-semibold">For admins</h1>
        <p className="mt-2 text-graphite">This page is for admins. Sign in with an admin account to open it.</p>
      </div>
    )
  return <>{children}</>
}

function DebugOnly({ children }: { children: ReactNode }) {
  const { me } = useSession()
  if (!me?.server.debug_routes)
    return (
      <div className="mx-auto max-w-2xl px-6 py-16">
        <h1 className="font-read text-3xl font-semibold">Traces are off on this server</h1>
        <p className="mt-2 text-graphite">Set ENABLE_DEBUG_ROUTES=true on the server to record and read answer traces.</p>
      </div>
    )
  return <>{children}</>
}

export default function App() {
  const { state, refresh } = useSession()
  const location = useLocation()

  if (state.phase === 'loading')
    return (
      <Splash>
        <Loading label="Connecting to the server" />
      </Splash>
    )
  if (state.phase === 'unreachable')
    return (
      <Splash>
        <h1 className="mb-3 font-read text-2xl font-semibold">The server is not answering</h1>
        <Problem error={{ status: 0, message: state.message }} onRetry={refresh} />
      </Splash>
    )
  if (state.phase === 'locked') {
    if (location.pathname !== '/connect') return <Navigate to="/connect" replace />
    return <Connect />
  }

  return (
    <Routes>
      <Route path="/connect" element={<Navigate to="/" replace />} />
      <Route
        path="/lab/*"
        element={
          <AdminOnly>
            <Suspense fallback={<Loading />}>
              <Lab />
            </Suspense>
          </AdminOnly>
        }
      />
      <Route
        path="*"
        element={
          <Shell>
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/library" element={<Library />} />
              <Route path="/kb/:kbId" element={<KnowledgeBasePage />} />
              <Route path="/kb/:kbId/ask" element={<Ask />} />
              <Route path="/kb/:kbId/ask/:convId" element={<Ask />} />
              <Route path="/history" element={<History />} />
              <Route
                path="/kb/:kbId/map"
                element={
                  <Suspense fallback={<Loading label="Loading the map" />}>
                    <KbMap />
                  </Suspense>
                }
              />
              <Route path="/kb/:kbId/search" element={<KbSearch />} />
              <Route path="/workspaces" element={<Workspaces />} />
              <Route path="/workspaces/:wsId" element={<WorkspacePage />} />
              <Route path="/account" element={<Account />} />
              <Route
                path="/admin/users"
                element={
                  <AdminOnly>
                    <Users />
                  </AdminOnly>
                }
              />
              <Route
                path="/admin/audit"
                element={
                  <AdminOnly>
                    <Audit />
                  </AdminOnly>
                }
              />
              <Route
                path="/admin/review"
                element={
                  <AdminOnly>
                    <Review />
                  </AdminOnly>
                }
              />
              <Route
                path="/admin/keys"
                element={
                  <AdminOnly>
                    <Keys />
                  </AdminOnly>
                }
              />
              <Route
                path="/admin/traces"
                element={
                  <AdminOnly>
                    <DebugOnly>
                      <Traces />
                    </DebugOnly>
                  </AdminOnly>
                }
              />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Shell>
        }
      />
    </Routes>
  )
}
