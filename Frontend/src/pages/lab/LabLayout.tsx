// Research lab: the Phase 1-3 pages, kept as they were, under /lab (admins only).
import { Link, useLocation } from 'react-router-dom'
import { Database, Search, FileText, Network, Home, Brain, ArrowLeft } from 'lucide-react'

interface LayoutProps {
  children: React.ReactNode
}

export default function Layout({ children }: LayoutProps) {
  const location = useLocation()

  const navItems = [
    { path: '/lab', label: 'Lab overview', icon: Home },
    { path: '/lab/nodes', label: 'Nodes', icon: Database },
    { path: '/lab/edges', label: 'Edges', icon: Network },
    { path: '/lab/search', label: 'Search', icon: Search },
    { path: '/lab/pdf', label: 'PDF upload', icon: FileText },
    { path: '/lab/graph', label: 'Graph view', icon: Network },
    { path: '/lab/rlm', label: 'RLM', icon: Brain },
  ]

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white shadow-sm">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex h-16 items-center justify-between">
            <div className="flex items-center space-x-3">
              <Database className="h-7 w-7 text-primary-600" />
              <h1 className="text-xl font-bold text-gray-900">Research lab</h1>
              <span className="text-sm text-gray-500">Phase 1–3 tools on the legacy endpoints</span>
            </div>
            <Link to="/" className="flex items-center gap-2 text-sm text-gray-700 hover:text-gray-900">
              <ArrowLeft className="h-4 w-4" /> Back to the app
            </Link>
          </div>
        </div>
      </header>

      <div className="flex">
        <aside className="min-h-[calc(100vh-4rem)] w-64 border-r border-gray-200 bg-white">
          <nav className="space-y-2 p-4">
            {navItems.map((item) => {
              const Icon = item.icon
              const isActive = location.pathname === item.path
              return (
                <Link
                  key={item.path}
                  to={item.path}
                  className={`flex items-center space-x-3 rounded-lg px-4 py-3 transition-colors ${
                    isActive ? 'bg-primary-50 font-medium text-primary-700' : 'text-gray-700 hover:bg-gray-50'
                  }`}
                >
                  <Icon className="h-5 w-5" />
                  <span>{item.label}</span>
                </Link>
              )
            })}
          </nav>
        </aside>

        <main className="flex-1 p-8">{children}</main>
      </div>
    </div>
  )
}
