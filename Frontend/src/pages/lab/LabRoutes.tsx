// The research lab (Phase 1-3 pages on the legacy endpoints), mounted at /lab.
import { Route, Routes } from 'react-router-dom'
import LabLayout from './LabLayout'
import Dashboard from './Dashboard'
import Nodes from './Nodes'
import Edges from './Edges'
import Search from './Search'
import PDFUpload from './PDFUpload'
import GraphView from './GraphView'
import RLM from './RLM'

export default function LabRoutes() {
  return (
    <LabLayout>
      <Routes>
        <Route index element={<Dashboard />} />
        <Route path="nodes" element={<Nodes />} />
        <Route path="edges" element={<Edges />} />
        <Route path="search" element={<Search />} />
        <Route path="pdf" element={<PDFUpload />} />
        <Route path="graph" element={<GraphView />} />
        <Route path="rlm" element={<RLM />} />
      </Routes>
    </LabLayout>
  )
}
