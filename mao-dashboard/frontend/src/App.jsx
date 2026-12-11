import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import PathologyCockpit from './pages/PathologyCockpit';
import DifferentialDiagnosis from './pages/DifferentialDiagnosis';
import DigitalConsult from './pages/DigitalConsult';
import BipartiteInspector from './pages/BipartiteInspector';
import ProjectOverview from './pages/ProjectOverview';
import DatasetPage from './pages/DatasetPage';
import EmbeddingSpace from './pages/EmbeddingSpace';
import TrainingDashboard from './pages/TrainingDashboard';
import ResultsAnalysis from './pages/ResultsAnalysis';
import ResearchSummary from './pages/ResearchSummary';
import { Microscope, Brain, Database, LineChart, Award, FileSearch, Stethoscope, Users, Network } from 'lucide-react';

function Navigation() {
  const location = useLocation();

  const links = [
    { to: "/", label: "Pathology Cockpit", icon: Microscope, primary: true },
    { to: "/differential", label: "Zero-Shot Diagnosis", icon: Stethoscope, badge: "PRISM" },
    { to: "/consult", label: "Digital Consult", icon: Users, badge: "PathChat DX" },
    { to: "/bipartite", label: "OT Sandbox & Stroma", icon: Network, badge: "NeurIPS" },
    { to: "/overview", label: "Overview", icon: Brain },
    { to: "/dataset", label: "Dataset & Cases", icon: Database },
    { to: "/embeddings", label: "Latent Space", icon: FileSearch },
    { to: "/training", label: "Training Loss", icon: LineChart },
    { to: "/results", label: "Ablations & Metrics", icon: Award },
    { to: "/summary", label: "Paper Summary", icon: Award },
  ];

  return (
    <nav className="border-b border-slate-700 bg-slate-900/90 backdrop-blur sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          <div className="flex items-center space-x-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Microscope className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="font-bold text-lg text-white leading-tight">
                MAO Pathology
              </div>
              <div className="text-[10px] text-slate-400 font-mono tracking-wider">
                OPTIMAL TRANSPORT WSI-REPORT ALIGNMENT
              </div>
            </div>
          </div>

          <div className="hidden md:flex items-center space-x-1">
            {links.map((link) => {
              const Icon = link.icon;
              const isActive = location.pathname === link.to;
              return (
                <Link
                  key={link.to}
                  to={link.to}
                  className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
                    isActive
                      ? link.primary
                        ? 'bg-blue-600 text-white shadow-md shadow-blue-600/30'
                        : 'bg-slate-800 text-blue-400 border border-slate-700'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{link.label}</span>
                  {link.badge && (
                    <span className="text-[9px] px-1.5 py-0.2 rounded font-bold uppercase tracking-wider bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 ml-0.5">
                      {link.badge}
                    </span>
                  )}
                </Link>
              );
            })}
          </div>
        </div>
      </div>
    </nav>
  );
}

function App() {
  return (
    <Router>
      <div className="min-h-screen bg-slate-950 text-slate-200 font-sans flex flex-col">
        <Navigation />
        <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8">
          <Routes>
            <Route path="/" element={<PathologyCockpit />} />
            <Route path="/cockpit" element={<PathologyCockpit />} />
            <Route path="/differential" element={<DifferentialDiagnosis />} />
            <Route path="/consult" element={<DigitalConsult />} />
            <Route path="/bipartite" element={<BipartiteInspector />} />
            <Route path="/overview" element={<ProjectOverview />} />
            <Route path="/dataset" element={<DatasetPage />} />
            <Route path="/embeddings" element={<EmbeddingSpace />} />
            <Route path="/training" element={<TrainingDashboard />} />
            <Route path="/results" element={<ResultsAnalysis />} />
            <Route path="/summary" element={<ResearchSummary />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;
