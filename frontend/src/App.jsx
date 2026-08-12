import { NavLink, Route, Routes } from "react-router-dom";
import DashboardHome from "./pages/DashboardHome";
import CouplingExplorer from "./pages/CouplingExplorer";
import AblationViewer from "./pages/AblationViewer";
import TrainingDiagnostics from "./pages/TrainingDiagnostics";

const TABS = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/coupling", label: "Coupling Explorer" },
  { to: "/ablations", label: "Ablations" },
  { to: "/training", label: "Training Diagnostics" },
];

export default function App() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>MAO Pathology</h1>
        <p className="subtitle">
          Every number and image on this page is a live read from the Phase 8 backend (real results/tables/,
          results/logs/, or live model inference) -- nothing here is hardcoded or precomputed for display.
        </p>
      </header>

      <nav className="tabs">
        {TABS.map((tab) => (
          <NavLink key={tab.to} to={tab.to} end={tab.end} className={({ isActive }) => (isActive ? "active" : "")}>
            {tab.label}
          </NavLink>
        ))}
      </nav>

      <Routes>
        <Route path="/" element={<DashboardHome />} />
        <Route path="/coupling" element={<CouplingExplorer />} />
        <Route path="/ablations" element={<AblationViewer />} />
        <Route path="/training" element={<TrainingDiagnostics />} />
      </Routes>
    </div>
  );
}
