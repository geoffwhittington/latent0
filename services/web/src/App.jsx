import React from 'react';
import { BrowserRouter, Navigate, Route, Routes, useParams } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import { DeploymentProvider, useDeployment } from './context/DeploymentContext';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import HomePage from './pages/HomePage';
import StatsPage from './pages/StatsPage';
import ModelsPage from './pages/ModelsPage';
import ModelDetailPage from './pages/ModelDetailPage';
import DocsPage from './pages/DocsPage';
import PoolsPage from './pages/PoolsPage';
import CreatePoolPage from './pages/CreatePoolPage';
import CliPage from './pages/CliPage';
import DesktopPage from './pages/DesktopPage';
import HarnessesPage from './pages/HarnessesPage';
import DevelopersPage from './pages/DevelopersPage';
import CommunityPage from './pages/CommunityPage';
import ContributeAuthorizePage from './pages/ContributeAuthorizePage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import VerifyMagicLinkPage from './pages/VerifyMagicLinkPage';
import WorkerDetailPage from './pages/WorkerDetailPage';
import SettingsPage from './pages/SettingsPage';
import PlaygroundPage from './pages/PlaygroundPage';
import TryPage from './pages/TryPage';
import RunExecutionPage from './pages/RunExecutionPage';
import SelfHostedPage from './pages/SelfHostedPage';
import HowToRunPage from './pages/HowToRunPage';
import BenchmarksPage from './pages/BenchmarksPage';
import SecurityTrustPage from './pages/SecurityTrustPage';
import WorkerSecurityPage from './pages/WorkerSecurityPage';
import FaqPage from './pages/FaqPage';
import PrivacyPage from './pages/PrivacyPage';
import TermsPage from './pages/TermsPage';

function ProtectedRoute({ children }) {
  const { isAuthenticated, loading } = useAuth();
  const { isLocal, isDesktop } = useDeployment();
  if (isLocal || isDesktop) {
    return children;
  }
  if (loading) {
    return (
      <section className="section">
        <div className="container">Loading session...</div>
      </section>
    );
  }
  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }
  return children;
}

function PoolStatsRedirect() {
  const { slug } = useParams();
  return <Navigate to={`/dashboard/pools/${encodeURIComponent(slug || 'personal')}?tab=stats`} replace />;
}

function ContributeSlugRedirect() {
  const { slug } = useParams();
  return <Navigate to={`/pools/${encodeURIComponent(slug || '')}`} replace />;
}

function AppRoutes() {
  const { isHosted, isLocal, isDesktop, selectedPoolSlug } = useDeployment();
  const localMode = isLocal || isDesktop;

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar />
      <main style={{ flex: 1 }}>
        <Routes>
          {/* Homepage: Hosted opens marketing landing page; Local/Desktop opens Pools Workspace directly */}
          <Route path="/" element={localMode ? <PoolsPage /> : <HomePage />} />

          {/* Stats: Public anonymous blocks on hosted; integrated pool Stats tab in local mode */}
          <Route
            path="/stats"
            element={
              localMode ? (
                <Navigate to={`/dashboard/pools/${encodeURIComponent(selectedPoolSlug || 'personal')}?tab=stats`} replace />
              ) : (
                <StatsPage />
              )
            }
          />
          <Route path="/network" element={<Navigate to="/stats" replace />} />
          <Route path="/pools/:slug/stats" element={<PoolStatsRedirect />} />

          {/* Hosted public pages */}
          {isHosted && (
            <>
              <Route path="/models" element={<ModelsPage />} />
              <Route path="/models/:slug" element={<ModelDetailPage />} />
              <Route path="/try" element={<TryPage />} />
              <Route path="/run" element={<RunExecutionPage />} />
              <Route path="/benchmarks" element={<BenchmarksPage />} />
              <Route path="/benchmark" element={<BenchmarksPage />} />
              <Route path="/security" element={<SecurityTrustPage />} />
              <Route path="/worker-security" element={<WorkerSecurityPage />} />
              <Route path="/faq" element={<FaqPage />} />
              <Route path="/install" element={<HowToRunPage />} />
              <Route path="/how-to-run" element={<Navigate to="/install" replace />} />
              <Route path="/self-hosted" element={<SelfHostedPage />} />
              <Route path="/docs" element={<DocsPage />} />
              <Route path="/pricing" element={<Navigate to="/#pricing" replace />} />
              <Route path="/cli" element={<CliPage />} />
              <Route path="/desktop" element={<DesktopPage />} />
              <Route path="/harnesses" element={<HarnessesPage />} />
              <Route path="/developers" element={<DevelopersPage />} />
              <Route path="/community" element={<CommunityPage />} />
              <Route path="/pools" element={<ContributeAuthorizePage />} />
              <Route path="/pools/:slug" element={<ContributeAuthorizePage />} />
              <Route path="/contribute" element={<Navigate to="/pools" replace />} />
              <Route path="/contribute/:slug" element={<ContributeSlugRedirect />} />
              <Route path="/privacy" element={<PrivacyPage />} />
              <Route path="/terms" element={<TermsPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/register" element={<RegisterPage />} />
              <Route path="/auth/verify" element={<VerifyMagicLinkPage />} />
            </>
          )}

          {/* Pool-First Dashboard: Pools ARE the workspace */}
          <Route path="/dashboard" element={<ProtectedRoute><PoolsPage /></ProtectedRoute>} />
          <Route path="/dashboard/pools" element={<ProtectedRoute><PoolsPage /></ProtectedRoute>} />
          <Route path="/dashboard/pools/new" element={<ProtectedRoute><CreatePoolPage /></ProtectedRoute>} />
          <Route path="/dashboard/pools/:slug" element={<ProtectedRoute><PoolsPage /></ProtectedRoute>} />
          <Route path="/dashboard/workers/:id" element={<ProtectedRoute><WorkerDetailPage /></ProtectedRoute>} />
          <Route path="/dashboard/settings" element={<ProtectedRoute><SettingsPage /></ProtectedRoute>} />
          <Route path="/playground" element={<ProtectedRoute><PlaygroundPage /></ProtectedRoute>} />

          {/* Legacy scattered dashboard tabs redirect into the Pool workspace */}
          <Route path="/dashboard/models" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard/earnings" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard/workers" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard/groups" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard/groups/:id" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard/tokens" element={<Navigate to="/dashboard" replace />} />

          <Route path="*" element={<Navigate to={localMode ? '/dashboard' : '/'} replace />} />
        </Routes>
      </main>
      {isHosted && <Footer />}
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <DeploymentProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </DeploymentProvider>
    </AuthProvider>
  );
}
