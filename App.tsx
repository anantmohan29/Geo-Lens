import React, { useCallback, useEffect, useState } from 'react';
import { Investigation, RefinementHints } from './types';
import { getInvestigation, investigate, providers as fetchProviders } from './lib/api';

import UploadPanel from './components/UploadPanel';
import MetadataPanel from './components/MetadataPanel';
import VisionPanel from './components/VisionPanel';
import CandidateList from './components/CandidateList';
import EvidencePanel from './components/EvidencePanel';
import MapCanvas from './components/MapCanvas';
import OsintPanel from './components/OsintPanel';
import RefinementPanel from './components/RefinementPanel';
import HistoryDrawer from './components/HistoryDrawer';
import ExportButton from './components/ExportButton';

type Providers = { geolocation: string[]; vision: string[]; geocoding: string[]; osint: string[] };

const Section: React.FC<{ title: string; count?: number; children: React.ReactNode }> = ({ title, count, children }) => (
  <div>
    <div className="text-[10px] font-semibold uppercase tracking-wider text-gray-400 mb-1.5 pb-1 border-b border-gray-800 flex items-center justify-between">
      <span>{title}</span>
      {count !== undefined && <span className="text-gray-500">{count}</span>}
    </div>
    {children}
  </div>
);

const App: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [inv, setInv] = useState<Investigation | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');
  const [prov, setProv] = useState<Providers | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyRefresh, setHistoryRefresh] = useState(0);

  useEffect(() => { fetchProviders().then(setProv).catch(() => {}); }, []);

  const run = useCallback(async (hints?: RefinementHints) => {
    if (!file) return;
    setLoading(true);
    setErr('');
    try {
      const i = await investigate(file, { top_k: 10, refinement: hints });
      setInv(i);
      setSelectedIdx(i.predictions.length ? 0 : null);
      setHistoryRefresh(x => x + 1);
    } catch (e: any) {
      setErr(e?.message || String(e));
    } finally {
      setLoading(false);
    }
  }, [file]);

  const reopen = useCallback(async (id: string) => {
    setLoading(true);
    setErr('');
    try {
      const i = await getInvestigation(id);
      setFile(null);
      setInv(i);
      setSelectedIdx(i.predictions.length ? 0 : null);
      setHistoryOpen(false);
    } catch (e: any) {
      setErr(`Reopen failed: ${e?.message || String(e)}`);
    } finally {
      setLoading(false);
    }
  }, []);

  return (
    <div className="h-screen w-screen grid grid-cols-[420px_1fr] text-gray-100 bg-gray-950">
      {/* Sidebar */}
      <aside className="border-r border-gray-800 overflow-y-auto">
        <header className="p-4 border-b border-gray-800 flex items-center justify-between sticky top-0 bg-gray-950 z-10">
          <div className="flex items-center gap-2">
            <div className="w-2.5 h-2.5 rounded-full bg-gradient-to-br from-indigo-400 to-purple-500 shadow-[0_0_8px] shadow-indigo-500" />
            <h1 className="font-semibold tracking-wider">GeoLens</h1>
          </div>
          <div className="flex items-center gap-1.5">
            <ExportButton inv={inv} />
            <button onClick={() => setHistoryOpen(true)}
                    className="text-xs px-3 py-1.5 bg-gray-800 border border-gray-700 hover:border-indigo-500 rounded">
              History
            </button>
          </div>
        </header>

        <div className="p-4 space-y-4">
          <UploadPanel file={file} onFileChosen={setFile} onAnalyze={() => run()} loading={loading} />

          {err && <div className="text-xs text-red-300 bg-red-500/10 border border-red-500/30 rounded p-2">{err}</div>}

          {inv && (
            <>
              <div className="text-[11px] text-gray-500">
                Analysis took {inv.processing_ms} ms · {inv.predictions.length} candidates
                {prov && (
                  <> · Models: {[
                    ...prov.geolocation,
                    ...prov.vision.map(v => `${v} vision`),
                  ].join(', ')}</>
                )}
              </div>

              {inv.top_candidate && (
                <Section title="Top match">
                  <div className="bg-gray-800/70 border border-indigo-500/50 rounded-lg p-3">
                    <div className="font-semibold text-base">
                      {inv.top_candidate.place?.city || inv.top_candidate.place?.state || '(unknown locality)'}
                    </div>
                    <div className="text-xs text-gray-400">
                      {[inv.top_candidate.place?.state, inv.top_candidate.place?.country].filter(Boolean).join(', ')}
                    </div>
                    <div className="text-[10px] text-gray-500 font-mono mt-1">
                      {inv.top_candidate.lat.toFixed(5)}, {inv.top_candidate.lon.toFixed(5)} · via {inv.top_candidate.provider}
                    </div>
                    <div className="inline-block mt-2 px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-200 text-[10px] font-semibold">
                      {(inv.top_candidate.confidence * 100).toFixed(2)}% confidence
                    </div>
                  </div>
                </Section>
              )}

              <Section title="Candidates" count={inv.predictions.length}>
                <CandidateList predictions={inv.predictions} selectedIdx={selectedIdx} onSelect={setSelectedIdx} />
              </Section>

              <Section title="Visual analysis">
                <VisionPanel v={inv.vision} />
              </Section>

              <Section title="Evidence" count={inv.evidence.length}>
                <EvidencePanel items={inv.evidence} />
              </Section>

              <Section title="EXIF metadata">
                <MetadataPanel md={inv.metadata} />
              </Section>

              <Section title="Refine search">
                <RefinementPanel onRerun={run} disabled={loading} />
              </Section>

              <Section title="OSINT · reverse image search">
                <OsintPanel file={file} />
              </Section>

              {inv.notes.length > 0 && (
                <Section title="Notes">
                  <ul className="list-disc list-inside text-xs text-gray-400 space-y-1">
                    {inv.notes.map((n, i) => <li key={i}>{n}</li>)}
                  </ul>
                </Section>
              )}
            </>
          )}
        </div>
      </aside>

      {/* Map */}
      <main className="relative">
        {inv ? (
          <MapCanvas
            predictions={inv.predictions}
            selectedIdx={selectedIdx}
            exif={inv.metadata}
            onSelect={setSelectedIdx}
          />
        ) : (
          <div className="h-full flex items-center justify-center text-gray-500 text-sm">
            Upload a photograph to start an investigation.
          </div>
        )}
      </main>

      <HistoryDrawer
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        onReopen={reopen}
        refreshKey={historyRefresh}
      />
    </div>
  );
};

export default App;
