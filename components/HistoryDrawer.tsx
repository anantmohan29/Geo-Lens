import React, { useEffect, useState } from 'react';
import { HistoryItem, deleteInvestigation, listInvestigations } from '../lib/api';

interface Props {
  open: boolean;
  onClose: () => void;
  onReopen: (id: string) => void;
  refreshKey?: number;
}

const HistoryDrawer: React.FC<Props> = ({ open, onClose, onReopen, refreshKey }) => {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState('');

  const refresh = async () => {
    setLoading(true);
    setErr('');
    try {
      const r = await listInvestigations(50, 0);
      setItems(r.items);
      setTotal(r.total);
    } catch (e: any) {
      setErr(e?.message || String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) void refresh();
  }, [open, refreshKey]);

  const onDelete = async (id: string, label: string) => {
    if (!confirm(`Delete investigation "${label}"?\n\nThis cannot be undone.`)) return;
    try {
      await deleteInvestigation(id);
      setItems(prev => prev.filter(i => i.id !== id));
      setTotal(t => Math.max(0, t - 1));
    } catch (e: any) {
      alert(`Delete failed: ${e?.message || String(e)}`);
    }
  };

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex" onClick={onClose}>
      <div className="flex-1 bg-black/50" />
      <div
        className="w-96 bg-gray-900 border-l border-gray-700 h-full overflow-y-auto p-4"
        onClick={e => e.stopPropagation()}
      >
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="font-semibold">Investigation history</h2>
            <div className="text-[10px] text-gray-500">{total} stored on server</div>
          </div>
          <button onClick={onClose} className="text-gray-400 hover:text-white text-lg leading-none">×</button>
        </div>

        {loading && <div className="text-xs text-gray-500">Loading…</div>}
        {err && <div className="text-xs text-red-300 bg-red-500/10 border border-red-500/30 rounded p-2">{err}</div>}

        {!loading && !err && items.length === 0 && (
          <div className="text-xs text-gray-500">No investigations yet.</div>
        )}

        <div className="space-y-2">
          {items.map(e => {
            const label = e.top_label || '(no prediction)';
            const conf = e.top_confidence != null ? `${(e.top_confidence * 100).toFixed(1)}%` : '—';
            return (
              <div
                key={e.id}
                className="bg-gray-800 border border-gray-700 hover:border-indigo-500 rounded p-2 text-xs"
              >
                <button
                  onClick={() => onReopen(e.id)}
                  className="block w-full text-left"
                  title="Reopen this investigation"
                >
                  <div className="font-semibold truncate">{label}</div>
                  {e.top_lat != null && e.top_lon != null && (
                    <div className="text-gray-500 font-mono">
                      {e.top_lat.toFixed(3)}, {e.top_lon.toFixed(3)} · {conf}
                    </div>
                  )}
                  <div className="text-gray-500">
                    {new Date(e.created_at).toLocaleString()} · {e.processing_ms} ms · {e.n_predictions} preds
                  </div>
                </button>
                <div className="flex justify-end mt-1">
                  <button
                    onClick={() => onDelete(e.id, label)}
                    className="text-[10px] text-red-400 hover:text-red-300"
                  >
                    Delete
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export default HistoryDrawer;
