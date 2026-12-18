import React from 'react';
import { Evidence } from '../types';

const kindBadge: Record<Evidence['kind'], { label: string; cls: string }> = {
  exif_gps:           { label: 'EXIF GPS',  cls: 'bg-amber-900/40 text-amber-200' },
  landmark_match:     { label: 'Landmark',  cls: 'bg-purple-900/40 text-purple-200' },
  vision_observation: { label: 'Vision',    cls: 'bg-indigo-900/40 text-indigo-200' },
};

const EvidencePanel: React.FC<{ items: Evidence[] }> = ({ items }) => {
  if (!items.length) {
    return <div className="text-xs text-gray-400">No evidence collected.</div>;
  }
  return (
    <div className="space-y-1.5">
      {items.map((e, i) => {
        const b = kindBadge[e.kind];
        return (
          <div key={i} className="bg-gray-800/60 border border-gray-700 rounded p-2 text-xs">
            <div className="flex items-center gap-2">
              <span className={`px-1.5 py-0.5 rounded text-[9px] font-semibold ${b.cls}`}>{b.label}</span>
              <span className="text-gray-200 font-medium truncate flex-1">{e.label}</span>
              <span className="text-gray-500 text-[10px]">{Math.round(e.confidence * 100)}%</span>
            </div>
            {e.detail && <div className="text-gray-400 text-[11px] mt-1">{e.detail}</div>}
          </div>
        );
      })}
    </div>
  );
};

export default EvidencePanel;
