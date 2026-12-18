import React from 'react';
import { GeoPrediction } from '../types';

interface Props {
  predictions: GeoPrediction[];
  selectedIdx: number | null;
  onSelect: (idx: number) => void;
}

const providerLabel = (p: string): string => {
  if (p === 'geoclip') return 'GeoCLIP';
  if (p === 'exif') return 'EXIF';
  if (p.startsWith('landmark:')) return `Landmark · ${p.slice(9)}`;
  return p;
};

const CandidateList: React.FC<Props> = ({ predictions, selectedIdx, onSelect }) => {
  if (!predictions.length) {
    return <div className="text-xs text-gray-400">No predictions.</div>;
  }
  const topConf = predictions[0].confidence || 1;
  return (
    <div className="space-y-1.5">
      {predictions.map((p, i) => {
        const place = p.place || {};
        const label = place.city || place.state || place.country || '—';
        const cc = place.country_code ? ` · ${place.country_code}` : '';
        const barPct = Math.max(2, Math.min(100, (p.confidence / topConf) * 100));
        return (
          <button
            key={i}
            onClick={() => onSelect(i)}
            className={`w-full text-left grid grid-cols-[28px_1fr_auto] gap-2 items-center px-2.5 py-2 rounded border text-xs ${
              selectedIdx === i ? 'border-indigo-500 bg-indigo-500/10' : 'border-gray-700 bg-gray-800/60 hover:border-indigo-500'
            }`}
          >
            <div className="text-gray-400 font-bold text-center">#{i + 1}</div>
            <div className="min-w-0">
              <div className="truncate">{label}{cc}</div>
              <div className="text-[10px] text-gray-500 font-mono">
                {p.lat.toFixed(3)}, {p.lon.toFixed(3)} · {providerLabel(p.provider)}
              </div>
            </div>
            <div className="text-right">
              <div className="text-[10px] text-gray-400">{(p.confidence * 100).toFixed(2)}%</div>
              <div className="w-14 h-1 bg-gray-700 rounded mt-0.5 overflow-hidden">
                <div className="h-full bg-gradient-to-r from-indigo-500 to-purple-500" style={{ width: `${barPct}%` }} />
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );
};

export default CandidateList;
