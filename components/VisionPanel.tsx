import React from 'react';
import { VisionAnalysis } from '../types';

const VisionPanel: React.FC<{ v: VisionAnalysis }> = ({ v }) => {
  if (!v.ok) {
    return (
      <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3 text-xs text-red-300">
        Vision analysis unavailable: {v.error || 'unknown error'}
      </div>
    );
  }

  const fields: Array<[string, string | null | undefined]> = [
    ['Architecture', v.architectural_style],
    ['Vegetation', v.vegetation],
    ['Terrain', v.terrain],
    ['Climate', v.climate_indicators],
    ['Vehicles / traffic', v.vehicle_hints],
    ['Hemisphere', v.hemisphere_hint],
  ];
  const nonEmpty = fields.filter(([, val]) => val);

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3 text-xs space-y-2">
      {v.scene_description && <div className="text-gray-200">{v.scene_description}</div>}
      {nonEmpty.length > 0 && (
        <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
          {nonEmpty.map(([k, val]) => (
            <React.Fragment key={k}>
              <div className="text-gray-400">{k}</div>
              <div className="text-gray-200">{val}</div>
            </React.Fragment>
          ))}
        </div>
      )}
      {v.detected_languages.length > 0 && (
        <div>
          <div className="text-gray-400">Languages</div>
          <div className="flex flex-wrap gap-1 mt-1">
            {v.detected_languages.map(l => (
              <span key={l} className="px-2 py-0.5 bg-indigo-900/40 text-indigo-200 rounded text-[10px]">{l}</span>
            ))}
          </div>
        </div>
      )}
      {v.visible_text.length > 0 && (
        <div>
          <div className="text-gray-400">Visible text (OCR)</div>
          <ul className="list-disc list-inside text-gray-200 mt-1">
            {v.visible_text.map((t, i) => <li key={i} className="truncate">{t}</li>)}
          </ul>
        </div>
      )}
      {v.landmark_candidates.length > 0 && (
        <div>
          <div className="text-gray-400">Landmark candidates <span className="text-gray-500">(hypotheses, not predictions)</span></div>
          <div className="flex flex-wrap gap-1 mt-1">
            {v.landmark_candidates.map(l => (
              <span key={l} className="px-2 py-0.5 bg-purple-900/40 text-purple-200 rounded text-[10px]">{l}</span>
            ))}
          </div>
        </div>
      )}
      {v.reasoning && (
        <details className="text-gray-400">
          <summary className="cursor-pointer select-none">Reasoning</summary>
          <div className="mt-1 text-gray-300">{v.reasoning}</div>
        </details>
      )}
    </div>
  );
};

export default VisionPanel;
