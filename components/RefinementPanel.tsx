import React, { useState } from 'react';
import { RefinementHints } from '../types';

interface Props {
  onRerun: (hints: RefinementHints) => void;
  disabled: boolean;
}

const RefinementPanel: React.FC<Props> = ({ onRerun, disabled }) => {
  const [country, setCountry] = useState('');
  const [region, setRegion] = useState('');
  const [lat, setLat] = useState('');
  const [lon, setLon] = useState('');
  const [radius, setRadius] = useState('');
  const [clues, setClues] = useState('');

  const submit = () => {
    const hints: RefinementHints = {
      suspected_country: country.trim() || null,
      suspected_region:  region.trim()  || null,
      approximate_lat:   lat.trim() ? Number(lat) : null,
      approximate_lon:   lon.trim() ? Number(lon) : null,
      search_radius_km:  radius.trim() ? Number(radius) : null,
      additional_clues:  clues.trim() || null,
    };
    onRerun(hints);
  };

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3 space-y-2 text-xs">
      <div className="grid grid-cols-2 gap-2">
        <input className="bg-gray-900 border border-gray-700 rounded px-2 py-1.5"
               placeholder="Country" value={country} onChange={e => setCountry(e.target.value)} />
        <input className="bg-gray-900 border border-gray-700 rounded px-2 py-1.5"
               placeholder="Region / state" value={region} onChange={e => setRegion(e.target.value)} />
        <input className="bg-gray-900 border border-gray-700 rounded px-2 py-1.5 font-mono"
               placeholder="Approx lat" value={lat} onChange={e => setLat(e.target.value)} />
        <input className="bg-gray-900 border border-gray-700 rounded px-2 py-1.5 font-mono"
               placeholder="Approx lon" value={lon} onChange={e => setLon(e.target.value)} />
        <input className="bg-gray-900 border border-gray-700 rounded px-2 py-1.5 col-span-2 font-mono"
               placeholder="Search radius km (needs lat+lon)" value={radius} onChange={e => setRadius(e.target.value)} />
      </div>
      <textarea className="w-full bg-gray-900 border border-gray-700 rounded px-2 py-1.5"
                rows={2} placeholder="Additional clues (free text)"
                value={clues} onChange={e => setClues(e.target.value)} />
      <button
        onClick={submit}
        disabled={disabled}
        className="w-full py-2 rounded bg-indigo-600 hover:bg-indigo-500 font-semibold disabled:opacity-40 disabled:cursor-not-allowed"
      >
        Re-run with hints
      </button>
    </div>
  );
};

export default RefinementPanel;
