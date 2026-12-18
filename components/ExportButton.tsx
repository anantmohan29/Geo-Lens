import React from 'react';
import { Investigation } from '../types';

const ExportButton: React.FC<{ inv: Investigation | null }> = ({ inv }) => {
  const onClick = () => {
    if (!inv) return;
    const blob = new Blob([JSON.stringify(inv, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `investigation-${inv.id}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };
  return (
    <button
      onClick={onClick}
      disabled={!inv}
      className="text-xs px-3 py-1.5 bg-gray-800 border border-gray-700 hover:border-indigo-500 rounded disabled:opacity-40 disabled:cursor-not-allowed"
      title="Download the full investigation as JSON"
    >
      Export JSON
    </button>
  );
};

export default ExportButton;
