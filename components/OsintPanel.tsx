import React, { useState } from 'react';
import { shareImage } from '../lib/api';
import { ShareResult } from '../types';

interface Props {
  file: File | null;
}

const OsintPanel: React.FC<Props> = ({ file }) => {
  const [status, setStatus] = useState<'idle' | 'uploading' | 'done' | 'error'>('idle');
  const [result, setResult] = useState<ShareResult | null>(null);
  const [err, setErr] = useState<string>('');

  const onEnable = async () => {
    if (!file) return;
    if (!confirm(
      'This uploads your photo to an anonymous public host (0x0.st / catbox.moe / tmpfiles.org) ' +
      'so Google Lens, Yandex, Bing, and TinEye can fetch it. The image will be accessible by URL ' +
      'to anyone who has it, typically for 24 hours. Continue?'
    )) return;
    setStatus('uploading');
    setErr('');
    try {
      const r = await shareImage(file);
      setResult(r);
      setStatus('done');
    } catch (e: any) {
      setErr(e?.message || String(e));
      setStatus('error');
    }
  };

  const Btn: React.FC<{ href: string; label: string }> = ({ href, label }) => (
    <a href={href} target="_blank" rel="noopener"
       className="block text-center text-xs py-1.5 px-2 bg-gray-900 border border-gray-700 rounded hover:border-indigo-500 hover:bg-gray-800">
      {label}
    </a>
  );

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3 space-y-2 text-xs">
      <div className="text-gray-400">
        Opt-in reverse-image search. Uploads the photo to a public anonymous host, then opens each engine.
      </div>
      <button
        onClick={onEnable}
        disabled={!file || status === 'uploading'}
        className="w-full py-2 rounded bg-gray-700 hover:bg-gray-600 font-semibold disabled:opacity-40 disabled:cursor-not-allowed"
      >
        {status === 'idle'      && 'Enable reverse search'}
        {status === 'uploading' && 'Uploading…'}
        {status === 'done'      && 'Re-upload'}
        {status === 'error'     && 'Retry'}
      </button>
      {status === 'error' && <div className="text-red-400">{err}</div>}
      {result && (
        <>
          <div className="text-gray-400">
            Public URL (via {result.host}):{' '}
            <a href={result.url} target="_blank" rel="noopener" className="text-indigo-400 break-all">{result.url}</a>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <Btn href={result.reverse_search.google_lens}   label="Google Lens" />
            <Btn href={result.reverse_search.google_images} label="Google Images" />
            <Btn href={result.reverse_search.yandex}        label="Yandex" />
            <Btn href={result.reverse_search.bing}          label="Bing Visual" />
            <Btn href={result.reverse_search.tineye}        label="TinEye" />
            <button onClick={() => navigator.clipboard?.writeText(result.url)}
                    className="text-xs py-1.5 px-2 bg-gray-900 border border-gray-700 rounded hover:border-indigo-500">
              Copy URL
            </button>
          </div>
        </>
      )}
    </div>
  );
};

export default OsintPanel;
