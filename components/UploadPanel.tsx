import React, { useRef, useState, useCallback, useEffect } from 'react';

interface Props {
  onFileChosen: (file: File) => void;
  onAnalyze: () => void;
  file: File | null;
  loading: boolean;
}

const UploadPanel: React.FC<Props> = ({ onFileChosen, onAnalyze, file, loading }) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [preview, setPreview] = useState<string>('');
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) onFileChosen(f);
  }, [onFileChosen]);

  return (
    <div>
      <label
        className={`block border-2 border-dashed rounded-lg p-4 text-center cursor-pointer transition-colors ${
          dragging ? 'border-indigo-500 bg-indigo-500/10' : 'border-gray-600 hover:border-indigo-500'
        }`}
        onDragEnter={(e) => { e.preventDefault(); setDragging(true); }}
        onDragOver={(e) => { e.preventDefault(); }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => e.target.files?.[0] && onFileChosen(e.target.files[0])}
        />
        {preview ? (
          <img src={preview} alt="preview" className="max-h-48 mx-auto rounded" />
        ) : (
          <>
            <div className="text-sm text-gray-300">Drop a photo here, or click to choose</div>
            <div className="text-xs text-gray-500 mt-1">JPEG, PNG · stays local until you opt into OSINT share</div>
          </>
        )}
        {file && <div className="text-xs text-gray-400 mt-2 truncate">{file.name} · {(file.size/1024).toFixed(0)} KB</div>}
      </label>

      <div className="flex gap-2 mt-3">
        <button
          onClick={onAnalyze}
          disabled={!file || loading}
          className="flex-1 py-2.5 rounded bg-gradient-to-r from-indigo-500 to-purple-500 font-semibold text-sm disabled:opacity-40 disabled:cursor-not-allowed hover:brightness-110 transition"
        >
          {loading ? 'Analyzing…' : 'Analyze photograph'}
        </button>
      </div>
    </div>
  );
};

export default UploadPanel;
