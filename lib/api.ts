import { Investigation, RefinementHints, ShareResult } from '../types';

const API = ''; // same-origin via Vite proxy to :8000

export async function health(): Promise<{ ok: boolean; gemini_configured: boolean }> {
  const r = await fetch(`${API}/api/health`);
  return r.json();
}

export async function providers(): Promise<{
  geolocation: string[];
  vision: string[];
  geocoding: string[];
  osint: string[];
}> {
  const r = await fetch(`${API}/api/providers`);
  return r.json();
}

export async function investigate(
  image: File,
  opts: { top_k?: number; refinement?: RefinementHints } = {},
): Promise<Investigation> {
  const form = new FormData();
  form.append('image', image);
  form.append('top_k', String(opts.top_k ?? 10));
  const r = opts.refinement || {};
  if (r.suspected_country) form.append('suspected_country', r.suspected_country);
  if (r.suspected_region) form.append('suspected_region', r.suspected_region);
  if (r.approximate_lat !== undefined && r.approximate_lat !== null)
    form.append('approximate_lat', String(r.approximate_lat));
  if (r.approximate_lon !== undefined && r.approximate_lon !== null)
    form.append('approximate_lon', String(r.approximate_lon));
  if (r.search_radius_km !== undefined && r.search_radius_km !== null)
    form.append('search_radius_km', String(r.search_radius_km));
  if (r.additional_clues) form.append('additional_clues', r.additional_clues);

  const resp = await fetch(`${API}/api/investigate`, { method: 'POST', body: form });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
  return resp.json();
}

export async function shareImage(image: File): Promise<ShareResult> {
  const form = new FormData();
  form.append('image', image);
  const resp = await fetch(`${API}/api/share`, { method: 'POST', body: form });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
  return resp.json();
}

export interface HistoryItem {
  id: string;
  created_at: string;
  image_url: string;
  top_label: string | null;
  top_lat: number | null;
  top_lon: number | null;
  top_provider: string | null;
  top_confidence: number | null;
  processing_ms: number;
  n_predictions: number;
}

export async function listInvestigations(
  limit = 50,
  offset = 0,
): Promise<{ items: HistoryItem[]; total: number }> {
  const r = await fetch(`${API}/api/investigations?limit=${limit}&offset=${offset}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function getInvestigation(id: string): Promise<Investigation> {
  const r = await fetch(`${API}/api/investigations/${encodeURIComponent(id)}`);
  if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
  return r.json();
}

export async function deleteInvestigation(id: string): Promise<void> {
  const r = await fetch(`${API}/api/investigations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
}
