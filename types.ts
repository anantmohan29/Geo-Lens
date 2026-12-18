// Mirrors backend/models/schemas.py — kept in sync by hand.

export interface RefinementHints {
  suspected_country?: string | null;
  suspected_region?: string | null;
  approximate_lat?: number | null;
  approximate_lon?: number | null;
  search_radius_km?: number | null;
  additional_clues?: string | null;
}

export interface ExifMetadata {
  camera_make?: string | null;
  camera_model?: string | null;
  lens_model?: string | null;
  software?: string | null;
  datetime_original?: string | null;
  datetime?: string | null;
  width?: number | null;
  height?: number | null;
  orientation?: number | null;
  gps_lat?: number | null;
  gps_lon?: number | null;
  gps_altitude?: number | null;
  raw_tags_count: number;
}

export interface VisionAnalysis {
  scene_description: string;
  detected_languages: string[];
  visible_text: string[];
  architectural_style?: string | null;
  vegetation?: string | null;
  terrain?: string | null;
  climate_indicators?: string | null;
  vehicle_hints?: string | null;
  landmark_candidates: string[];
  hemisphere_hint?: string | null;
  reasoning: string;
  provider: string;
  model: string;
  ok: boolean;
  error?: string | null;
}

export interface Place {
  city?: string;
  state?: string;
  country?: string;
  country_code?: string;
  display_name?: string;
}

export interface GeoPrediction {
  lat: number;
  lon: number;
  confidence: number;
  provider: string;       // "geoclip" | "exif" | "landmark:<name>"
  rank: number;
  place?: Place | null;
}

export interface Evidence {
  kind: 'exif_gps' | 'landmark_match' | 'vision_observation';
  label: string;
  detail: string;
  lat?: number | null;
  lon?: number | null;
  confidence: number;
}

export interface Investigation {
  id: string;
  created_at: string;
  image_url: string;
  image_width?: number | null;
  image_height?: number | null;
  metadata: ExifMetadata;
  vision: VisionAnalysis;
  predictions: GeoPrediction[];
  evidence: Evidence[];
  top_candidate?: GeoPrediction | null;
  refinement?: RefinementHints | null;
  processing_ms: number;
  notes: string[];
}

export interface ShareResult {
  url: string;
  host: string;
  reverse_search: Record<string, string>;
  attempts: { host: string; ok: boolean }[];
}
