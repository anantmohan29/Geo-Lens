import React, { useEffect, useRef } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap, LayersControl } from 'react-leaflet';
import L from 'leaflet';
import { GeoPrediction, ExifMetadata } from '../types';

interface Props {
  predictions: GeoPrediction[];
  selectedIdx: number | null;
  exif: ExifMetadata;
  onSelect: (idx: number) => void;
}

const numberedIcon = (n: number, selected: boolean, provider: string) => {
  const cls = `numbered-marker ${selected ? 'selected' : ''} ${provider === 'exif' ? 'exif' : ''}`;
  return L.divIcon({
    className: '',
    html: `<div class="${cls}">${n}</div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
  });
};

const FitBounds: React.FC<{ preds: GeoPrediction[]; selectedIdx: number | null }> = ({ preds, selectedIdx }) => {
  const map = useMap();
  const firstFit = useRef(false);
  useEffect(() => {
    if (selectedIdx !== null && preds[selectedIdx]) {
      const p = preds[selectedIdx];
      map.setView([p.lat, p.lon], 8, { animate: true });
      return;
    }
    if (!preds.length) return;
    if (firstFit.current) return;
    const bounds = L.latLngBounds(preds.map(p => [p.lat, p.lon] as [number, number]));
    map.fitBounds(bounds, { padding: [60, 60], maxZoom: 6 });
    firstFit.current = true;
  }, [preds, selectedIdx, map]);
  return null;
};

const MapCanvas: React.FC<Props> = ({ predictions, selectedIdx, exif, onSelect }) => {
  return (
    <MapContainer
      key={predictions.map(p => `${p.lat},${p.lon}`).join('|') || 'empty'}
      center={[20, 10]}
      zoom={2}
      className="h-full w-full rounded-lg"
      worldCopyJump
    >
      <LayersControl position="topright">
        <LayersControl.BaseLayer checked name="Dark">
          <TileLayer
            attribution='Tiles &copy; Esri'
            url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
            maxZoom={16}
          />
        </LayersControl.BaseLayer>
        <LayersControl.BaseLayer name="OpenStreetMap">
          <TileLayer
            attribution='&copy; OpenStreetMap contributors'
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            maxZoom={19}
          />
        </LayersControl.BaseLayer>
      </LayersControl>

      {predictions.map((p, i) => (
        <Marker
          key={i}
          position={[p.lat, p.lon]}
          icon={numberedIcon(i + 1, selectedIdx === i, p.provider)}
          eventHandlers={{ click: () => onSelect(i) }}
        >
          <Popup>
            <b>#{i + 1}</b><br />
            {p.place?.city || p.place?.country || ''}<br />
            {p.lat.toFixed(4)}, {p.lon.toFixed(4)}<br />
            {(p.confidence * 100).toFixed(2)}% · {p.provider}
          </Popup>
        </Marker>
      ))}

      {exif.gps_lat != null && exif.gps_lon != null && (
        <Marker
          position={[exif.gps_lat, exif.gps_lon]}
          icon={L.divIcon({
            className: '',
            html: '<div class="numbered-marker exif">★</div>',
            iconSize: [28, 28],
            iconAnchor: [14, 14],
          })}
        >
          <Popup>
            <b>EXIF GPS</b><br />
            {exif.gps_lat.toFixed(5)}, {exif.gps_lon.toFixed(5)}<br />
            Camera-embedded (trusted but spoofable)
          </Popup>
        </Marker>
      )}

      <FitBounds preds={predictions} selectedIdx={selectedIdx} />
    </MapContainer>
  );
};

export default MapCanvas;
