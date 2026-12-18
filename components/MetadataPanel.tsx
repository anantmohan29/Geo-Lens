import React from 'react';
import { ExifMetadata } from '../types';

const MetadataPanel: React.FC<{ md: ExifMetadata }> = ({ md }) => {
  const rows: Array<[string, React.ReactNode]> = [];
  if (md.gps_lat !== null && md.gps_lat !== undefined && md.gps_lon !== null && md.gps_lon !== undefined) {
    rows.push(['EXIF GPS',
      <span className="text-amber-400 font-semibold font-mono">
        {md.gps_lat!.toFixed(5)}, {md.gps_lon!.toFixed(5)}
      </span>,
    ]);
  }
  if (md.width && md.height) rows.push(['Dimensions', `${md.width} × ${md.height}`]);
  if (md.camera_make || md.camera_model) rows.push(['Camera', [md.camera_make, md.camera_model].filter(Boolean).join(' ')]);
  if (md.lens_model) rows.push(['Lens', md.lens_model]);
  if (md.datetime_original) rows.push(['Captured', md.datetime_original]);
  if (md.datetime) rows.push(['Modified', md.datetime]);
  if (md.software) rows.push(['Software', md.software]);
  if (md.orientation) rows.push(['Orientation', `#${md.orientation}`]);
  rows.push(['Raw EXIF tags', String(md.raw_tags_count)]);

  return (
    <div className="bg-gray-800/60 border border-gray-700 rounded-lg p-3">
      {md.raw_tags_count === 0 ? (
        <div className="text-xs text-gray-400">No EXIF metadata found in this image.</div>
      ) : (
        <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
          {rows.map(([k, v]) => (
            <React.Fragment key={k}>
              <div className="text-gray-400">{k}</div>
              <div className="text-gray-200 font-mono truncate">{v}</div>
            </React.Fragment>
          ))}
        </div>
      )}
    </div>
  );
};

export default MetadataPanel;
