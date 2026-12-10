/** Header badge for `GET /health`: collection, video count and whether DRES is configured. */
import React from 'react';

const HealthBadge = ({ isHealthy, healthData }) => {
  if (isHealthy === null) {
    return (
      <div className="health-badge checking" title="Checking backend health status...">
        <span className="health-dot pulsing" />
        <span className="health-text">Checking...</span>
      </div>
    );
  }

  if (isHealthy) {
    const collection = healthData?.collection || 'unknown';
    const videos = healthData?.videos ?? 0;
    const dres = healthData?.dres ? 'configured' : 'not configured';
    const tooltip = `Status: OK | Collection: ${collection} | Videos: ${videos.toLocaleString()} | DRES: ${dres}`;

    return (
      <div className="health-badge online" title={tooltip}>
        <span className="health-dot online-dot" />
        <span className="health-text">{collection} · {videos.toLocaleString()} videos · DRES {dres}</span>
      </div>
    );
  }

  return (
    <div className="health-badge offline" title="Backend is unavailable">
      <span className="health-dot offline-dot" />
      <span className="health-text">Backend Offline</span>
    </div>
  );
};

export default HealthBadge;
