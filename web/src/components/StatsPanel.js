import React from 'react';
import '../App.css';

function StatsPanel({ stats }) {
  if (!stats) {
    return null;
  }

  return (
    <div className="stats-panel">
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-value">{stats.overall_accuracy}%</div>
          <div className="stat-label">Overall Accuracy</div>
        </div>

        <div className="stat-card">
          <div className="stat-value">{stats.total_predictions}</div>
          <div className="stat-label">Total Predictions</div>
        </div>

        <div className="stat-card">
          <div className="stat-value">{stats.total_rounds}</div>
          <div className="stat-label">Rounds Analyzed</div>
        </div>
      </div>

      <div className="confidence-stats">
        <h3>Accuracy by Confidence Level</h3>
        <div className="confidence-grid">
          {Object.entries(stats.by_confidence).map(([level, data]) => (
            <div key={level} className="confidence-stat">
              <div className={`confidence-badge confidence-${level}`}>
                {level.toUpperCase()}
              </div>
              <div className="confidence-data">
                <div className="confidence-accuracy">
                  {data.accuracy !== null ? `${data.accuracy}%` : 'N/A'}
                </div>
                <div className="confidence-count">
                  {data.count} predictions
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default StatsPanel;
