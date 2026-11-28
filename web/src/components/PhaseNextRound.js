import React, { useState, useEffect } from 'react';
import PhaseMatchCard from './PhaseMatchCard';

function PhaseNextRound() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch('/phase_next_round.json')
      .then(r => {
        if (!r.ok) throw new Error('Phase predictions not available');
        return r.json();
      })
      .then(d => { setData(d); setLoading(false); })
      .catch(e => { setError(e.message); setLoading(false); });
  }, []);

  if (loading) return <div className="loading" style={{ minHeight: 400 }}>Loading phase predictions...</div>;

  if (error || !data) return (
    <div className="next-round-container">
      <h2>Phase Model — Next Round</h2>
      <p style={{ color: '#7a9bb5' }}>Phase predictions are not available yet. Run <code>make predict-phase</code>.</p>
    </div>
  );

  const { round_name, year, matches, summary } = data;
  const genDate = data.generated_at
    ? new Date(data.generated_at).toLocaleString('en-AU', { timeZone: 'Australia/Melbourne' })
    : null;

  return (
    <div className="next-round-container">
      <div className="round-content">
        <div className="round-header">
          <h2>{round_name} {year} — Phase Model</h2>
          <div className="round-summary">
            <span>{summary.total} matches</span>
            <span>{summary.home_wins}H / {summary.away_wins}A</span>
            <span>avg confidence {summary.avg_confidence}%</span>
          </div>
          {genDate && (
            <p style={{ fontSize: '0.75rem', color: '#5a7a92', marginTop: 6 }}>Updated {genDate}</p>
          )}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
          {matches.map(match => (
            <PhaseMatchCard key={match.mid} match={match} showPlayerImpacts />
          ))}
        </div>
      </div>
    </div>
  );
}

export default PhaseNextRound;
