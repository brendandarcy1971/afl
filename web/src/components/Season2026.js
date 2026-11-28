import React, { useState, useEffect } from 'react';
import './Season2026.css';
import MatchCard from './MatchCard';
import RoundSummary from './RoundSummary';

function StatChip({ label, value, sub }) {
  return (
    <div className="season-stat-chip">
      <span className="season-stat-value">{value ?? '—'}</span>
      {sub && <span className="season-stat-sub">{sub}</span>}
      <span className="season-stat-label">{label}</span>
    </div>
  );
}

function Season2026() {
  const [seasonData, setSeasonData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [expandedRids, setExpandedRids] = useState(new Set());

  useEffect(() => {
    fetch('/season_2027.json')
      .then(r => {
        if (!r.ok) throw new Error('not found');
        return r.json();
      })
      .then(data => {
        if (data?.season !== 2027) {
          throw new Error('stale season payload');
        }
        setSeasonData(data);
        // Auto-expand the most recent round
        if (data.rounds.length > 0) {
          const last = data.rounds[data.rounds.length - 1];
          setExpandedRids(new Set([last.rid]));
        }
        setLoading(false);
      })
      .catch(() => {
        setError(true);
        setLoading(false);
      });
  }, []);

  const toggleRound = (rid) => {
    setExpandedRids(prev => {
      const next = new Set(prev);
      next.has(rid) ? next.delete(rid) : next.add(rid);
      return next;
    });
  };

  if (loading) {
    return (
      <div className="season-container">
        <div className="loading" style={{ minHeight: '400px' }}>Loading 2027 season...</div>
      </div>
    );
  }

  if (error || !seasonData) {
    return (
      <div className="season-container">
        <div className="season-empty">
          <h2>Season 2027</h2>
          <p>No 2027 season data yet. The fresh 2027 season file has not been published.</p>
        </div>
      </div>
    );
  }

  const { season_summary: ss, rounds } = seasonData;
  const totalRounds = 25; // full 2027 season (Opening Round + Rounds 1–24)
  const roundsReversed = [...rounds].reverse();

  const hcMatches = rounds.flatMap(r => r.matches).filter(m => m.result !== null && m.prediction?.confidence === 'high');
  const hcCorrect = hcMatches.filter(m => m.result.correct).length;

  return (
    <div className="season-container">
      <div className="season-header">
        <h2>Season 2027</h2>
        <p className="season-subtitle">Predictions locked before each round · Results added after</p>
      </div>

      <div className="season-stats-banner">
        <StatChip
          label="Rounds completed"
          value={`${ss.rounds_completed} of ${totalRounds}`}
        />
        <StatChip
          label="Rounds predicted"
          value={`${ss.rounds_predicted} of ${totalRounds}`}
        />
        <StatChip
          label="Overall accuracy"
          value={ss.accuracy != null ? `${ss.accuracy}%` : '—'}
          sub={ss.total_matches_with_results > 0 ? `${ss.correct_predictions}/${ss.total_matches_with_results} games` : null}
        />
        <StatChip
          label="High confidence accuracy"
          value={ss.high_confidence_accuracy != null ? `${ss.high_confidence_accuracy}%` : '—'}
          sub={hcMatches.length > 0 ? `${hcCorrect}/${hcMatches.length} games` : null}
        />
      </div>

      {rounds.length === 0 ? (
        <p className="season-no-rounds">No rounds predicted yet. Check back Thursday.</p>
      ) : (
        <div className="season-rounds-list">
          {roundsReversed.map(round => {
            const hasResults = round.matches.some(m => m.result !== null);
            const isExpanded = expandedRids.has(round.rid);
            return (
              <div key={round.rid} className="season-round-item">
                <button
                  className={`season-round-header ${isExpanded ? 'expanded' : ''}`}
                  onClick={() => toggleRound(round.rid)}
                >
                  <span className="season-round-name">{round.round_name}</span>
                  <span className="season-round-summary">
                    {hasResults
                      ? <RoundSummary summary={round.summary} />
                      : <span className="season-round-pending">Predictions only — awaiting results</span>
                    }
                  </span>
                  <span className="season-chevron">{isExpanded ? '▲' : '▼'}</span>
                </button>
                {isExpanded && (
                  <div className="matches-grid">
                    {round.matches.map(match => (
                      <MatchCard key={match.mid} match={match} />
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default Season2026;
