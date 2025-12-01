import React, { useState, useEffect } from 'react';
import './NextRound.css';
import MatchCard from './MatchCard';
import RoundSummary from './RoundSummary';

function NextRound() {
  const [nextRoundData, setNextRoundData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Fetch next round predictions from static JSON file
    fetch('/next_round.json')
      .then(response => {
        if (!response.ok) {
          throw new Error('Next round predictions not available');
        }
        return response.json();
      })
      .then(data => {
        setNextRoundData(data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="next-round-container">
        <div className="loading" style={{ minHeight: '400px' }}>
          Loading next round predictions...
        </div>
      </div>
    );
  }

  if (error || !nextRoundData) {
    return (
      <div className="next-round-container">
        <div className="next-round-content">
          <h2>Next Round Predictions</h2>
          <div className="next-round-info">
            <p className="info-text">
              Next round predictions are not available yet. Check back soon!
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="next-round-container">
      <div className="round-content">
        <div className="round-header">
          <h2>
            {nextRoundData.round_name} - {nextRoundData.year}
          </h2>
          <RoundSummary summary={nextRoundData.summary} />
        </div>

        <div className="matches-grid">
          {nextRoundData.matches.map(match => (
            <MatchCard key={match.mid} match={match} />
          ))}
        </div>
      </div>
    </div>
  );
}

export default NextRound;
