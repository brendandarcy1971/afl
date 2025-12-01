import React, { useState, useEffect } from 'react';
import './App.css';
import RoundSelector from './components/RoundSelector';
import MatchCard from './components/MatchCard';
import RoundSummary from './components/RoundSummary';
import Statistics from './components/Statistics';
import AccuracyTrends from './components/AccuracyTrends';
import About from './components/About';
import NextRound from './components/NextRound';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5001';

function App() {
  const [rounds, setRounds] = useState([]);
  const [selectedRoundIndex, setSelectedRoundIndex] = useState(0);
  const [selectedRoundData, setSelectedRoundData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [roundLoading, setRoundLoading] = useState(false);
  const [error, setError] = useState(null);
  const [currentView, setCurrentView] = useState('nextround'); // 'nextround', 'historical', 'statistics', 'trends', 'about'

  // Load rounds list on startup
  useEffect(() => {
    fetch(`${API_BASE_URL}/api/rounds`)
      .then(response => {
        if (!response.ok) {
          throw new Error('Failed to load rounds list');
        }
        return response.json();
      })
      .then(data => {
        setRounds(data.rounds);
        // Start with the most recent round
        setSelectedRoundIndex(data.rounds.length - 1);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  // Fetch predictions when round is selected
  useEffect(() => {
    if (rounds.length === 0) return;

    const selectedRound = rounds[selectedRoundIndex];
    if (!selectedRound) return;

    setRoundLoading(true);
    setSelectedRoundData(null);

    fetch(`${API_BASE_URL}/api/predict/round/${selectedRound.rid}`)
      .then(response => {
        if (!response.ok) {
          throw new Error(`Failed to load predictions for round ${selectedRound.rid}`);
        }
        return response.json();
      })
      .then(data => {
        setSelectedRoundData(data);
        setRoundLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setRoundLoading(false);
      });
  }, [selectedRoundIndex, rounds]);

  if (loading) {
    return (
      <div className="App">
        <div className="loading">Loading AFL Predictions Dashboard...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="App">
        <div className="error">Error: {error}</div>
      </div>
    );
  }

  return (
    <div className="App">
      <header className="App-header">
        <h1>AFL Match Predictions Dashboard</h1>
        <p className="subtitle">Historical predictions with results and analysis</p>
        <p className="subtitle" style={{ fontSize: '0.85rem', marginTop: '0.5rem' }}>
          Predictions generated on-demand using only historical data
        </p>

        <nav className="view-tabs">
          <button
            className={`tab ${currentView === 'nextround' ? 'active' : ''}`}
            onClick={() => setCurrentView('nextround')}
          >
            Next Round
          </button>
          <button
            className={`tab ${currentView === 'historical' ? 'active' : ''}`}
            onClick={() => setCurrentView('historical')}
          >
            Historical
          </button>
          <button
            className={`tab ${currentView === 'statistics' ? 'active' : ''}`}
            onClick={() => setCurrentView('statistics')}
          >
            Statistics
          </button>
          <button
            className={`tab ${currentView === 'trends' ? 'active' : ''}`}
            onClick={() => setCurrentView('trends')}
          >
            Trends
          </button>
          <button
            className={`tab ${currentView === 'about' ? 'active' : ''}`}
            onClick={() => setCurrentView('about')}
          >
            About
          </button>
        </nav>
      </header>

      <main className="App-main">
        {currentView === 'nextround' ? (
          <NextRound />
        ) : currentView === 'historical' ? (
          <>
            <RoundSelector
              rounds={rounds}
              selectedIndex={selectedRoundIndex}
              onSelectRound={setSelectedRoundIndex}
            />

            {roundLoading ? (
              <div className="round-content">
                <div className="loading" style={{ minHeight: '400px' }}>
                  Calculating predictions for this round...
                </div>
              </div>
            ) : selectedRoundData ? (
              <div className="round-content">
                <div className="round-header">
                  <h2>
                    Round {selectedRoundData.round_num} - {selectedRoundData.year}
                  </h2>
                  <RoundSummary summary={selectedRoundData.summary} />
                </div>

                <div className="matches-grid">
                  {selectedRoundData.matches.map(match => (
                    <MatchCard key={match.mid} match={match} />
                  ))}
                </div>
              </div>
            ) : (
              <div className="round-content">
                <div className="loading" style={{ minHeight: '400px' }}>
                  Select a round to view predictions
                </div>
              </div>
            )}
          </>
        ) : currentView === 'statistics' ? (
          <Statistics />
        ) : currentView === 'trends' ? (
          <AccuracyTrends />
        ) : (
          <About />
        )}
      </main>

      <footer className="App-footer">
        <p>
          AFL Data Analysis Platform | Predictions calculated on-demand |{' '}
          {rounds.length} rounds available
        </p>
      </footer>
    </div>
  );
}

export default App;
