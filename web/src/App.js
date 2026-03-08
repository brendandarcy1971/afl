import React, { useState, useEffect } from 'react';
import './App.css';
import RoundSelector from './components/RoundSelector';
import MatchCard from './components/MatchCard';
import RoundSummary from './components/RoundSummary';
import Statistics from './components/Statistics';
import AccuracyTrends from './components/AccuracyTrends';
import About from './components/About';
import NextRound from './components/NextRound';
import Blog from './components/Blog';
import Season2026 from './components/Season2026';
import Rankings2026 from './components/Rankings2026';

function App() {
  const [rounds, setRounds] = useState([]);
  const [stats, setStats] = useState(null);
  const [selectedRoundIndex, setSelectedRoundIndex] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [currentView, setCurrentView] = useState('nextround');

  useEffect(() => {
    fetch('/predictions_data.json')
      .then(response => {
        if (!response.ok) throw new Error('Failed to load predictions data');
        return response.json();
      })
      .then(data => {
        setRounds(data.rounds);
        setStats(data.stats);
        setSelectedRoundIndex(data.rounds.length - 1);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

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

  const selectedRoundData = rounds[selectedRoundIndex] || null;

  return (
    <div className="App">
      <header className="App-header">
        <h1>AFL Match Predictions Dashboard</h1>
        <p className="subtitle">Next round and historical predictions with results and analysis</p>
        <p className="subtitle" style={{ fontSize: '0.85rem', marginTop: '0.5rem' }}>
          Predictions generated based on modern data science techniques
        </p>

        <nav className="view-tabs">
          <button
            className={`tab ${currentView === 'nextround' ? 'active' : ''}`}
            onClick={() => setCurrentView('nextround')}
          >
            Next Round
          </button>
          <button
            className={`tab ${currentView === 'season2026' ? 'active' : ''}`}
            onClick={() => setCurrentView('season2026')}
          >
            Season 2026
          </button>
          <button
            className={`tab ${currentView === 'rankings' ? 'active' : ''}`}
            onClick={() => setCurrentView('rankings')}
          >
            Rankings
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
          <button
            className={`tab ${currentView === 'blog' ? 'active' : ''}`}
            onClick={() => setCurrentView('blog')}
          >
            Blog
          </button>
          <a
            className="tab coffee-link"
            href="https://buymeacoffee.com/footy_science"
            target="_blank"
            rel="noopener noreferrer"
          >
            ☕ Support
          </a>
        </nav>
      </header>

      <main className="App-main">
        {currentView === 'nextround' ? (
          <NextRound />
        ) : currentView === 'season2026' ? (
          <Season2026 />
        ) : currentView === 'rankings' ? (
          <Rankings2026 />
        ) : currentView === 'historical' ? (
          <>
            <RoundSelector
              rounds={rounds}
              selectedIndex={selectedRoundIndex}
              onSelectRound={setSelectedRoundIndex}
            />
            {selectedRoundData ? (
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
          <Statistics stats={stats} />
        ) : currentView === 'trends' ? (
          <AccuracyTrends trends={stats?.accuracy_trends} />
        ) : currentView === 'blog' ? (
          <Blog />
        ) : (
          <About />
        )}
      </main>

      <footer className="App-footer">
        <p>
          AFL Predictions Analysis Platform | (c) Footy Science |{' '}
          {rounds.length} rounds available
        </p>
      </footer>
    </div>
  );
}

export default App;
