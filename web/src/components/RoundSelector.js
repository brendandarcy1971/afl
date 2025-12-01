import React from 'react';
import '../App.css';

function RoundSelector({ rounds, selectedIndex, onSelectRound }) {
  const handlePrevious = () => {
    if (selectedIndex > 0) {
      onSelectRound(selectedIndex - 1);
    }
  };

  const handleNext = () => {
    if (selectedIndex < rounds.length - 1) {
      onSelectRound(selectedIndex + 1);
    }
  };

  const handleRoundChange = (e) => {
    onSelectRound(parseInt(e.target.value));
  };

  return (
    <div className="round-selector">
      <button
        onClick={handlePrevious}
        disabled={selectedIndex === 0}
        className="nav-button"
      >
        ← Previous
      </button>

      <select
        value={selectedIndex}
        onChange={handleRoundChange}
        className="round-dropdown"
      >
        {rounds.map((round, index) => (
          <option key={round.rid} value={index}>
            {round.year} - Round {round.round_num}
          </option>
        ))}
      </select>

      <button
        onClick={handleNext}
        disabled={selectedIndex === rounds.length - 1}
        className="nav-button"
      >
        Next →
      </button>
    </div>
  );
}

export default RoundSelector;
