import React from 'react';
import '../App.css';

function RoundSummary({ summary }) {
  if (!summary || summary.total_matches === 0) {
    return null;
  }

  return (
    <div className="round-summary">
      <div className="summary-item">
        <span className="summary-label">Matches:</span>
        <span className="summary-value">{summary.total_matches}</span>
      </div>
      {summary.accuracy !== null && (
        <>
          <div className="summary-item">
            <span className="summary-label">Correct:</span>
            <span className="summary-value">{summary.correct}</span>
          </div>
          <div className="summary-item">
            <span className="summary-label">Accuracy:</span>
            <span className="summary-value">{summary.accuracy}%</span>
          </div>
        </>
      )}
    </div>
  );
}

export default RoundSummary;
