import React from 'react';
import '../App.css';

function FactorsList({ factors }) {
  if (!factors || factors.length === 0) {
    return <p className="no-factors">No factors available</p>;
  }

  return (
    <div className="factors-list">
      <h4>Top Contributing Factors:</h4>
      <ul>
        {factors.map((factor, index) => (
          <li key={index}>
            <strong>{factor.name}:</strong> {factor.description}
          </li>
        ))}
      </ul>
    </div>
  );
}

export default FactorsList;
