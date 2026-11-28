import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import PhaseMatchCard from './PhaseMatchCard';

const match = {
  home_team: 'Melbourne',
  away_team: 'Essendon',
  venue: 'MCG',
  prediction: {
    home_win_prob: 0.8,
    away_win_prob: 0.2,
    predicted_winner: 'Melbourne',
    confidence: 'high',
    margin_pts: 25,
    sigma_pts: 33,
    phase_scores: [
      { phase: 'contest', label: 'Contest', score: 0.4, home_advantage: true },
      { phase: 'territory', label: 'Territory', score: -0.2, home_advantage: false },
    ],
    players: {
      home: [
        {
          name: 'Jake Bowey',
          phase_impact: { accumulation: 1, territory: 0.5, chance: 0.2, conversion: 0.1 },
          total_impact: 1.8,
        },
      ],
      away: [
        {
          name: 'Mason Redman',
          phase_impact: { accumulation: 0.7, territory: 0.3, chance: 0.2, conversion: 0.1 },
          total_impact: 1.3,
        },
      ],
    },
  },
};

test('hides player impact tables by default for season cards', () => {
  render(<PhaseMatchCard match={match} />);
  fireEvent.click(screen.getByRole('button'));

  expect(screen.queryByText(/influence share/i)).not.toBeInTheDocument();
});

test('shows player impact tables when explicitly enabled', () => {
  render(<PhaseMatchCard match={match} showPlayerImpacts />);
  fireEvent.click(screen.getByRole('button'));

  expect(screen.getByText(/Melbourne — influence share/i)).toBeInTheDocument();
  expect(screen.getByText(/Essendon — influence share/i)).toBeInTheDocument();
});
