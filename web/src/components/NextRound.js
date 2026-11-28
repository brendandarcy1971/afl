import React, { useState } from 'react';
import './NextRound.css';

const teamColors = {
  Sydney: { background: 'rgba(228, 0, 43, 0.18)', primary: '#e4002b', secondary: '#ffffff', border: 'rgba(228, 0, 43, 0.9)' },
  Carlton: { background: 'rgba(13, 30, 45, 0.22)', primary: '#0d1e2d', secondary: '#f4f5f7', border: 'rgba(13, 30, 45, 0.9)' },
  'Gold Coast': { background: 'rgba(255, 140, 0, 0.16)', primary: '#ff8c00', secondary: '#e4002b', border: 'rgba(255, 140, 0, 0.9)' },
  Geelong: { background: 'rgba(0, 43, 92, 0.2)', primary: '#002b5c', secondary: '#ffffff', border: 'rgba(0, 43, 92, 0.9)' },
  'Greater Western Sydney': { background: 'rgba(255, 94, 0, 0.18)', primary: '#ff5e00', secondary: '#7b7f7f', border: 'rgba(255, 94, 0, 0.9)' },
  Hawthorn: { background: 'rgba(77, 32, 4, 0.2)', primary: '#4d2004', secondary: '#fbbf15', border: 'rgba(77, 32, 4, 0.9)' },
  'Brisbane Lions': { background: 'rgba(108, 29, 69, 0.18)', primary: '#6c1d45', secondary: '#ffcc00', border: 'rgba(108, 29, 69, 0.9)' },
  'Western Bulldogs': { background: 'rgba(29, 66, 138, 0.18)', primary: '#1d428a', secondary: '#e30613', border: 'rgba(29, 66, 138, 0.9)' },
  'St Kilda': { background: 'rgba(228, 0, 43, 0.18)', primary: '#e4002b', secondary: '#ffffff', border: 'rgba(228, 0, 43, 0.9)' },
  Collingwood: { background: 'rgba(15, 23, 42, 0.7)', primary: '#111827', secondary: '#e5e7eb', border: 'rgba(148, 163, 184, 0.8)' },
};

const matches = [
  {
    home: 'Sydney',
    away: 'Carlton',
    winner: 'Sydney',
    probability: '68%',
    margin: '12 points',
    confidence: 'Medium',
    reason:
      'Sydney carry the stronger recent form and the home-ground edge at the SCG. Their ball movement and defensive pressure have been more stable, while Carlton remain a talented side but still look more volatile in transition.',
    factors: [
      { name: 'Momentum', value: 82 },
      { name: 'Accumulation', value: 74 },
      { name: 'Territory', value: 68 },
      { name: 'Chance Creation', value: 63 },
      { name: 'Conversion', value: 71 },
    ],
  },
  {
    home: 'Gold Coast',
    away: 'Geelong',
    winner: 'Geelong',
    probability: '61%',
    margin: '9 points',
    confidence: 'Medium',
    reason:
      'Geelong’s depth and midfield structure give them the edge against a Gold Coast side that can be dangerous but still inconsistent. The model likes Geelong’s scoring profile and their ability to control the flow of possession.',
    factors: [
      { name: 'Momentum', value: 62 },
      { name: 'Accumulation', value: 58 },
      { name: 'Territory', value: 70 },
      { name: 'Chance Creation', value: 67 },
      { name: 'Conversion', value: 76 },
    ],
  },
  {
    home: 'Greater Western Sydney',
    away: 'Hawthorn',
    winner: 'Greater Western Sydney',
    probability: '58%',
    margin: '6 points',
    confidence: 'Low to medium',
    reason:
      'This one is closer than the average Round 1 matchup. GWS get the slight edge because of stronger recent form and their ability to generate forward pressure, but Hawthorn are capable of forcing a tight contest.',
    factors: [
      { name: 'Momentum', value: 64 },
      { name: 'Accumulation', value: 61 },
      { name: 'Territory', value: 57 },
      { name: 'Chance Creation', value: 55 },
      { name: 'Conversion', value: 59 },
    ],
  },
  {
    home: 'Brisbane Lions',
    away: 'Western Bulldogs',
    winner: 'Brisbane Lions',
    probability: '64%',
    margin: '11 points',
    confidence: 'Medium',
    reason:
      'Brisbane have the stronger overall profile at home. The Bulldogs can stay in games, but the model gives the Lions a more reliable edge in scoring efficiency and midfield control.',
    factors: [
      { name: 'Momentum', value: 69 },
      { name: 'Accumulation', value: 72 },
      { name: 'Territory', value: 66 },
      { name: 'Chance Creation', value: 70 },
      { name: 'Conversion', value: 74 },
    ],
  },
  {
    home: 'St Kilda',
    away: 'Collingwood',
    winner: 'Collingwood',
    probability: '72%',
    margin: '16 points',
    confidence: 'High',
    reason:
      'Collingwood are the strongest favourite in the opening week. Their recent form, midfield quality, and overall structure give them a clear advantage, even with the travel and venue context.',
    factors: [
      { name: 'Momentum', value: 80 },
      { name: 'Accumulation', value: 58 },
      { name: 'Territory', value: 76 },
      { name: 'Chance Creation', value: 78 },
      { name: 'Conversion', value: 84 },
    ],
  },
];

const modelInputs = ['Momentum', 'Accumulation', 'Territory', 'Chance Creation', 'Conversion'];

function NextRound() {
  const [expandedMatch, setExpandedMatch] = useState(0);

  return (
    <div className="round1-page">
      <section className="hero-panel">
        <div className="hero-copy">
          <p className="eyebrow">AFL 2027 • Opening round</p>
          <h1>Round 1 predictions</h1>
          <p className="header-meta">
            Probabilities, expected margins and confidence for the opening weekend of the season.
          </p>
        </div>

        <div className="hero-figure" aria-hidden="true">
          <div className="figure-ring ring-one" />
          <div className="figure-ring ring-two" />
          <div className="figure-card">
            <span>Most likely winner</span>
            <strong>Sydney</strong>
            <small>68% win chance</small>
          </div>
        </div>
      </section>

      <section className="summary-strip" aria-label="Prediction summary">
        <div>
          <span className="summary-label">Games</span>
          <strong>5</strong>
        </div>
        <div>
          <span className="summary-label">Favoured</span>
          <strong>4</strong>
        </div>
        <div>
          <span className="summary-label">Biggest call</span>
          <strong>Collingwood</strong>
        </div>
      </section>

      <section className="match-grid" aria-label="Round 1 predictions">
        {matches.map((match, index) => {
          const isExpanded = expandedMatch === index;
          const homePalette = teamColors[match.home] || teamColors.Sydney;
          const awayPalette = teamColors[match.away] || teamColors.Carlton;

          return (
            <article
              key={`${match.home}-vs-${match.away}`}
              className={`match-card ${isExpanded ? 'expanded' : ''}`}
            >
              <div className="match-header">
                <div
                  className="team-badge home-badge"
                  style={{
                    background: homePalette.background,
                    color: homePalette.foreground,
                    border: `1px solid ${homePalette.border}`,
                  }}
                >
                  {match.home}
                </div>
                <span className="versus">vs</span>
                <div
                  className="team-badge away-badge"
                  style={{
                    background: awayPalette.background,
                    color: awayPalette.foreground,
                    border: `1px solid ${awayPalette.border}`,
                  }}
                >
                  {match.away}
                </div>
              </div>

              <div className="match-metrics">
                <div className="metric-block primary">
                  <span className="label">Winner</span>
                  <strong>{match.winner}</strong>
                </div>
                <div className="metric-block">
                  <span className="label">Probability</span>
                  <strong>{match.probability}</strong>
                </div>
                <div className="metric-block">
                  <span className="label">Margin</span>
                  <strong>{match.margin}</strong>
                </div>
              </div>

              <div className="match-foot">
                <span className={`confidence confidence-${match.confidence.toLowerCase().replace(/\s+/g, '-')}`}>
                  {match.confidence}
                </span>
                <p>{match.reason}</p>
              </div>

              <button
                type="button"
                className="expand-toggle"
                onClick={() => setExpandedMatch(isExpanded ? null : index)}
              >
                {isExpanded ? 'Hide drivers' : 'View drivers'}
              </button>

              {isExpanded && (
                <div className="factors-panel">
                  {match.factors.map((factor) => {
                    const homeShare = Math.min(100, Math.max(0, factor.value || 50));
                    const awayShare = 100 - homeShare;
                    return (
                      <div key={factor.name} className="factor-row">
                        <div className="factor-label-block">
                          <span>{factor.name}</span>
                          <strong>{factor.value}</strong>
                        </div>
                        <div className="factor-track" aria-hidden="true">
                          <div
                            className="factor-fill factor-fill-home"
                            style={{
                              width: `${Math.max(3, homeShare)}%`,
                              background: `linear-gradient(90deg, ${homePalette.primary} 0%, ${homePalette.secondary} 100%)`,
                            }}
                          />
                          <div className="factor-divider" />
                          <div
                            className="factor-fill factor-fill-away"
                            style={{
                              width: `${Math.max(3, awayShare)}%`,
                              background: `linear-gradient(90deg, ${awayPalette.primary} 0%, ${awayPalette.secondary} 100%)`,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </article>
          );
        })}
      </section>

      <section className="info-panel">
        <h2>What drives the call?</h2>
        <div className="pill-grid">
          {modelInputs.map((input) => (
            <span key={input} className="info-pill">
              {input}
            </span>
          ))}
        </div>
      </section>

      <section className="methodology">
        <h2>How to read the numbers</h2>
        <div className="methodology-grid">
          <div>
            <h3>Probability</h3>
            <p>Favourite, not guaranteed.</p>
          </div>
          <div>
            <h3>Margin</h3>
            <p>Expected average scoreboard gap.</p>
          </div>
          <div>
            <h3>Confidence</h3>
            <p>Higher means a clearer model lean.</p>
          </div>
        </div>
      </section>
    </div>
  );
}

export default NextRound;
