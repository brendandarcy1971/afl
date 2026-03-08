import React from 'react';
import './About.css';

function About() {
  return (
    <div className="about-container">
      <div className="about-content">
        <h2>About Me</h2>

        <div className="about-section">
          <p className="intro">
            Welcome to my AFL prediction site! I'm the founder and lead data scientist, combining my passion for
            Australian football with modern machine learning techniques to provide accurate weekly predictions for the AFL season.
          </p>
        </div>

        <div className="about-section">
          <h3>My Approach</h3>
          <p>
            With years of experience in data science and a deep understanding of AFL, I've created a platform where
            data drives insights. By using advanced machine learning methods, I analyze a range of factors—from player
            form and injuries to team dynamics and historical trends—to deliver precise predictions each week.
          </p>
        </div>

        <div className="about-section">
          <h3>What I Offer</h3>
          <p>
            I focus on providing more than just numbers; my goal is to offer actionable insights that help you make
            informed decisions. Whether you're a fan, a bettor, or simply an AFL enthusiast, my predictions are designed
            to take the guesswork out of the game.
          </p>
        </div>

        <div className="about-section">
          <h3>Weekly Analysis</h3>
          <p>
            Every week, I dive into the latest data to predict match outcomes, player performances, and trends, ensuring
            that you have access to the most up-to-date insights. My approach blends rigorous data analysis with a deep
            understanding of the sport, making sure my predictions are grounded in both data and the nuances of AFL.
          </p>
        </div>

        <div className="about-section closing">
          <p>
            Thank you for visiting, and I look forward to providing you with valuable insights throughout the AFL season!
          </p>
        </div>

        <div className="about-section about-support">
          <h3>Support the Project</h3>
          <p>
            Footy Science is a free, independent project. If you find it useful, a coffee goes a long way towards keeping the servers running and the model improving.
          </p>
          <a
            className="coffee-btn"
            href="https://buymeacoffee.com/footy_science"
            target="_blank"
            rel="noopener noreferrer"
          >
            ☕ Buy me a coffee
          </a>
        </div>
      </div>
    </div>
  );
}

export default About;
