import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import App from './App';

beforeEach(() => {
  global.fetch = jest.fn(() =>
    Promise.resolve({
      ok: true,
      json: async () => ({
        stats: {
          accuracy_trends: [],
        },
      }),
    })
  );
});

test('renders the AFL predictions app shell', async () => {
  render(
    <MemoryRouter>
      <App />
    </MemoryRouter>
  );

  await waitFor(() => {
    expect(document.body.textContent).toMatch(/AFL|Next Round|Round 1/i);
  });
});
