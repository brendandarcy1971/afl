# AFL Predictions Dashboard - Deployment Guide

This guide explains how to deploy the AFL Predictions Dashboard to Vercel and manage the repository for public hosting.

## Repository Structure (Minimal for GitHub)

The repository has been optimized to exclude large data files from GitHub while keeping only essential files for website deployment:

### Included in Git:
- `web/` - React application (all source code)
- `web/public/predictions_data.json` - Pre-generated historical predictions
- `web/public/next_round.json` - Pre-generated next round predictions
- `data/raw/next_round.py` - Fixture data for upcoming round
- Configuration files (vercel.json, package.json, etc.)
- Documentation (README.md, etc.)

### Excluded from Git (see .gitignore):
- `data/raw/*.csv` - Raw AFL data files
- `data/processed/` - Processed parquet files
- `data/cached/` - Cached predictions
- `reports/` - Analysis reports
- `models/` - Trained model files
- All Python bytecode and dependencies

## Deploying to Vercel

### Option 1: Deploy via Vercel Dashboard (Recommended)

1. Push your code to GitHub:
   ```bash
   git add .
   git commit -m "Prepare for Vercel deployment"
   git push origin main
   ```

2. Go to [vercel.com](https://vercel.com) and sign in

3. Click "Add New Project"

4. Import your GitHub repository

5. Vercel will auto-detect the configuration from `vercel.json`:
   - **Framework Preset**: Create React App
   - **Root Directory**: `./` (leave as root)
   - **Build Command**: `cd web && npm install && npm run build`
   - **Output Directory**: `web/build`

6. Click "Deploy"

7. Your site will be live at: `https://your-project.vercel.app`

### Option 2: Deploy via Vercel CLI

1. Install Vercel CLI:
   ```bash
   npm install -g vercel
   ```

2. Login to Vercel:
   ```bash
   vercel login
   ```

3. Deploy from project root:
   ```bash
   vercel
   ```

4. Follow the prompts (defaults should work)

5. For production deployment:
   ```bash
   vercel --prod
   ```

## Updating Predictions

The website is completely static and uses pre-generated JSON files. To update predictions:

### For Historical Predictions:

1. Locally, regenerate the prediction data:
   ```bash
   python3 scripts/generate_web_data.py
   ```

2. This updates:
   - `web/public/predictions_data.json`
   - `web/public/next_round.json`

3. Commit and push changes:
   ```bash
   git add web/public/predictions_data.json web/public/next_round.json
   git commit -m "Update predictions data"
   git push
   ```

4. Vercel automatically deploys on push (typically 1-2 minutes)

### For Next Round Predictions:

1. Update fixture data in `data/raw/next_round.py`:
   ```python
   next_round = {
       'round_num': 2,
       'round_name': 'Round 2',
       'year': 2026,
       'matches': [
           {
               'date': '2026-03-12',
               'home_team': 'Richmond',
               'away_team': 'Essendon',
               'venue': 'MCG',
               # ... more fields
           },
           # ... more matches
       ]
   }
   ```

2. Regenerate predictions:
   ```bash
   python3 scripts/generate_web_data.py
   ```

3. Commit and push:
   ```bash
   git add data/raw/next_round.py web/public/next_round.json
   git commit -m "Update next round fixtures and predictions"
   git push
   ```

## Local Development

To run the website locally:

```bash
cd web
npm install
npm start
```

The site will open at `http://localhost:3000`

To test the production build locally:

```bash
cd web
npm run build
npx serve -s build
```

## Environment Variables

The website doesn't require any environment variables for production deployment. All data is served from static JSON files.

## Custom Domain (Optional)

To use a custom domain:

1. Go to your project in Vercel Dashboard
2. Click "Settings" → "Domains"
3. Add your domain
4. Configure DNS records as instructed by Vercel

## Performance Optimization

The current configuration includes:

- **Static assets**: Cached for 1 year (immutable)
- **JSON data files**: Cached for 1 hour with revalidation
- **Gzip compression**: Enabled automatically
- **CDN**: Vercel Edge Network (global)

## Monitoring

Vercel provides built-in analytics:

1. Go to your project dashboard
2. Click "Analytics" to view:
   - Page views
   - Unique visitors
   - Performance metrics
   - Geographic distribution

## Troubleshooting

### Build Fails

If the build fails on Vercel:

1. Check build logs in Vercel dashboard
2. Test build locally: `cd web && npm run build`
3. Ensure `predictions_data.json` and `next_round.json` exist in `web/public/`

### Data Not Loading

If predictions don't appear:

1. Verify JSON files exist: `ls web/public/*.json`
2. Check browser console for fetch errors
3. Ensure JSON files are valid: `python3 -m json.tool web/public/predictions_data.json`

### Stale Data

If changes aren't reflected:

1. Clear Vercel cache: Dashboard → Settings → Data Cache → Clear
2. Do a hard refresh in browser: Cmd+Shift+R (Mac) or Ctrl+Shift+R (Windows)

## Repository Size

With the updated .gitignore, the repository size on GitHub should be minimal:

- React source code: ~500KB
- Prediction JSON files: ~5-10MB
- Total: < 15MB

This is well within GitHub's limits and makes the repo easy to clone and deploy.

## Cost

Vercel free tier includes:

- 100 GB bandwidth/month
- Unlimited deployments
- Automatic HTTPS
- Global CDN

This is more than sufficient for a personal project or small-to-medium traffic site.
