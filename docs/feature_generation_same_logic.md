# Feature Generation: Current Code Already Has Everything!

**Date**: December 7, 2025

---

## Your Current Code (Line 156 in `team_features.py`)

```python
# Combine home and away features
xdf = x_home_df.merge(x_away_df, on=['rid', 'mid'], suffixes=('_home', '_away'))
```

**This line creates BOTH columns automatically:**
```
fantasy6_home = 1847.5  ✅ Already exists!
fantasy6_away = 1592.3  ✅ Already exists!
```

---

## What Happens Next

### Line 162-163: Calculate Differentials

```python
for col in diff_columns:
    xdf[f'net_{col}'] = xdf[f'{col}_home'] - xdf[f'{col}_away']
```

**This creates**:
```python
net_fantasy6 = fantasy6_home - fantasy6_away
             = 1847.5 - 1592.3
             = 255.2  ✅ Also created!
```

### Line 185-192: Keep Columns

```python
# Keep necessary columns
keep_cols = ['rid', 'mid'] + [f'net_{col}' for col in diff_columns] + ['net_advantage_count']

# Add raw home/away columns if z-scores are enabled
if self.settings.USE_ZSCORE_FEATURES:
    for col in diff_columns:
        keep_cols.extend([f'{col}_home', f'{col}_away'])

xdf = xdf[keep_cols]  # ⚠️ This DISCARDS the _home/_away columns (unless z-scores enabled)
```

**What gets kept**:
- ✅ `net_fantasy6 = 255.2` (differential)
- ❌ `fantasy6_home = 1847.5` (DISCARDED unless `USE_ZSCORE_FEATURES=True`)
- ❌ `fantasy6_away = 1592.3` (DISCARDED unless `USE_ZSCORE_FEATURES=True`)

---

## The Feature Generation IS The Same!

### Both Models Compute the Same Values

**Your existing code ALREADY computes**:
1. Home team features (fantasy6_home, disposal6_home, etc.)
2. Away team features (fantasy6_away, disposal6_away, etc.)
3. Differentials (net_fantasy6, net_disposal6, etc.)

### The ONLY Difference: Which Columns You Keep

**Current Model**:
```python
keep_cols = ['rid', 'mid', 'net_fantasy6', 'net_disposal6', ...]
# Throws away fantasy6_home, fantasy6_away
```

**Feature-Derived Model**:
```python
keep_cols = ['rid', 'mid',
             'net_fantasy6', 'net_disposal6', ...,  # Keep for backwards compatibility
             'fantasy6_home', 'fantasy6_away',       # ALSO keep these
             'disposal6_home', 'disposal6_away',     # ALSO keep these
             ...]
```

---

## The Minimal Code Change

### Option 1: If You Have `USE_ZSCORE_FEATURES=True`

**You already have the columns!** Just check:

```python
import pandas as pd
from config import Settings

settings = Settings()
xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")

print("Available columns:")
print(xdf.columns.tolist())

# Look for:
# - fantasy6_home
# - fantasy6_away
# - disposal6_home
# - disposal6_away
# etc.
```

If they're there, **you're done** - no code changes needed!

---

### Option 2: If You DON'T Have Z-Score Features Enabled

**Add 3 lines** to `team_features.py`:

```python
# Keep necessary columns
keep_cols = ['rid', 'mid'] + [f'net_{col}' for col in diff_columns] + ['net_advantage_count']

# Add raw home/away columns if z-scores are enabled
if self.settings.USE_ZSCORE_FEATURES:
    for col in diff_columns:
        keep_cols.extend([f'{col}_home', f'{col}_away'])

# NEW: ALWAYS keep home/away columns for feature-derived BT
# (This is the ONLY change needed!)
for col in diff_columns:
    if f'{col}_home' not in keep_cols:
        keep_cols.extend([f'{col}_home', f'{col}_away'])

xdf = xdf[keep_cols]
```

**That's it!** 3 lines.

---

## What This Means

### The Feature Engineering Pipeline Stays Identical

**All your existing logic remains unchanged**:
- ✅ `aggregate_lineup_features()` - No changes
- ✅ `get_team_outcome()` - No changes
- ✅ Rolling windows - No changes
- ✅ Exponential decay - No changes
- ✅ Player aggregation - No changes

**Only change**: Keep more columns in the final DataFrame.

---

## Visual Diagram

### Current Flow

```
Raw Data
   ↓
[Aggregate Players to Teams]
   ↓
x_home_df: fantasy6=1847.5, disposal6=412.8, ...
x_away_df: fantasy6=1592.3, disposal6=395.2, ...
   ↓
[Merge with suffixes]
   ↓
xdf: fantasy6_home=1847.5, fantasy6_away=1592.3  ✅ Created here!
   ↓
[Calculate Differentials]
   ↓
xdf: net_fantasy6=255.2  ✅ Also created!
   ↓
[Keep only net_ columns]  ⚠️ Problem: Discards _home/_away
   ↓
Final xdf: net_fantasy6=255.2  ✅
           fantasy6_home=1847.5  ❌ LOST
           fantasy6_away=1592.3  ❌ LOST
```

### New Flow (3-line change)

```
Raw Data
   ↓
[Aggregate Players to Teams]
   ↓
x_home_df: fantasy6=1847.5, disposal6=412.8, ...
x_away_df: fantasy6=1592.3, disposal6=395.2, ...
   ↓
[Merge with suffixes]
   ↓
xdf: fantasy6_home=1847.5, fantasy6_away=1592.3  ✅ Created here!
   ↓
[Calculate Differentials]
   ↓
xdf: net_fantasy6=255.2  ✅ Also created!
   ↓
[Keep BOTH net_ AND _home/_away columns]  ✅ NEW: 3 lines added
   ↓
Final xdf: net_fantasy6=255.2     ✅
           fantasy6_home=1847.5   ✅ KEPT!
           fantasy6_away=1592.3   ✅ KEPT!
```

---

## Example: Current vs New DataFrame

### Current DataFrame (after line 192)

```python
xdf columns:
['rid', 'mid',
 'net_fantasy6', 'net_disposal6', 'net_inexperience',
 'net_team_won', 'net_team_margin', 'net_team_more_shots',
 'net_team_shot_margin', 'net_advantage_count',
 'away_team_travel']

# Sample row:
rid: 202405
mid: 501
net_fantasy6: 255.2
net_disposal6: 17.6
...
```

### New DataFrame (after 3-line change)

```python
xdf columns:
['rid', 'mid',
 'net_fantasy6', 'net_disposal6', 'net_inexperience',
 'net_team_won', 'net_team_margin', 'net_team_more_shots',
 'net_team_shot_margin', 'net_advantage_count',
 'away_team_travel',
 # NEW: Added home/away columns
 'fantasy6_home', 'fantasy6_away',
 'disposal6_home', 'disposal6_away',
 'inexperience_home', 'inexperience_away',
 'team_won_home', 'team_won_away',
 'team_margin_home', 'team_margin_away',
 'team_more_shots_home', 'team_more_shots_away',
 'team_shot_margin_home', 'team_shot_margin_away']

# Sample row:
rid: 202405
mid: 501
net_fantasy6: 255.2          # Differential (for current model)
fantasy6_home: 1847.5        # NEW: Home value (for feature-derived model)
fantasy6_away: 1592.3        # NEW: Away value (for feature-derived model)
net_disposal6: 17.6
disposal6_home: 412.8        # NEW
disposal6_away: 395.2        # NEW
...
```

---

## Why This Is So Easy

Your code **already generates** all the values! The merge on line 156:

```python
xdf = x_home_df.merge(x_away_df, on=['rid', 'mid'], suffixes=('_home', '_away'))
```

This single line creates ALL the columns:
- `fantasy6_home` ✅
- `fantasy6_away` ✅
- `disposal6_home` ✅
- `disposal6_away` ✅
- `team_won_home` ✅
- `team_won_away` ✅
- ... (all 14 columns)

You're **currently throwing them away** on line 192. Just don't throw them away!

---

## Verification: Check Your Current Data

Run this to see if you already have the columns:

```python
import pandas as pd
from config import Settings

settings = Settings()
xdf = pd.read_parquet(settings.PROCESSED_VERSION_DIR / "xdf.parquet")

print("Current columns in xdf:")
print(xdf.columns.tolist())

# Check if home/away columns exist
home_cols = [col for col in xdf.columns if '_home' in col]
away_cols = [col for col in xdf.columns if '_away' in col]

print(f"\nHome columns: {home_cols}")
print(f"Away columns: {away_cols}")

if 'fantasy6_home' in xdf.columns:
    print("\n✅ You already have the columns! No changes needed.")
    print("Just use them in the feature-derived model.")
else:
    print("\n⚠️ Columns not present. Add 3 lines to team_features.py:")
    print("   (See 'Option 2' above)")
```

---

## Summary

### Question: "Is the feature generation logic the same?"

**Answer: YES! 100% the same.**

Your code ALREADY computes:
- `fantasy6_home = 1847.5` ✅
- `fantasy6_away = 1592.3` ✅
- `net_fantasy6 = 255.2` ✅

The **only difference** is which columns you save to the final DataFrame:

**Current Model**: Uses `net_fantasy6`
**Feature-Derived Model**: Uses `fantasy6_home` and `fantasy6_away`

**All three values come from the exact same feature engineering pipeline** - you just need to keep the home/away columns instead of discarding them.

**Code change required**: 3 lines (or 0 lines if you already have `USE_ZSCORE_FEATURES=True`!)
