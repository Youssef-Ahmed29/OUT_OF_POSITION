# Out of Position – Player Classification System

A desktop app that predicts a football player's position (Defender, Attacker,
Goalkeeper or Midfielder) from per-match statistics, and explains how the six
models behind it were built and evaluated.

![Position Prediction page](docs/screenshots/prediction.png)

## Authors

- **Mohamed Sherif**
- **Youssef Ahmed**

## Screenshots

| | |
|---|---|
| ![Splash screen](docs/screenshots/splash.png) | ![Compare all models](docs/screenshots/compare_models.png) |
| **Splash screen**: trains the models and shows the real progress | **Compare All Models**: all six models on the same player |
| ![Dashboard](docs/screenshots/dashboard.png) | ![Data Exploration](docs/screenshots/exploration.png) |
| **Dashboard**: dataset size, model accuracy, players per position | **Data Exploration**: data-quality checks and preprocessing |
| ![Hyperparameter Tuning](docs/screenshots/tuning.png) | ![Model Evaluation](docs/screenshots/evaluation.png) |
| **Hyperparameter Tuning**: 5-fold CV curves and the chosen values | **Model Evaluation**: metrics, confusion matrix, per-position results |

## Run

```
pip install -r requirements.txt
python gui.py
```

It runs from any folder (`python path/to/gui.py`). tkinter ships with Python on
Windows and macOS; on Linux install `python3-tk` (Ubuntu/Debian) or
`python3-tkinter` (Fedora).

Startup trains every model from the scripts (about 15 s). A splash screen shows
the real progress. If anything is missing (a script or the `dataset` file), the
splash shows the error and the folder it looked in.

Tests (no training needed): `python -m unittest discover tests`

The scripts also run on their own from the command line:

```
python positions.py            # data exploration, tuning summary, model comparison (charts in outputs/)
python supervised/knn.py       # one model: tuning, test metrics, confusion matrix
```

The SMOTE comparison at the end of `supervised/knn.py` needs the optional
`imbalanced-learn` package (`pip install imbalanced-learn`).

## Data preparation (`setup.py`)

All preprocessing happens once, in `setup.py`, and every model uses its result,
so all six models are trained and tested on exactly the same data:

1. Load the ARFF-style `dataset` file and convert every column to numbers;
   the class label is cast to int.
2. Drop rows without a label and duplicate rows.
3. Pass Success Rate = 0 means "no data" (players with 1–2 matches), so it is set to missing.
4. Keep **all 11 features** (none are dropped).
5. One stratified **80/20 train/test split** (`random_state = 42`): 2,888 training and 723 test players.
6. Fit a **median imputer** and a **StandardScaler** on the training split only,
   then apply them to the training and the test data.

The model scripts in `supervised/` do no preprocessing: they import the ready
`X_train` / `X_test` from `setup.py`, tune their hyperparameters with 5-fold
stratified CV on the training data, train, and evaluate on the test data.

## Pages

| Page | What it shows |
|------|---------------|
| **Position Prediction** (opens first) | Live prediction result with a pitch that highlights the predicted zone, a probability breakdown for all 4 positions, and the 11 statistics as sliders (type an exact value in the box next to each one). Every change re-predicts straight away. **ATT / MID / DEF / GK** load a real held-out player and show the ground truth; **Upload Player CSV** loads a player from a file. **Compare All Models** runs all 6 on the same input. **PREDICT POSITION** or **Enter** predicts on demand; **Clear Data** goes back to a typical (median) player |
| **Dashboard** | Players, features, positions, best model; test accuracy of every model; players per position |
| **Data Exploration** | Data-quality checks and what was done about each; class distribution; preprocessing decisions |
| **Hyperparameter Tuning** | 5-fold CV curves for KNN (K), Decision Tree and Random Forest (max_depth), the selected value and why |
| **Model Evaluation** | Comparison table (click a row), metrics, confusion matrix and per-position results for each model |

Input units (from the dataset header): Age in years, Height in cm, Matches as a count,
Minutes / Match in minutes, Pass Success Rate in %, all other features per match. Values outside the
plausible ranges in `setup.VALID_RANGES` are rejected with a message.

### Player CSV

The first row is used. Columns can be named as in the dataset (`Minutes/Match`)
or as on screen (`Minutes`), in any case; commas, semicolons and tabs all work.
An optional `class` / `position` column (0–3 or a name such as `Defender`) is
shown as the ground truth.

```
Age,Height,Matches,Minutes,Goals,Assists,Yellow Cards,Red Cards,Shots,Pass Success,Aerials Won,position
27,188,120,85.5,0.05,0.04,0.12,0.01,0.6,84.2,2.4,Defender
```

## Project layout

```
gui.py                 entry point
setup.py               all data prep: load, clean, 80/20 split, imputer + scaler (all 11 features kept)
supervised/            one script per model (tuning, training, evaluation; no preprocessing)
  knn.py, Logistic.py, tree.py, random_forest.py, gradient_boost.py, naive_bayes.py
positions.py           data exploration, data-quality report, model comparison
dataset                ARFF-style data file
out_of_position_icon.png, out_of_position_splash.jpg   branding
ui/
  app.py               window, splash, background loading, navigation
  models.py            ModelHub: reads the trained models and metrics from the scripts
  theme.py             colours, spacing scale, fonts, DPI scaling
  animations.py        non-blocking tweens on one shared ~60 fps clock, grouped so a page's animations stop when you leave it
  widgets.py           cards, inputs, sliders, dropdown, buttons, tables, responsive grid, scrolling page
  charts.py            bar chart, probability bars, line chart, confusion-matrix heatmap
  pitch.py             3D-perspective football pitch (FIFA proportions) with the predicted zone glowing
  player_csv.py        reads a player from a CSV file
  sidebar.py, splash.py, assets.py, winsys.py (Windows DPI / taskbar icon / dark title bar)
  pages/               one module per page
tests/                 Predict page and CSV reader tests
docs/screenshots/      screenshots used in this README
```

The GUI trains nothing itself: importing each script trains its model exactly as
the script does, and `ui/models.py` only reads the results. Values typed into the
Predict page go through the same imputer and scaler (`setup.prepare`) before the
model sees them. Change a model in its script and the GUI follows.

## Results (3,611 players, all 11 features, stratified 80/20 split, random_state = 42)

| Model | Test accuracy |
|-------|---------------|
| Gradient Boosting | 83.68 % |
| Random Forest (max_depth = 10) | 83.13 % |
| Logistic Regression | 82.57 % |
| KNN (K = 20) | 81.47 % |
| Decision Tree (max_depth = 7) | 79.53 % |
| Naive Bayes | 78.15 % |

Tested with Python 3.14, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4,
matplotlib 3.11.2 and Pillow 12.3.0. Other library versions can change the last
decimals.

## Position codes

| Code | Position |
|------|----------|
| 0 | Defender |
| 1 | Attacker (called "Forward" in the dataset header) |
| 2 | Goalkeeper |
| 3 | Midfielder |

The mapping is `POSITION_NAMES` in `ui/models.py`.
