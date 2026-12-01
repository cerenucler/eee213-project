from pathlib import Path
import sys
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error

# Keep the original row order and hold out the last 1,914 rows.
root = Path(__file__).resolve().parent
path = root / 'ccpp.csv'
if not path.exists():
    path = root.parent / 'ccpp.csv'
data = np.genfromtxt(path, delimiter=',', names=True, dtype=float)
features = ['AT', 'V', 'AP', 'RH']
X = np.column_stack([data[name] for name in features])
y = data['PE']
assert len(y) == 9568 and np.isfinite(X).all() and np.isfinite(y).all()
X_train, X_test = X[:7654], X[7654:]
y_train, y_test = y[:7654], y[7654:]

seed = 42
cv = KFold(n_splits=5, shuffle=True, random_state=seed)
grid = {'n_estimators': [50, 100, 200], 'max_features': [1, 2, 4], 'max_depth': [10, None]}
model = RandomForestRegressor(random_state=seed, bootstrap=True, criterion='squared_error', n_jobs=1)
search = GridSearchCV(model, grid, cv=cv, scoring='neg_mean_absolute_error', n_jobs=4, refit=True)
search.fit(X_train, y_train)
print('Training rows:', len(y_train), '| Test rows:', len(y_test))
print('Folds: 5 | Seed: 42 | Preprocessing: none')
print('Grid:', grid)
for p, m, s in zip(search.cv_results_['params'], search.cv_results_['mean_test_score'], search.cv_results_['std_test_score']):
    print(f'Validation {p}: {-m:.4f} +/- {s:.4f} MW')
print('Chosen:', search.best_params_)
print(f'Validation MAE: {-search.best_score_:.4f} +/- {search.cv_results_["std_test_score"][search.best_index_]:.4f} MW')
print(f'Training MAE: {mean_absolute_error(y_train, search.predict(X_train)):.4f} MW')
# Final evaluation only, after model selection.
print(f'Baseline test MAE: {mean_absolute_error(y_test, np.full(len(y_test), y_train.mean())):.4f} MW')
print(f'Test MAE: {mean_absolute_error(y_test, search.predict(X_test)):.4f} MW')
print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}')
