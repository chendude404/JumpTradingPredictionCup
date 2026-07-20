import statsmodels.api as sm
import statsmodels.formula.api as smf
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

# 1. LOAD KNOCKOUT DATA
cornersmodeling = pd.read_csv('wc2026_knockout_cards_corners.csv', 
        usecols=['home','away','home_corners', 'away_corners', 'extra_time'])

cornersmodeling['home'] = cornersmodeling['home'].astype(str).str.strip().str.title()
cornersmodeling['away'] = cornersmodeling['away'].astype(str).str.strip().str.title()

homedf = pd.DataFrame({
    'team': cornersmodeling['home'],
    'opponent': cornersmodeling['away'],
    'corners': cornersmodeling['home_corners'],
    'extra_time': cornersmodeling['extra_time']
})

awaydf = pd.DataFrame({
    'team': cornersmodeling['away'],
    'opponent': cornersmodeling['home'],
    'corners': cornersmodeling['away_corners'],
    'extra_time': cornersmodeling['extra_time']
})

corners = pd.concat([homedf, awaydf], ignore_index=True)

# Ensure extra_time is numeric to prevent np.log from generating NaNs on string data
corners['extra_time'] = pd.to_numeric(corners['extra_time'], errors='coerce').fillna(0)
corners['log_exposure'] = np.log(np.where(corners['extra_time'] == 1, 120, 90))

# 2. LOAD MOVEMENT DATA
movementdf = pd.read_csv('wc2026distributionmovement.csv', 
        usecols=['Country', 'Passes', 'Receptions Under Pressure', 'Receptions In behind', 'Crosses', 'Crossing Accuracy', 'Linebreaks Attempted', 'Games Played'])

movementdf.columns = ['country', 'passes', 'receptions_under_pressure', 'receptions_in_behind', 'crosses', 'crossing_accuracy', 'linebreaks_attempted', 'games_played']
movementdf['country'] = movementdf['country'].astype(str).str.strip().str.title()

movementdf['passes_pg'] = movementdf['passes'] / movementdf['games_played']
movementdf['crosses_pg'] = movementdf['crosses'] / movementdf['games_played']
movementdf['receptions_in_behind_pg'] = movementdf['receptions_in_behind'] / movementdf['games_played']

team_attack_stats = movementdf[['country', 'games_played', 'passes_pg', 'crosses_pg', 'crossing_accuracy', 'receptions_in_behind_pg']]

# 3. LOAD DEFENSE DATA
def_df = pd.read_csv('wc2026attackingdefending.csv',
        usecols=['Country', 'Possession Control', 'Defensive Pressures Applied', 'Forced Turnovers'])

def_df.columns = ['country', 'possession_control', 'defensive_pressures_applied', 'forced_turnovers']
def_df['country'] = def_df['country'].astype(str).str.strip().str.title()

def_df = def_df.merge(team_attack_stats[['country', 'games_played']], on='country', how='left')

def_df['pressures_pg'] = def_df['defensive_pressures_applied'] / def_df['games_played']
def_df['turnovers_pg'] = def_df['forced_turnovers'] / def_df['games_played']

opp_defense_stats = def_df[['country', 'possession_control', 'pressures_pg', 'turnovers_pg']]

# Map FIFA codes
fifa_mapping = {
    'Mex': 'Mexico', 'Kor': 'South Korea', 'Cze': 'Czechia', 'Rsa': 'South Africa', 
    'Can': 'Canada', 'Qat': 'Qatar', 'Sui': 'Switzerland', 'Bih': 'Bosnia And Herzegovina', 
    'Bra': 'Brazil', 'Hti': 'Haiti', 'Sco': 'Scotland', 'Mar': 'Morocco', 
    'Aus': 'Australia', 'Tur': 'Turkey', 'Par': 'Paraguay', 'Ger': 'Germany', 
    'Civ': 'Ivory Coast', 'Ecu': 'Ecuador', 'Cuw': 'Curacao', 'Ned': 'Netherlands', 
    'Swe': 'Sweden', 'Tun': 'Tunisia', 'Jpn': 'Japan', 'Bel': 'Belgium', 
    'Irn': 'Iran', 'Nzl': 'New Zealand', 'Egy': 'Egypt', 'Esp': 'Spain', 
    'Ksa': 'Saudi Arabia', 'Uru': 'Uruguay', 'Cpv': 'Cape Verde', 'Fra': 'France', 
    'Irq': 'Iraq', 'Nor': 'Norway', 'Sen': 'Senegal', 'Arg': 'Argentina', 
    'Aut': 'Austria', 'Jor': 'Jordan', 'Dza': 'Algeria', 'Por': 'Portugal', 
    'Uzb': 'Uzbekistan', 'Col': 'Colombia', 'Cod': 'Dr Congo', 'Eng': 'England', 
    'Gha': 'Ghana', 'Pan': 'Panama', 'Cro': 'Croatia'
}

corners['team'] = corners['team'].map(fifa_mapping).fillna(corners['team'])
corners['opponent'] = corners['opponent'].map(fifa_mapping).fillna(corners['opponent'])

# 4. MERGE DATA
final_data = corners.merge(team_attack_stats.drop(columns=['games_played']), 
                           left_on='team', right_on='country', how='left')

final_data = final_data.merge(opp_defense_stats.add_prefix('opp_'), 
                              left_on='opponent', right_on='opp_country', how='left')

check_cols = ['corners', 'passes_pg', 'crosses_pg', 'crossing_accuracy', 'opp_possession_control', 'opp_pressures_pg', 'log_exposure']

# 5. DROP NANs
final_data = final_data.dropna(subset=check_cols).reset_index(drop=True)

if len(final_data) == 0:
    raise ValueError("Dataset is entirely empty after dropna().")

predictors = ['passes_pg', 'crosses_pg', 'crossing_accuracy', 'opp_possession_control', 'opp_pressures_pg']
formula = 'corners ~ passes_pg + crosses_pg + crossing_accuracy + opp_possession_control + opp_pressures_pg'

# 6. ESTIMATE NB DISPERSION
# This alpha is the negative-binomial (NB2) dispersion/shape parameter, distinct from the
# Ridge penalty strength selected via CV below. Estimated from an intercept-only NB fit.
dispersion_fit = smf.negativebinomial('corners ~ 1', data=corners).fit(disp=0)
nb_alpha = dispersion_fit.params['alpha']
print(f"\nEstimated NB dispersion (alpha): {nb_alpha:.4f}")

nb_family = sm.families.NegativeBinomial(alpha=nb_alpha)

# 7. CROSS-VALIDATE THE RIDGE PENALTY STRENGTH
# Predictors are standardized inside each fold (fit on train, applied to test) so the
# held-out fold never leaks into the scaler.
alpha_grid = np.logspace(-3, 1, 25)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_loglik = np.zeros(len(alpha_grid))
for train_idx, test_idx in kf.split(final_data):
    train_df = final_data.iloc[train_idx].copy()
    test_df = final_data.iloc[test_idx].copy()

    fold_scaler = StandardScaler()
    train_df[predictors] = fold_scaler.fit_transform(train_df[predictors])
    test_df[predictors] = fold_scaler.transform(test_df[predictors])

    fold_model = smf.glm(formula=formula, data=train_df, family=nb_family,
                          offset=train_df['log_exposure'])

    for i, alpha in enumerate(alpha_grid):
        fold_res = fold_model.fit_regularized(method='l1', alpha=alpha, L1_wt=0.0)
        mu_test = fold_res.predict(test_df, offset=test_df['log_exposure'])
        cv_loglik[i] += nb_family.loglike_obs(test_df['corners'].values, mu_test.values).sum()

best_alpha = alpha_grid[np.argmax(cv_loglik)]
print(f"Cross-validated Ridge alpha: {best_alpha:.4f} "
      f"(mean held-out log-lik {cv_loglik.max() / kf.get_n_splits():.2f})")

# 8. OUT-OF-SAMPLE R^2 AT THE SELECTED ALPHA
# Re-run the same fold splits (same random_state, so identical folds) just for best_alpha,
# to get true held-out predictions rather than reusing anything seen during training.
y_true_oos, y_pred_oos = [], []
for train_idx, test_idx in kf.split(final_data):
    train_df = final_data.iloc[train_idx].copy()
    test_df = final_data.iloc[test_idx].copy()

    fold_scaler = StandardScaler()
    train_df[predictors] = fold_scaler.fit_transform(train_df[predictors])
    test_df[predictors] = fold_scaler.transform(test_df[predictors])

    fold_model = smf.glm(formula=formula, data=train_df, family=nb_family,
                          offset=train_df['log_exposure'])
    fold_res = fold_model.fit_regularized(method='l1', alpha=best_alpha, L1_wt=0.0)
    mu_test = fold_res.predict(test_df, offset=test_df['log_exposure'])

    y_true_oos.append(test_df['corners'].values)
    y_pred_oos.append(mu_test.values)

y_true_oos = np.concatenate(y_true_oos)
y_pred_oos = np.concatenate(y_pred_oos)

ss_res = np.sum((y_true_oos - y_pred_oos) ** 2)
ss_tot = np.sum((y_true_oos - y_true_oos.mean()) ** 2)
r2_oos = 1 - ss_res / ss_tot
print(f"Out-of-sample R^2 (CV, alpha={best_alpha:.4f}): {r2_oos:.4f}")

# Tolerance hit-rate: not an R^2 variant, a separate metric -- fraction of held-out
# predictions within 0.75 corners of the actual count.
tol = 0.75
hit_rate = np.mean(np.abs(y_true_oos - y_pred_oos) <= tol)
print(f"Held-out predictions within {tol} corners of actual: {hit_rate:.1%} "
      f"({np.sum(np.abs(y_true_oos - y_pred_oos) <= tol)}/{len(y_true_oos)})")

# 9. STANDARDIZE PREDICTORS ON THE FULL DATASET FOR THE FINAL FIT
scaler = StandardScaler()
final_data[predictors] = scaler.fit_transform(final_data[predictors])

# 10. FIT FINAL REGULARIZED GLM WITH THE CV-SELECTED RIDGE ALPHA
print(f"\nFitting GLM (Negative Binomial, dispersion alpha={nb_alpha:.4f}) "
      f"with cross-validated Ridge alpha={best_alpha:.4f}")

final_model = smf.glm(formula=formula, data=final_data, family=nb_family,
                       offset=final_data['log_exposure'])
results_regularized = final_model.fit_regularized(method='l1', alpha=best_alpha, L1_wt=0.0)

print("\nFinal Penalized Coefficients:\n", results_regularized.params)  