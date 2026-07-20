import statsmodels.api as sm
import statsmodels.formula.api as smf
import pandas as pd
import numpy as np

cornersmodeling = pd.read_csv('wc2026_knockout_cards_corners.csv', 
        usecols=['home','away','home_corners', 'away_corners', 'extra_time'])
#cornersmodeling['log_exposure'] = np.log(np.where(cornersmodeling['extra_time'] == 1, 120, 90))
movementdf = pd.read_csv('wc2026distributionmovement.csv', 
        usecols = ['Country', 'Passes', 'Receptions Under Pressure', 'Receptions In behind', 'Crosses', 'Crossing Accuracy', 'Linebreaks Attempted', 'Games Played'])
#we shoudl assume log-link
movementdf = movementdf / movementdf["Games Played"] #per game averages
movementdf.columns = (movementdf.columns
                      .str.strip()
                      .str.lower()
                      .str.replace(' %', '', regex=False)
                      .str.replace(' ', '_', regex=False))

movementdf['passes_pg'] = movementdf['passes'] / movementdf['games_played']
movementdf['crosses_pg'] = movementdf['crosses'] / movementdf['games_played']
movementdf['receptions_in_behind_pg'] = movementdf['receptions_in_behind'] / movementdf['games_played']
movementdf['receptionsupppg'] = movementdf['receptions_under_pressure'] / movementdf['games_played']
movementdf['linebreakspg'] = movementdf['linebreaks_attempted'] /  movementdf['games_played']


team_attack_stats = movementdf[['country', 'games_played', 'passes_pg', 'crosses_pg', 'crossing_accuracy', 'receptions_in_behind_pg', 'receptionsuppg', 'linebreakspg']]

def_df = pd.read_csv('wc2026attackingdefending.csv')
def_df.columns = (def_df.columns.str.strip().str.lower()
                  .str.replace(' ', '_', regex=False)
                  .str.replace('(s)', 's', regex=False))

def_df = def_df.merge(team_attack_stats[['country', 'games_played']], on='country', how='left')

def_df['pressures_pg'] = def_df['defensive_pressures_applied'] / def_df['games_played']
def_df['turnovers_pg'] = def_df['forced_turnovers'] / def_df['games_played']

opp_defense_stats = def_df[['country', 'possession_control', 'pressures_pg', 'turnovers_pg']]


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

#WE ONLY PREDICT THE TOP 8 teams left, so
#  FRance, England, Switzerland, Belgium
#  Morocco Norway ARgentina Spain 


corners = pd.concat([homedf, awaydf], ignore_index=True)
corners['log_exposure'] = np.log(np.where(corners['extra_time'] == 1, 120, 90))

final_data = corners.merge(team_attack_stats.drop(columns=['games_played']), 
                           left_on='team', right_on='country', how='left')

# Attach defending stats to the opponent (adding 'opp_' prefix)
final_data = final_data.merge(opp_defense_stats.add_prefix('opp_'), 
                              left_on='opponent', right_on='opp_country', how='left')


alpha = smf.negativebinomial('corners ~ 1', data=corners).fit()
alpha_hat = alpha.params['alpha']
#alpha is 0.2237
formula = 'corners ~ passes_pg + crosses_pg + crossing_accuracy + opp_possession_control + opp_pressures_pg'

# Initialize the model using the log_exposure offset
model = smf.negativebinomial(
    formula=formula, 
    data=final_data,
    offset=final_data['log_exposure']
)

# Apply Ridge regularization (L1_wt=0 forces L2 penalty, alpha is the penalty weight)
results_ridge = model.fit_regularized(
    method='elastic_net', 
    alpha=0.1,  
    L1_wt=0.0   
)

# Print the penalized coefficients
print("Ridge Penalized Coefficients:\n", results_ridge.params)
print(alpha_hat)
#print(corners.tail(10))
print(model.summary())

