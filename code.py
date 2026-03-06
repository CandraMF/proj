
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
import pmdarima as pm 
import itertools
import warnings
import os
from IPython.display import display

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# %%
# 1: Load Data
path_prefix = '../data/' 

idr_usd = pd.read_csv(f'{path_prefix}idr_usd_10years.csv')
balance_trade = pd.read_csv(f'{path_prefix}id_balance_of_trade.csv')
forex_reserves = pd.read_csv(f'{path_prefix}id_foreign_exchange_reserves.csv')
inflation = pd.read_csv(f'{path_prefix}id_inflation_rate.csv')
interest = pd.read_csv(f'{path_prefix}id_interest_rate.csv')

# %%
# 2: Preprocessing Data
idr_usd['date'] = pd.to_datetime(idr_usd['Date'])
idr_usd = idr_usd[['date', 'Close']].rename(columns={'Close': 'idr_usd'})

balance_trade['date'] = pd.to_datetime(balance_trade['date'])
balance_trade = balance_trade[['date', 'ID Balance of Trade']].rename(
    columns={'ID Balance of Trade': 'balance_trade'})

forex_reserves['date'] = pd.to_datetime(forex_reserves['date'])
forex_reserves = forex_reserves[['date', 'ID Foreign Exchange Reserves']].rename(
    columns={'ID Foreign Exchange Reserves': 'forex_reserves'})

inflation['date'] = pd.to_datetime(inflation['date'])
inflation = inflation[['date', 'ID Inflation Rate']].rename(
    columns={'ID Inflation Rate': 'inflation'})

interest['date'] = pd.to_datetime(interest['date'])
interest = interest[['date', 'ID Interest Rate']].rename(
    columns={'ID Interest Rate': 'interest'})

# %%
# 3: Gabungkan (Merge)
df_daily = idr_usd.copy()

df_daily = df_daily.sort_values('date')
balance_trade = balance_trade.sort_values('date')
forex_reserves = forex_reserves.sort_values('date')
inflation = inflation.sort_values('date')
interest = interest.sort_values('date')

df_daily = pd.merge_asof(df_daily,
                       balance_trade,
                       on='date',
                       direction='backward')

df_daily = pd.merge_asof(df_daily,
                       forex_reserves,
                       on='date',
                       direction='backward')

df_daily = pd.merge_asof(df_daily,
                       inflation,
                       on='date',
                       direction='backward')

df_daily = pd.merge_asof(df_daily,
                       interest,
                       on='date',
                       direction='backward')

df = df_daily.copy()

df = df.dropna()

print("Data harian berhasil digabungkan (merge) menggunakan merge_asof.")
display(df.head())
print(f"Total baris data harian: {len(df)}")

# %%
# 4: Analisis Cross-Correlation (CCF)
import statsmodels.api as sm

base_features = ['balance_trade', 'forex_reserves', 'inflation', 'interest']

df_diff = df.diff() 
y_diff_full = df_diff['idr_usd']

max_lags_to_check = 252 * 2
all_ccf_results = {}

fig, axes = plt.subplots(len(base_features), 1, figsize=(14, 10), sharex=True)
fig.suptitle('Analisis Cross-Correlation (CCF)\n(Target: idr_usd_diff vs Lagged Exogenous_diff)', fontsize=16)


for i, feature in enumerate(base_features):
    ax = axes[i]
    
    x_diff_full = df_diff[feature]
    
    paired_data = pd.concat([y_diff_full, x_diff_full], axis=1, keys=['y', 'x']).dropna()
    y_stat = paired_data['y']
    x_stat = paired_data['x']
    
    n_obs_stat = len(y_stat)
    
    if n_obs_stat < max_lags_to_check + 5: 
        print(f"Peringatan untuk '{feature}': Data valid tidak cukup ({n_obs_stat} obs) untuk CCF.")
        all_ccf_results[feature] = np.array([]) 
        continue

    conf_interval = 1.96 / np.sqrt(n_obs_stat)

    ccf_values = sm.tsa.stattools.ccf(y_stat, x_stat, 
                                        adjusted=False, nlags=max_lags_to_check)
    all_ccf_results[feature] = ccf_values
    
    lags = range(len(ccf_values)) 
    
    ax.bar(lags, ccf_values, width=0.2, label=f'CCF(y, {feature})')
    
    ax.axhline(conf_interval, color='blue', linestyle='--', linewidth=0.8)
    ax.axhline(-conf_interval, color='blue', linestyle='--', linewidth=0.8)
    ax.axhline(0, color='gray', linestyle='-', linewidth=0.5)
    
    ax.set_ylabel(f'Korelasi ({feature})')

axes[-1].set_xlabel('Lag (Bulan)')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

ccf_df = pd.DataFrame(all_ccf_results)
display(ccf_df)

# %%
# 5 : Pemilihan Fitur Lagged 
best_lags_map = {} 
final_selected_features = []
df_lagged = df.copy()

all_trials = []

for feature, ccf_values in all_ccf_results.items():
    ccf_subset = ccf_values[1:]
    
    if len(ccf_subset) > 0:

        for lag_idx, ccf_val in enumerate(ccf_subset, start=1):
            all_trials.append({
                "Feature": feature,
                "Lag": lag_idx,
                "CCF Value": ccf_val
            })

        best_lag_index = np.argmax(np.abs(ccf_subset))
        best_lag = best_lag_index + 1
        best_ccf_value = ccf_subset[best_lag_index]
        
        best_lags_map[feature] = best_lag
        
        feature_name = f'{feature}_lag{best_lag}'
        df_lagged[feature_name] = df_lagged[feature].shift(best_lag)
        final_selected_features.append(feature_name)
        
    else:
        all_trials.append({
            "Feature": feature,
            "Lag": None,
            "CCF Value": None
        })

df_trials = pd.DataFrame(all_trials)

display(df_trials.sort_values(["Feature", "Lag"]).reset_index(drop=True))

df_best_lags = pd.DataFrame.from_dict(best_lags_map, orient='index', columns=['Best Lag'])
display(df_best_lags)

df_lagged = df_lagged.dropna()

# %%
# 6: Kombinasi Fitur
model_performance = []

best_rmse = float('inf')
best_model_diagnostics = None
best_y_pred = None
best_ci = None
best_features_combo = None
best_y_test = None
best_y_train = None
best_coef_table = None
best_resid_tests = None

test_size = 252 * 2

all_feature_combos = []
for r in range(1, len(final_selected_features) + 1):
    combos = itertools.combinations(final_selected_features, r)
    all_feature_combos.extend(list(combos))

all_feature_combos.insert(0, ())

print (f"Total Kombinasi Fitur untuk Dicoba: {len(all_feature_combos)}")
display(pd.DataFrame(all_feature_combos, columns=[f'Feature_{i+1}' for i in range(len(final_selected_features))]).fillna('-'))

# %%
# 7: Loop Pelatihan & Evaluasi Kombinasi Fitur
y_train_baseline = df_lagged['idr_usd'].iloc[:-test_size]
X_train_baseline = None

model_performance = []

baseline_model = pm.auto_arima(
    y_train_baseline,
    exogenous=X_train_baseline,
    start_p=1, 
    start_q=1,
    test='adf',
    max_p=3, 
    max_q=3,
    m=5, 
    d=None, 
    D=None,
    seasonal=True,
    start_P=0, 
    start_Q=0,
    max_P=2, 
    max_Q=2,
    stepwise=True,
    suppress_warnings=True,
    error_action='ignore'
)

baseline_order = baseline_model.order
baseline_seasonal_order = baseline_model.seasonal_order

print(f"   Orde baseline harian: {baseline_order}{baseline_seasonal_order}")

for i, combo in enumerate(all_feature_combos):
    combo_list = list(combo)
    combo_name = ", ".join(combo) if combo else "SARIMA (Murni)"
    
    y = df_lagged['idr_usd']
    
    if not combo_list:
        X = None 
    else:
        X = df_lagged[combo_list]

    y_train = y.iloc[:-test_size]
    y_test = y.iloc[-test_size:]
    
    X_train = None if X is None else X.iloc[:-test_size]
    X_test = None if X is None else X.iloc[-test_size:]

    try:
        model = SARIMAX(
            y_train,
            exog=X_train,
            order=baseline_order,
            seasonal_order=baseline_seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        train_results = model.fit(disp=False)

        # --- Prediksi test
        pred = train_results.get_prediction(
            start=len(y_train), 
            end=len(y_train) + len(y_test) - 1, 
            exog=X_test
        )
        
        y_pred = pred.predicted_mean
        ci_df = pred.conf_int(alpha=0.05)
        ci_df.columns = ['lower idr_usd', 'upper idr_usd']

        y_pred.index = y_test.index 

        test_mae = np.mean(np.abs(y_test - y_pred))
        test_rmse = np.sqrt(np.mean((y_test - y_pred)**2))
        test_mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        y_prev = np.append([y_train.iloc[-1]], y_test.values[:-1])
        
        actual_direction = np.sign(y_test.values - y_prev)
        pred_direction = np.sign(y_pred.values - y_prev)
        
        test_da = np.mean(actual_direction == pred_direction) * 100

        model_performance.append({
            'Fitur': combo_name,
            'Orde Model': baseline_order,
            'Orde Musiman': baseline_seasonal_order,
            'MAE': test_mae,
            'RMSE': test_rmse,
            'MAPE (%)': test_mape,
            'DA (%)': test_da
        })
    
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_y_pred = y_pred
            best_ci = ci_df
            best_features_combo = combo_name
            best_y_test = y_test
            best_y_train = y_train
            
            fig_diag = plt.figure(figsize=(15, 10))
            fig_diag = train_results.plot_diagnostics(fig=fig_diag)
            plt.tight_layout()
            best_model_diagnostics = fig_diag
            plt.close(fig_diag)

            params = train_results.params
            bse = train_results.bse
            pvals = train_results.pvalues
            zstats = params / bse
            ci = train_results.conf_int(alpha=0.05)
            ci.columns = ['[0.025', '0.975]']
            coef_df = pd.concat([params.rename('coef'),
                                 bse.rename('std err'),
                                 zstats.rename('z'),
                                 pvals.rename('P>|z|'),
                                 ci], axis=1)
            best_coef_table = coef_df

            resid = train_results.resid
            lb = acorr_ljungbox(resid, lags=[10, 20, 30], return_df=True)
            lb.index = [f'lag {i}' for i in lb.index]
            dw = durbin_watson(resid)

            adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(resid, autolag='BIC')
            best_resid_tests = {
                'ljung_box': lb,
                'durbin_watson': dw,
                'adf': {
                    'stat': adf_stat,
                    'pvalue': adf_p,
                    'lags_used': adf_lags,
                    'n_obs': adf_nobs,
                    'crit_values': adf_crit
                }
            }
        
    except Exception as e:
        print(f"Gagal melatih model untuk {combo_name}: {e}")
        model_performance.append({
            'Fitur': combo_name,
            'Orde Model': baseline_order,
            'Orde Musiman': baseline_seasonal_order,
            'MAE': np.nan,
            'RMSE': np.nan,
            'MAPE (%)': np.nan
        })
# %%
# 8: Tampilkan Tabel Perbandingan Kinerja
results_df = pd.DataFrame(model_performance)
results_df = results_df.sort_values(by='RMSE', ascending=True)
print("\n=== PERBANDINGAN KINERJA MODEL ===")
display(results_df)

# %%
# 9: Ringkasan Parameter Model Terbaik 
print(f"Fitur terbaik: {best_features_combo}")
print(f"RMSE terbaik:  {best_rmse:.3f}")
print("Order digunakan:", baseline_order, "Musiman:", baseline_seasonal_order)

if best_coef_table is not None:
    print("\nKoefisien dan Signifikansi (training):")
    display(best_coef_table)

# Residu diagnostics
if best_resid_tests is not None:
    print("\n--- Diagnostik Residu (Training) ---")
    print("Durbin–Watson:", best_resid_tests['durbin_watson'])
    print("\nLjung–Box Q (H0: tidak ada autokorelasi residual):")
    display(best_resid_tests['ljung_box'])
    print("\nADF Residual (H0: ada unit root / tidak stasioner):")
    print("ADF stat:", best_resid_tests['adf']['stat'])
    print("p-value :", best_resid_tests['adf']['pvalue'])
    print("lags used:", best_resid_tests['adf']['lags_used'])
    print("n obs   :", best_resid_tests['adf']['n_obs'])
    print("critical values:", best_resid_tests['adf']['crit_values'])

print("\nPlot Diagnostik Model  (Data Training):")
if best_model_diagnostics:
    display(best_model_diagnostics)

# %%
# 10: Plot Hasil Forecast vs Aktual
plt.figure(figsize=(15, 8))

plt.plot(best_y_train.index, best_y_train, label='Data Training (Pink)')

plt.plot(best_y_test.index, best_y_test, label='Data Aktual (Test) (Oranye)', color='orange')

plt.plot(best_y_pred.index, best_y_pred, label=f'Forecast (Test) (Hijau)\nFitur: {best_features_combo}', color='green', linestyle='--')
    
plt.fill_between(
    best_y_test.index, 
    best_ci.iloc[:, 0], 
    best_ci.iloc[:, 1], 
    color='green', 
    alpha=0.1, 
    label='95% Confidence Interval'
)

plt.title('IDR/USD Forecast vs Aktual (Model Kombinasi)')
plt.xlabel('Tanggal')
plt.ylabel('IDR/USD')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()