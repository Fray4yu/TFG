import os
import glob
import sys
import pickle
import random
import numpy as np
import src.data as d
from sklearn.metrics import mean_absolute_error, mean_squared_error
 
 
test_bearing = sys.argv[1]
bucket_size = sys.argv[2]
exp_seed_str = sys.argv[3]
exp_seed = int(exp_seed_str)
scenario = sys.argv[4]
selected_model = sys.argv[5]
 
os.environ['PYTHONHASHSEED'] = str(exp_seed)
random.seed(exp_seed)
np.random.seed(exp_seed)
 
all_bearings = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09',
                'B10', 'B11', 'B12', 'B13', 'B14', 'B15', 'B16', 'B17']
 
# Nombre de la carpeta de cada modelo (el type(est).__name__ del entrenamiento)
model_names = {
    "dummy":  "DummyRegressor",
    "lineal": "LinearRegression",
    "lasso":  "Lasso",
    "svr":    "SVR",
    "gb":     "HistGradientBoostingRegressor",
    "rf":     "RandomForestRegressor",
    "xgb":    "XGBRegressor",
    "lgb":    "LGBMRegressor",
    "tcn":    "TCNRegressor",
    "gnn":    "GNNRegressor",
}
 
if selected_model not in model_names:
    sys.exit(f"Modelo '{selected_model}' no válido. Opciones: {list(model_names.keys())}")
model_name = model_names[selected_model]
 
if scenario == "op_norm":
    n_bins = 20
    scenario = os.path.join(scenario, "bin_number_" + str(n_bins))
elif scenario not in ("op_ignore", "op_feature"):
    sys.exit(f"Escenario '{scenario}' no válido. Opciones: op_ignore, op_norm, op_feature")
 
# Predicciones guardadas durante el entrenamiento
yhat_path = os.path.join("all_yhats", model_name, test_bearing,
                         "bucket_size_" + bucket_size, scenario,
                         "seed_" + exp_seed_str, "y_hat.npy")
 
if not os.path.isfile(yhat_path):
    sys.exit(f"No existe el fichero: {yhat_path}")
 
# Reconstrucción de y_test (no hace falta escalar X: solo importan las etiquetas)
X = {}
y = {}
for b_adr in glob.glob(os.path.join("data", "LDM", "fft", "*")):
    b_name = b_adr[-7:-4]
    X[b_name] = np.load(b_adr)
    y[b_name] = d.rul_calculator(X[b_name].shape[0])
 
with open(os.path.join("transition_times", "bucket_size_20", "seed_0", test_bearing + ".pkl"), 'rb') as f:
    transition_times = pickle.load(f)
 
train_bearings = np.setdiff1d(all_bearings, test_bearing).tolist()
 
X_healthy, X_unhealthy, y_healthy, y_unhealthy = d.data_cutter(X, y, transition_times)
_, _, _, y_test = d.my_train_test_split(X_unhealthy, y_unhealthy, train_bearings, test_bearing)
 
y_true = np.asarray(y_test, dtype=float).ravel()
y_pred = np.asarray(np.load(yhat_path), dtype=float).ravel()
 
if y_true.shape != y_pred.shape:
    sys.exit(f"Tamaños distintos: y_test={y_true.shape}, y_hat={y_pred.shape}")
 
# Métricas
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
 
linea = "/".join([model_name, test_bearing, "bucket_size_" + bucket_size,
                  scenario, "seed_" + exp_seed_str])
resultado = (f"{linea}: MAE={mae}, RMSE={rmse}")
 
print(resultado)
 
# Guardado: <MÉTRICA>/<Modelo>/<op>/seed_<n>/<MÉTRICA>.txt
clave = test_bearing
 
for metrica, valor in (("MAE", mae), ("RMSE", rmse)):
    carpeta = os.path.join(metrica, model_name, scenario, "seed_" + exp_seed_str)
    os.makedirs(carpeta, exist_ok=True)
    fichero = os.path.join(carpeta, metrica + ".txt")
 
    # Si ya había un valor para este rodamiento, se sustituye (no se duplica)
    valores = {}
    if os.path.isfile(fichero):
        with open(fichero) as f:
            valores = dict(l.strip().split(": ", 1) for l in f if ": " in l)
    valores[clave] = str(valor)
 
    with open(fichero, "w") as f:
        for k in sorted(valores):
            f.write(f"{k}: {valores[k]}\n")