#import library
import os
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = 'obesity_data.csv'
if not os.path.exists(DATA_PATH):
    DATA_PATH = '/mnt/data/obesity_data.csv'

df = pd.read_csv(DATA_PATH)
target_col = 'Obesity'
feature_mappings = {
    'Gender': {'female': 0, 'male': 1},
    'family_history': {'no': 0, 'yes': 1},
    'FAVC': {'no': 0, 'yes': 1},
    'SMOKE': {'no': 0, 'yes': 1},
    'SCC': {'no': 0, 'yes': 1},
    'CAEC': {'no': 0, 'sometimes': 1, 'frequently': 2, 'always': 3},
    'CALC': {'no': 0, 'sometimes': 1, 'frequently': 2, 'always': 3},
    'MTRANS': {
        'public_transportation': 0,
        'walking': 1,
        'automobile': 2,
        'motorbike': 3,
        'bike': 4
    }
}
for col, mapping in feature_mappings.items():
    df[col] = df[col].str.lower().map(mapping)

feature_cols = [
    'Gender', 'Age', 'Height', 'Weight', 'family_history',
    'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O', 'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS'
]
X = df[feature_cols]
y = df[target_col]

target_encoder = LabelEncoder()
target_encoder.fit(y)
class_names = list(target_encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

configs = {
    'KNN': (
        KNeighborsClassifier(),
        {'n_neighbors': [3,5,7,9,11,13,15], 'weights': ['uniform','distance'], 'metric': ['euclidean','manhattan']}
    ),
    'SVM': (
        SVC(),
        {'C': [0.1,1,10,100], 'gamma': ['scale','auto',0.01,0.1], 'kernel': ['linear','rbf']}
    ),
    'Decision Tree': (
        DecisionTreeClassifier(random_state=42),
        {'criterion': ['gini','entropy'], 'max_depth': [None,5,10,15,20], 'min_samples_split': [2,5,10], 'min_samples_leaf': [1,2,4]}
    ),
    'Neural Network': (
        MLPClassifier(random_state=42, max_iter=1000),
        {'hidden_layer_sizes': [(50,), (100,), (50,50)], 'activation': ['relu','tanh'], 'solver': ['adam','sgd']}
    )
}

models = {}
results = {}
for name, (estimator, param_grid) in configs.items():
    print(f'\nTraining {name}...')
    verbose = 1 if name == 'Neural Network' else 0
    grid = GridSearchCV(estimator, param_grid, cv=5, scoring='accuracy' if name != 'Neural Network' else None, n_jobs=1, verbose=verbose)
    grid.fit(X_train_scaled, y_train)
    pred = grid.best_estimator_.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    models[name] = grid.best_estimator_
    results[name] = {
        'accuracy': acc,
        'best_params': grid.best_params_,
        'classification_report': classification_report(y_test, pred, output_dict=True)
    }
    print('Best params:', grid.best_params_)
    print('Accuracy:', round(acc * 100, 2), '%')
    print(classification_report(y_test, pred, target_names=class_names))

bundle = {
    'scaler': scaler,
    'feature_mappings': feature_mappings,
    'feature_cols': feature_cols,
    'categorical_cols': list(feature_mappings.keys()),
    'class_names': class_names,
    'models': models,
    'results': results
}

os.makedirs('/mnt/data/models_opsi2', exist_ok=True)
with open('/mnt/data/models_opsi2/obesity_model_bundle.pkl', 'wb') as f:
    pickle.dump(bundle, f)
for file_name, model_name in [('knn_model.pkl','KNN'),('svm_model.pkl','SVM'),('dt_model.pkl','Decision Tree'),('nn_model.pkl','Neural Network')]:
    with open(f'/mnt/data/models_opsi2/{file_name}', 'wb') as f:
        pickle.dump(models[model_name], f)
print('\nSaved models to /mnt/data/models_opsi2')
