import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import pickle  # For saving the model

# Inputs pour les chemins des fichiers
train_file_path = input("Veuillez entrer le chemin du fichier de formation (Excel ou CSV) : ")
test_file_path = input("Veuillez entrer le chemin du fichier de test (Excel ou CSV) : ")

# Vérification de l'extension du fichier pour utiliser la bonne fonction de chargement
if train_file_path.endswith('.xlsx'):
    train_data = pd.read_excel(train_file_path)
else:
    train_data = pd.read_csv(train_file_path, sep=';')  # Spécifier le séparateur correct

if test_file_path.endswith('.xlsx'):
    test_data = pd.read_excel(test_file_path)
else:
    test_data = pd.read_csv(test_file_path, sep=';')  # Spécifier le séparateur correct

# Affichage des premières lignes des données d'entraînement
print(train_data.head())

# Vue d'ensemble des données
print(train_data.info())
print(train_data.describe())

# Vérifier les noms des colonnes
print("Colonnes du DataFrame :", train_data.columns)

# Visualisation de la distribution des prix de vente des maisons
plt.figure(figsize=(10, 6))
sns.histplot(train_data['SalePrice'], kde=True, bins=30)
plt.title('Distribution des prix de vente des maisons', fontsize=15)
plt.xlabel('Prix de vente')
plt.ylabel('Fréquence')
plt.show()

# Exclure les colonnes non numériques pour la matrice de corrélation
numeric_data = train_data.select_dtypes(include=[np.number])

# Visualisation de la matrice de corrélation
plt.figure(figsize=(14, 10))
correlation_matrix = numeric_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Matrice de corrélation des variables', fontsize=15)
plt.show()

# Imputation des valeurs manquantes
features_with_missing_values = ['LotFrontage']  # Assure-toi que ce soit les noms réels des colonnes
imputer = SimpleImputer(strategy='mean')
train_data[features_with_missing_values] = imputer.fit_transform(train_data[features_with_missing_values])
test_data[features_with_missing_values] = imputer.transform(test_data[features_with_missing_values])

# Création d'une nouvelle caractéristique : surface habitable totale
train_data['Total_Living_Area'] = train_data['GrLivArea'] + train_data['TotalBsmtSF']
test_data['Total_Living_Area'] = test_data['GrLivArea'] + test_data['TotalBsmtSF']

# Conversion des variables catégorielles en numériques
categorical_features = ['MSZoning', 'Street']  # Remplacer par les noms réels des colonnes
le = LabelEncoder()

for col in categorical_features:
    train_data[col] = le.fit_transform(train_data[col].astype(str))  # Conversion en string pour éviter les erreurs
    test_data[col] = le.transform(test_data[col].astype(str))

# Vérifie si la colonne 'SalePrice' existe avant de la supprimer
if 'SalePrice' in train_data.columns:
    # Alignement des données d'entraînement et de test
    train_data, test_data = train_data.align(test_data, join='inner', axis=1)

    # Séparation des caractéristiques (features) et de la cible (SalePrice)
    X = train_data.drop('SalePrice', axis=1)
    y = train_data['SalePrice']

    # Division des données en ensembles d'entraînement et de validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalisation des caractéristiques
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Initialisation et entraînement du modèle de RandomForest
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Paramètres de GridSearch pour l'optimisation du modèle
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    }

    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)

    # Meilleur modèle après la recherche
    best_model = grid_search.best_estimator_
    print(f"Meilleurs paramètres : {grid_search.best_params_}")

    # Évaluation du modèle
    y_pred = best_model.predict(X_val_scaled)
    print(f"Mean Squared Error : {mean_squared_error(y_val, y_pred)}")
    print(f"Mean Absolute Error : {mean_absolute_error(y_val, y_pred)}")
    print(f"R^2 Score : {r2_score(y_val, y_pred)}")

    # Sauvegarde du modèle
    with open('model.pkl', 'wb') as f:
        pickle.dump(best_model, f)

    print("Le modèle a été sauvegardé avec succès sous 'model.pkl'.")
else:
    print("La colonne 'SalePrice' n'existe pas dans le DataFrame.")
