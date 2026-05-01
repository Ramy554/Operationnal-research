# ADEME VRP Optimization System

**Système d'Optimisation de Tournées de Véhicules pour l'ADEME**  
*Vehicle Routing Problem (VRP) Solver with Environmental Impact Analysis*

## Table des Matières

- [Description](#description)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du Projet](#structure-du-projet)
- [Algorithmes Disponibles](#algorithmes-disponibles)
- [Instances de Test](#instances-de-test)
- [Résultats et Analyses](#résultats-et-analyses)
- [Configuration Avancée](#configuration-avancée)
- [Dépannage](#dépannage)

## Description

Ce projet implémente un système complet d'optimisation de tournées de véhicules (VRP) développé pour l'ADEME (Agence de l'Environnement et de la Maîtrise de l'Énergie). Il intègre des algorithmes métaheuristiques avancés avec un calcul précis de l'impact environnemental, aligné sur les objectifs du protocole de Kyoto.

### Caractéristiques Principales

- **5 Algorithmes Avancés** : Recuit Simulé, Recherche Tabou, ALNS, Algorithme Génétique, Solveur Time Windows
- **Impact Environnemental** : Calcul CO2, consommation carburant, coûts carbone
- **Analyse Scientifique** : Validation VRPLIB, analyses statistiques, rapports automatiques
- **Gestion Trafic** : Matrices de congestion 24h, patterns réalistes
- **Visualisations** : Courbes de convergence, boxplots, rapports scientifiques

## Prérequis

### Système d'Exploitation
- Windows 10/11, macOS 10.14+, ou Linux Ubuntu 18.04+
- Python 3.8+ (recommandé : Python 3.9-3.11)

### Dépendances Python Requises (Essentielles)
```bash
numpy>=1.21.0        # Calculs numériques et matrices
matplotlib>=3.5.0    # Visualisations graphiques de base
pandas>=1.3.0        # Manipulation de données et analyses
seaborn>=0.11.0      # Visualisations statistiques
requests>=2.25.0     # Téléchargement d'instances VRPLIB
```

### Dépendances Optionnelles (Améliorent l'expérience)
```bash
plotly>=5.0.0        # Visualisations interactives avancées
networkx>=2.6.0      # Visualisations de graphes de routes
vrplib>=1.0.1        # Validation automatique instances VRPLIB
```

**Note** : Le système fonctionne sans les dépendances optionnelles, mais avec fonctionnalités limitées.

## Installation

### Option 1 : Installation Rapide
```bash
# Cloner ou télécharger le projet
cd "chemin/vers/projet"

# Installer les dépendances essentielles
pip install numpy matplotlib pandas seaborn requests

# Installer les dépendances optionnelles (recommandé)
pip install plotly networkx vrplib
```

### Option 2 : Environnement Virtuel (Recommandé)
```bash
# Créer un environnement virtuel
python -m venv ademe_vrp_env

# Activer l'environnement
# Windows:
ademe_vrp_env\Scripts\activate
# macOS/Linux:
source ademe_vrp_env/bin/activate

# Installer les dépendances essentielles
pip install numpy matplotlib pandas seaborn requests

# Installer les dépendances optionnelles
pip install plotly networkx vrplib
```

## Utilisation

### Exécution Interactive (Recommandée)

```bash
# Naviguer vers le répertoire du projet
cd "c:\Users\youruser\Projet RO"

# Lancer le script principal
python ademe_vrp_optimization.py
```

### Menu Interactif

Le script propose un menu interactif avec les options suivantes :

```
SÉLECTION D'INSTANCE VRPLIB
------------------------------------------------------------
Instances disponibles:
   1. A-n32-k5      - Instance VRPLIB petite (32 clients, 5 véhicules) (~2-5 min)
   2. A-n54-k7      - Instance VRPLIB moyenne (54 clients, 7 véhicules) (~5-15 min)  
   3. E-n76-k8      - Instance VRPLIB grande (76 clients, 8 véhicules) (~10-30 min)
   4. C1_2_1        - Instance Homberger moyenne (200 clients avec time windows) (~10-30 min)
   5. C1_10_1       - Instance Homberger large-scale (1000 clients avec time windows) (~30-90 min)

Options:
   a = Toutes les instances (suite complète)
   0 = Annuler

Choisir instance (ex: 1, 2, a):
```

### Modes d'Exécution

#### 1. **Test Simple** (1 algorithme, 1 run)
```
Sélectionner instance → Choisir 1 algorithme → Mode "simple"
Test rapide d'un seul algorithme
⏱️ Durée : 1-5 minutes selon taille instance
```

#### 2. **Test Multi-Runs** (1 algorithme, plusieurs runs)
```
Sélectionner instance → Choisir 1 algorithme → Mode "multi-runs" 
Analyse statistique robuste (5-10 runs)
Génération de statistiques et boxplots
⏱️ Durée : 5-15 minutes selon instance
```

#### 3. **Comparaison Multiple** (Plusieurs algorithmes)
```
Sélectionner instance → Choisir plusieurs algorithmes
Comparaison directe entre algorithmes
Analyse des performances relatives
⏱️ Durée : 5-30 minutes selon nombre d'algorithmes
```

#### 4. **Suite Complète** (Toutes instances)
```
Choisir option "a" → Tous algorithmes sur toutes instances
Test complet de validation
Rapport global de performance
⏱️ Durée : 60-300 minutes
```

### Exemples de Commandes

```bash
# Test simple sur instance A-n32-k5
python ademe_vrp_optimization.py
# Taper: 1 → Choisir 1 algorithme → Mode simple

# Test multi-runs sur E-n76-k8
python ademe_vrp_optimization.py  
# Taper: 3 → Choisir 1 algorithme → Nombre de runs: 10

# Comparaison de tous algorithmes sur instance moyenne
python ademe_vrp_optimization.py
# Taper: 2 → Sélectionner tous les algorithmes

# Suite complète sur toutes les instances
python ademe_vrp_optimization.py
# Taper: a → Tous algorithmes automatiquement testés
```

## Structure du Projet

```
Projet RO/
├── ademe_vrp_optimization.py          # Script principal (5000+ lignes)
├── ADEME_VRP_Optimization.ipynb       # Notebook éducatif
├── README.md                          # Ce fichier
├── test_*.py                          # Scripts de test individuels
├── results/                           # Résultats des exécutions
│   ├── {instance}_{timestamp}/
│   │   ├── convergence_curves_{instance}.png
│   │   ├── statistical_analysis_{instance}.png
│   │   ├── scientific_report_{instance}.md
│   │   └── performance_summary.json
├── vrplib_instances/                  # Instances VRPLIB officielles
│   ├── A-n32-k5.vrp                  # Instance 32 clients
│   ├── A-n54-k7.vrp                  # Instance 54 clients  
│   ├── E-n76-k8.vrp                  # Instance 76 clients
│   ├── A-n32-k5.sol                  # Solution optimale 32 clients
│   ├── A-n54-k7.sol                  # Solution optimale 54 clients
│   └── E-n76-k8.sol                  # Solution optimale 76 clients
├── homberger_*_customer_instances/    # Instances Homberger
│   ├── C1_*.TXT
│   ├── R1_*.TXT
│   └── RC1_*.TXT
└── __pycache__/                       # Cache Python
```

## Algorithmes Disponibles

### 1. **ALNSVRPSolver** (Adaptive Large Neighborhood Search)
- **Principe** : Destruction/reconstruction adaptive de segments de routes
- **Performance** : Généralement le meilleur algorithme, gaps 0.5-3%
- **Usage** : Recommandé pour toutes tailles d'instances, excellent sur 100+ clients

### 2. **TabuSearchVRP** (Recherche Tabou)
- **Principe** : Navigation avec mémoire tabou pour éviter les cycles
- **Performance** : Très robuste, gaps 1-4% selon instances
- **Usage** : Rapide et fiable, bon compromis qualité/temps

### 3. **SimulatedAnnealingVRP** (Recuit Simulé)
- **Principe** : Optimisation stochastique avec refroidissement contrôlé
- **Performance** : Gaps 2-6%, dépend fortement des paramètres
- **Usage** : Idéal pour tests rapides et instances petites/moyennes

### 4. **WorkingGeneticAlgorithmVRP** (Algorithme Génétique)
- **Principe** : Évolution de population avec crossover/mutation
- **Performance** : Gaps 2-5%, exploration diversifiée
- **Usage** : Bon sur instances complexes avec contraintes multiples

### 5. **BasicVRPSolver** (Solveur de Référence)
- **Principe** : Heuristique constructive simple (nearest neighbor amélioré)
- **Performance** : Gaps 8-15%, mais très rapide (quelques secondes)
- **Usage** : Baseline de comparaison, validation rapide

## Instances de Test

### Instances Augerat (A-series) - CVRP Classique
```
A-n32-k5    : 32 clients,  5 véhicules  | Optimal: 784   | Fichier: A-n32-k5.vrp/.sol
A-n54-k7    : 54 clients,  7 véhicules  | Optimal: 1167  | Fichier: A-n54-k7.vrp/.sol
```

### Instances Christofides & Eilon (E-series)
```
E-n76-k8    : 76 clients,  8 véhicules  | Optimal: 682   | Fichier: E-n76-k8.vrp/.sol
```

### Instances Homberger (C-series) - Time Windows
```
C1_2_1      : ~200 clients | Time Windows Clustered  | Best: Variable | Homberger format
C1_10_1     : ~1000 clients| Time Windows Large-scale| Best: Variable | Homberger format
```

**Note**: Les instances Homberger (.TXT format) sont dans les dossiers `homberger_*_customer_instances/`

### Instances Personnalisées
- Génération aléatoire avec paramètres configurables
- Support instances VRPLIB format standard
- Import fichiers .vrp et .txt

## Résultats et Analyses

### Fichiers de Sortie Automatiques

Chaque exécution génère dans `results/{instance}_{timestamp}/` :

#### 1. **Courbes de Convergence** (`convergence_curves_{instance}.png`)
```
Évolution objective vs temps pour chaque algorithme
Identification des vitesses de convergence  
🔍 Détection des plateaux et améliorations
```

#### 2. **Analyses Statistiques** (`statistical_analysis_{instance}.png`)
```
Boxplots des distributions de qualité
Comparaison médiane, quartiles, outliers
Validation robustesse sur runs multiples
```

#### 3. **Résultats Détaillés** (Affichage console)
```
=== RÉSULTATS FINAUX INSTANCE A-n32-k5 ===
Optimal connu: 784

ALNS-Optimized:
  • Coût: 791.2 (gap: 0.92%)
  • Temps: 8.3s
  • Routes: 5 véhicules utilisés

TabuSearch-Fixed:
  • Coût: 798.4 (gap: 1.84%)
  • Temps: 5.1s
  • Routes: 5 véhicules utilisés

TEST RÉUSSI - Critère gap < 7% respecté
```

#### 4. **Fichiers Générés** (Mode multi-runs uniquement)
```
results/A-n32-k5_20241115_143022/
├── convergence_A-n32-k5.png      # Courbes de convergence
├── boxplot_A-n32-k5.png          # Distributions statistiques  
└── results_A-n32-k5.json         # Données brutes
```

### Métriques de Performance

#### **Gap d'Optimalité**
```
Gap (%) = ((Solution - Optimal) / Optimal) * 100

🥇 Excellent  : Gap < 2%
🥈 Très bon   : Gap 2-5%  
🥉 Bon        : Gap 5-10%
À améliorer : Gap > 10%
```

#### **Impact Environnemental**
```
Émissions CO2 = Distance × Facteur_Véhicule
Réduction (%) = ((Baseline - Optimized) / Baseline) * 100
Coût Carbone = Réduction_CO2 × Prix_Carbone (25€/tonne)
```

## Configuration Avancée

### Variables d'Environnement Optionnelles

```bash
# Configuration timeout (secondes)
export VRP_TIMEOUT=300

# Répertoire de cache VRPLIB  
export VRPLIB_CACHE_DIR="./vrplib_cache/"

# Niveau de logging (DEBUG, INFO, WARNING, ERROR)
export VRP_LOG_LEVEL="INFO"

# Prix du carbone (€/tonne CO2)
export CARBON_PRICE=25.0
```

### Paramétrage Algorithmes

Les paramètres peuvent être modifiés dans le script :

```python
# Recuit Simulé
sa_params = {
    'initial_temp': 1000.0,
    'cooling_rate': 0.95,
    'min_temp': 0.1,
    'max_iterations': 10000
}

# Recherche Tabou
tabu_params = {
    'tabu_tenure': 10,
    'max_iterations': 1000,
    'neighborhood_size': 50
}

# ALNS
alns_params = {
    'max_iterations': 500,
    'time_limit': 120,
    'removal_operators': ['random', 'worst', 'cluster']
}
```

### Configuration Trafic

```python
# Matrices de trafic 24h personnalisées
traffic_mgr = TrafficManager(num_locations, time_slots=24)
traffic_mgr.set_rush_hour_pattern(
    morning_start=7.0, morning_end=9.0,    # Rush matin
    evening_start=17.0, evening_end=19.0,  # Rush soir  
    congestion_factor=1.6                   # Facteur congestion
)
```

## Dépannage

### Problèmes Courants

#### **"Module not found" Errors**
```bash
# Solution - installer dépendances essentielles
pip install numpy matplotlib pandas seaborn requests

# Vérification installation
python -c "import numpy, matplotlib, pandas, seaborn, requests; print('Dépendances essentielles OK')"

# Pour fonctionnalités complètes (optionnel)
pip install plotly networkx vrplib
python -c "import plotly, networkx, vrplib; print('Dépendances optionnelles OK')"
```

#### **"Instance introuvable" Errors**
```bash
# Vérifier présence des fichiers requis
ls vrplib_instances/A-n32-k5.vrp    # Instance
ls vrplib_instances/A-n32-k5.sol    # Solution optimale

# Si manquant, le script peut générer des instances synthétiques
# mais les performances seront différentes
```

#### **Timeout sur Grandes Instances (C1_10_1)**
```bash
# Normal pour 1000 clients - réduire nombre d'itérations si nécessaire
# ou choisir mode "simple" au lieu de "multi-runs"
```

#### **Erreurs d'Affichage Matplotlib**
```bash
# Sur serveurs sans GUI :
export MPLBACKEND=Agg
python ademe_vrp_optimization.py
```

### Logs et Diagnostic

```python
# Activer logs détaillés dans le script
import logging
logging.basicConfig(level=logging.DEBUG)

# Ou via variable d'environnement
export VRP_LOG_LEVEL=DEBUG
```

### Performance Optimale

#### **Recommandations Matériel**
- **CPU** : 4+ cœurs, 2.5+ GHz (Intel i5/AMD Ryzen 5 minimum)
- **RAM** : 8GB+ (16GB recommandé pour instances 500+ clients)  
- **Stockage** : SSD recommandé pour I/O performances

#### **Temps d'Exécution Typiques**
```
A-n32-k5 (32 clients):
• Mode simple: 30-90 secondes
• Mode multi-runs (10 runs): 5-10 minutes

A-n54-k7 / E-n76-k8 (54-76 clients):
• Mode simple: 1-3 minutes  
• Mode multi-runs (10 runs): 10-20 minutes

C1_2_1 (200 clients):
• Mode simple: 3-8 minutes
• Mode multi-runs: 20-40 minutes

C1_10_1 (1000 clients):
• Mode simple: 15-45 minutes
• Mode multi-runs: 60-180 minutes (déconseillé)
```

## Support et Contact

### Issues et Questions
- **Bugs** : Vérifier les logs et configurations
- **Performance** : Ajuster paramètres selon taille instance
- **Nouvelles fonctionnalités** : Consulter la documentation du code

### Ressources Additionnelles
- **VRPLIB** : [vrp.atd-lab.inf.puc-rio.br](http://vrp.atd-lab.inf.puc-rio.br/)
- **ADEME** : [ademe.fr](https://www.ademe.fr/)
- **Documentation VRP** : Toth & Vigo (2014) "Vehicle Routing: Problems, Methods, and Applications"

---

**Ce système contribue aux objectifs climatiques de l'ADEME et du protocole de Kyoto par l'optimisation intelligente des transports de marchandises.**

*Version : 2.0 | Dernière mise à jour : Novembre 2025*