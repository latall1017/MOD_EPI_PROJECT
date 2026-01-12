# Projet de Modélisation Épidémiologique

Ce projet a pour but d'étudier et de mettre en œuvre différents modèles compartimentaux utilisés en épidémiologie, en partant du modèle SIR de base jusqu'à des modèles plus complexes. Le code de simulation pour le modèle SIQRD est en Python.

## 1. Architecture du Projet

Le projet est structuré de la manière suivante :

- `pdf_files` : Contient le compte rendu du projet ainsi que l'énoncé du devoir maison.
-   `fonctions_utiles.py`: Script Python contenant les définitions mathématiques de tous les modèles compartimentaux étudiés (SIR, SEIR, MSIR, SICR, SIQRD).
-   `data_covid_19.csv`: Fichier de données utilisé pour l'étude du modèle SIQRD.
- `work_1.ipynb` : Fichier contenant mon travail sur les données covid.
- `requirement.txt` : Fichier pour installer les packages nécessaires.
-   `README.md`: Ce fichier, qui sert de guide pour le projet.

## 2. Modèle SIQRD et Données COVID-19

Pour illustrer l'application pratique d'un modèle compartimental, nous avons modélisé la pandémie de COVID-19 dans le département d'Ille-et-Vilaine à l'aide d'un modèle SIQRD.

### Source des Données

Les données proviennent du portail ODiSSé de Santé publique France : Synthèse des indicateurs de suivi de la pandémie COVID-19.

Voici le lien : `https://odisse.santepubliquefrance.fr/explore/dataset/covid-19-synthese-des-indicateurs-de-suivi-de-la-pandemie-dep/table/`

### Traitement des Données

À partir de la base de données, nous avons extrait et agrégé les indicateurs pour le département d'Ille-et-Vilaine afin de les faire correspondre aux compartiments de notre modèle :

-   **I (Infectés)** : Corresponds au `Taux d'incidence` (nombre de cas positifs pour 100 000 habitants).
-   **Q (Quarantaine)** : Somme des `Hospitalisés` et des patients en `Réanimation`.
-   **R (Guéris)** : Corresponds aux `Retours à domicile`.
-   **D (Décédés)** : Corresponds aux `Décès à l'hôpital`.

La population totale **N** a été fixée à **100 000** pour correspondre à l'échelle du taux d'incidence.

Ensuite nous avons sélectionné une plage ou la tendance était sous forme d'une vague pour pouvoir utiliser le modèle.

La plage choisite était de `2020-09-01` à `2020-12-01`.

### Le Modèle SIQRD

Le modèle SIQRD (Susceptible, Infected, Quarantined, Recovered, Deceased) a été utilisé. Une particularité de notre modèle est l'ajout d'un terme de **perte d'immunité**, signifiant que les individus guéris peuvent redevenir susceptibles après un certain temps.

La population effective, notée $N_{eff} = N - D$, est utilisée pour calculer le taux de transmission, excluant ainsi les personnes décédées des interactions.

Voici le système d'équations différentielles qui régit le modèle :

```latex
\begin{cases}
\frac{dS}{dt} = - \beta \frac{S I}{N_{eff}} + \mu R \\[0.5em]
\frac{dI}{dt} = \beta \frac{S I}{N_{eff}} - (\delta + \gamma) I \\[0.5em]
\frac{dQ}{dt} = \delta I - (\rho + \kappa) Q \\[0.5em]
\frac{dR}{dt} = \gamma I + \rho Q - \mu R \\[0.5em]
\frac{dD}{dt} = \kappa Q
\end{cases}
```

Avec les paramètres suivants :
-   **$\beta$** : Taux de transmission.
-   **$\gamma$** : Taux de guérison des infectés (hors quarantaine).
-   **$\delta$** : Taux de mise en quarantaine (dépistage).
-   **$\rho$** : Taux de guérison des personnes en quarantaine.
-   **$\kappa$** : Taux de mortalité des personnes en quarantaine.
-   **$\mu$** : Taux de perte d'immunité.