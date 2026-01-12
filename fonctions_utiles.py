from typing import List
from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def deriv(t: float, y: List[float], N0: float, beta: float, alpha: float) -> List[float]:
    """
    Calcule les dérivées du modèle SIR (Susceptible, Infected, Recovered).

    Paramètres:
        t (float): Le temps actuel.
        y (List[float]): Une liste contenant les valeurs actuelles des compartiments [S, I, R].
                         S: Nombre de personnes susceptibles.
                         I: Nombre de personnes infectées.
                         R: Nombre de personnes rétablies.
        N0 (float): La taille totale de la population, utilisée pour la normalisation.
        beta (float): Le taux de transmission de la maladie.
        alpha (float): Le taux de rétablissement.

    Retour:
        List[float]: Une liste contenant les taux de variation pour chaque compartiment
                     [dS/dt, dI/dt, dR/dt].
    """
    S, I, R = y
    dSdt = -beta * S * I / N0
    dIdt = beta * S * I / N0 - alpha * I
    dRdt = alpha * I
    return [dSdt, dIdt, dRdt]

def deriv_seir(t: float, y: List[float], N0: float, beta: float, alpha: float, sigma: float) -> List[float]:
    """
    Calcule les dérivées du modèle SEIR (Susceptible, Exposed, Infected, Recovered).

    Ce modèle ajoute un compartiment 'Exposed' (E) au modèle SIR. Les individus
    exposés ont été infectés mais ne sont pas encore infectieux.

    Paramètres:
        t (float): Le temps actuel (pour compatibilité avec les solveurs d'EDO).
        y (List[float]): Liste des compartiments [S, E, I, R].
                         S: Susceptibles.
                         E: Exposés (infectés mais non-infectieux).
                         I: Infectés (et infectieux).
                         R: Rétablis.
        N0 (float): Taille totale de la population, utilisée pour la normalisation.
        beta (float): Taux de transmission.
        alpha (float): Taux de rétablissement.
        sigma (float): Taux de progression de 'Exposé' à 'Infecté' (1 / période d'incubation).

    Retour:
        List[float]: Liste des dérivées [dS/dt, dE/dt, dI/dt, dR/dt].
    """
    S, E, I, R = y
    dSdt = -beta * S * I / N0
    dEdt = beta * S * I / N0 - sigma * E
    dIdt = sigma * E - alpha * I
    dRdt = alpha * I
    return [dSdt, dEdt, dIdt, dRdt]

def deriv_msir(t: float, y: List[float], N0: float, beta: float, alpha: float, delta: float, pi: float, mu: float) -> List[float]:
    """
    Calcule les dérivées du modèle MSIR (Maternally-derived immunity, S, I, R).

    Ce modèle inclut une immunité passive à la naissance (M) et une dynamique
    vitale (naissances et décès). On suppose une population totale constante.

    Paramètres:
        t (float): Le temps actuel.
        y (List[float]): Liste des compartiments [M, S, I, R].
                         M: Immunité maternelle.
                         S: Susceptibles.
                         I: Infectés.
                         R: Rétablis.
        N0 (float): Taille totale de la population (constante).
        beta (float): Taux de transmission.
        alpha (float): Taux de rétablissement.
        delta (float): Taux de perte de l'immunité maternelle.
        pi (float): Taux de natalité.
        mu (float): Taux de mortalité.

    Retour:
        List[float]: Liste des dérivées [dM/dt, dS/dt, dI/dt, dR/dt].
    """
    M, S, I, R = y
    # Le taux de natalité (pi) et le taux de mortalité (mu) sont distincts.
    births = pi * N0

    dMdt = births - delta * M - mu * M
    dSdt = delta * M - (beta * S * I) / N0 - mu * S
    dIdt = (beta * S * I) / N0 - alpha * I - mu * I
    dRdt = alpha * I - mu * R
    return [dMdt, dSdt, dIdt, dRdt]

def deriv_sicr(t: float, y: List[float], N0: float, beta: float, gamma_i: float, gamma_c: float) -> List[float]:
    """
    Calcule les dérivées du modèle SICR (Susceptible, Infected, Carrier, Recovered).

    Ce modèle ajoute un état 'Porteur' (Carrier, C) après l'infection, avant le
    rétablissement complet. On suppose que seuls les infectés (I) sont contagieux.

    Paramètres:
        t (float): Le temps actuel.
        y (List[float]): Liste des compartiments [S, I, C, R].
                         S: Susceptibles.
                         I: Infectés.
                         C: Porteurs (ou convalescents).
                         R: Rétablis.
        N0 (float): Taille totale de la population, utilisée pour la normalisation.
        beta (float): Taux de transmission.
        gamma_i (float): Taux de transition de 'Infecté' à 'Porteur'.
        gamma_c (float): Taux de transition de 'Porteur' à 'Rétabli'.

    Retour:
        List[float]: Liste des dérivées [dS/dt, dI/dt, dC/dt, dR/dt].
    """
    S, I, C, R = y
    dSdt = -beta * S * I / N0
    dIdt = beta * S * I / N0 - gamma_i * I
    dCdt = gamma_i * I - gamma_c * C
    dRdt = gamma_c * C
    return [dSdt, dIdt, dCdt, dRdt]

def deriv_siqrd(t: float, y: List[float], N0: float, beta: float, alpha: float, delta: float, rho: float, kappa: float,mu : float) -> List[float]:
    """
    Calcule les dérivées du modèle SIQRD (Susceptible, Infected, Quarantined, Recovered, Deceased).

    Ce modèle étend SIR pour inclure la mise en quarantaine (Q) des infectés
    et les décès (D) dus à la maladie.

    Paramètres:
        t (float): Le temps actuel.
        y (List[float]): Liste des compartiments [S, I, Q, R, D].
                         S: Susceptibles.
                         I: Infectés (non mis en quarantaine).
                         Q: Mis en quarantaine.
                         R: Rétablis.
                         D: Décédés.
        N0 (float): Taille initiale de la population. La transmission est normalisée par N0.
        beta (float): Taux de transmission.
        alpha (float): Taux de rétablissement pour les infectés non mis en quarantaine.
        delta (float): Taux de mise en quarantaine des infectés.
        rho (float): Taux de rétablissement pour les personnes en quarantaine.
        kappa (float): Taux de mortalité pour les personnes en quarantaine.
        mu (float) : Taux de rechute des rétablis vers le compartiment des susceptibles (immunité temporaire).
        sigma (float) : Taux de perso
    Retour:
        List[float]: Liste des dérivées [dS/dt, dI/dt, dQ/dt, dR/dt, dD/dt].
    """
    S, I, Q, R, D = y
    
    # Hypothèses :
    # 1. Seuls les infectés non-quarantaine (I) sont contagieux.
    # 2. Les infectés (I) soit guérissent (alpha), soit sont mis en quarantaine (delta).
    #    Pour simplifier, on suppose qu'ils ne décèdent pas directement.
    # 3. Les personnes en quarantaine (Q) soit guérissent (rho), soit décèdent (kappa).
    N_chap = N0 - D  # Population effective (excluant les décès)
    infection_term = beta * S * I / N_chap

    dSdt = -infection_term + mu * R 
    dIdt = infection_term - (delta + alpha) * I
    dQdt = delta * I - (rho + kappa) * Q
    dRdt = alpha * I + rho * Q - mu * R
    dDdt = kappa * Q
    return [dSdt, dIdt, dQdt, dRdt, dDdt]

def erreur_siqrd(params,df_model_data,y0, N0,t_eval,alpha_fixe, rho_estime, kappa_estime,mu_fixe):
    """
    Fonction d'erreur (coût) à minimiser.
    Elle lance la simulation avec les paramètres donnés et retourne l'erreur
    quadratique moyenne entre le Q modélisé et le Q observé.
    
    Paramètres : 
        df_model_data : DataFrame contenant les données observées.
        params : liste des paramètres à optimiser [beta, delta]
        y0 : conditions initiales
        N0 : population totale
        t_eval : points temporels pour l'évaluation
        alpha_fixe : taux de guérison hors hôpital (fixé)
        rho_estime : taux de guérison hosp. (estimé)
        kappa_estime : taux de mortalité hosp. (estimé)
        mu_fixe : taux de rechute (fixé)
        
    Retourne : 
        erreur : erreur quadratique entre Q modélisé et Q observé 
    """
    beta, delta = params # Les paramètres à optimiser
    
    # Lancer la simulation
    solution = solve_ivp(
        fun=deriv_siqrd,
        t_span=[t_eval[0], t_eval[-1]],
        y0=y0,
        t_eval=t_eval,
        args=(N0, beta, alpha_fixe, delta, rho_estime, kappa_estime,mu_fixe)
    )
    
    # Extraire le Q modélisé
    Q_modele = solution.y[2]
    
    # Calculer l'erreur 
    erreur = np.sum((Q_modele - df_model_data['Q_observes'])**2)
    
    return erreur
