# CI9 : Prévision de consommation électrique

Ilyes Belkhir, CSC8607

Données : Trindade, A. (2015). ElectricityLoadDiagrams20112014. UCI Machine Learning Repository, doi:10.24432/C58C86, licence CC BY 4.0. Version horaire préparée par l'enseignant : 321 clients, de 2012 à 2014.

## Exercice 0 : Mise en place

### 1. Les versions de `torch`, `transformers` et `chronos`, le GPU utilisé, et la ligne `Chronos-2-small` de la sortie de `ex0.sh`. La MAE de la médiane sur la sinusoïde vous paraît-elle raisonnable ?

| Élément | Valeur |
|---|---|
| python | 3.10.21 |
| torch | 2.14.1 (CUDA 13.0) |
| transformers | 5.20.2 |
| chronos-forecasting | 2.3.2 |
| GPU des jobs courts | NVIDIA L4, 23,7 Go |
| GPU des entraînements | NVIDIA H100 NVL |

```
Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 1366 ms sur CPU
```

Oui. L'erreur moyenne est de 0,017 pour une amplitude de 1, soit moins de 2 %. Le modèle a reconnu la période de 24 h sans aucun entraînement sur cette série. Elle n'est pas nulle car il ne connaît pas la formule, il prolonge une forme. Une sinusoïde sans bruit reste un cas facile.

## Exercice 1 : Regarder la série d'abord

![Trois clients](figs/clients.png)

### 1. Échelles : donnez la consommation moyenne du plus petit, du médian et du plus gros client. Pourquoi une MAE moyennée sur tous les clients serait-elle une mauvaise métrique ici ? Quel client la dominerait ?

| Client | Consommation moyenne |
|---|---|
| Plus petit (MT_347) | 2,46 kW |
| Médian | 147 kW |
| Plus gros (MT_362) | 50 133 kW |

Le rapport entre le plus gros et le plus petit est de 20 000. La MAE est en kW, donc une erreur de 1 % sur MT_362 pèse 500 kW, plus que toute la consommation du client médian. MT_362 représente à lui seul 24,6 % de la consommation totale et dominerait la moyenne. On mesurerait surtout la qualité de prévision sur ce client. Il faut une métrique sans unité, comme la MASE.

### 2. Saisonnalités : décrivez la semaine type. Quelle saisonnalité domine ? Le week-end se distingue-t-il nettement, en moyenne ? Quelle période m choisiriez-vous pour la naïve saisonnière, et pour l'échelle de la MASE ?

![Semaine type](figs/semaine_type.png)

Chaque jour a la même forme : un creux vers 4 h (0,62 fois la moyenne), une montée le matin, un plateau en journée et un pic vers 19 h (1,28 fois la moyenne).

| lun | mar | mer | jeu | ven | sam | dim |
|---|---|---|---|---|---|---|
| 0,999 | 1,007 | 1,009 | 1,010 | 1,022 | 0,997 | 0,955 |

La saisonnalité journalière domine largement : la consommation double entre le creux et le pic. Le week-end se distingue peu en moyenne. Le samedi est au niveau du lundi et le dimanche est environ 5 % sous les jours de semaine. C'est une moyenne sur tous les clients : un bureau et un commerce peuvent se compenser.

Je choisis m = 24 pour la naïve saisonnière et pour la MASE. J'ajoute la naïve m = 168 pour vérifier si la semaine apporte quelque chose.

### 3. Changements d'heure : que se passe-t-il à 1 h la nuit du dernier dimanche de mars, et la nuit du dernier dimanche d'octobre ? Ces valeurs sont-elles des mesures ? Faut-il les corriger avant d'entraîner un modèle, et si oui, avec quelle information ?

![Changements d'heure](figs/changement_heure.png)

| Nuit | 00 h | 01 h | 02 h |
|---|---|---|---|
| 2012-03-25 | 0,56 | 0,20 | 0,63 |
| 2013-03-31 | 0,56 | 0,19 | 0,64 |
| 2014-03-30 | 0,52 | 0,16 | 0,60 |
| 2012-10-28 | 0,86 | 1,07 | 0,59 |
| 2013-10-27 | 0,84 | 1,05 | 0,58 |
| 2014-10-26 | 0,89 | 1,12 | 0,62 |

En mars, la consommation s'effondre à 1 h. En octobre, elle double presque par rapport à un dimanche ordinaire (environ 0,62).

Ce ne sont pas des mesures. En mars, l'heure sautée n'existe pas et le fichier la remplit avec des zéros. En octobre, deux heures réelles sont additionnées dans une seule case. La valeur de mars n'est pas exactement nulle et celle de 00 h est un peu basse, ce qui ressemble à un décalage d'un quart d'heure dans le passage au pas horaire.

Il vaut mieux les corriger, car le modèle apprend sinon des creux et des pics qui n'existent pas. Les dates sont connues à l'avance par le calendrier, donc les utiliser n'est pas une fuite. On peut diviser la valeur d'octobre par deux et interpoler celle de mars entre les heures voisines du contexte. Il ne faut pas utiliser une moyenne calculée sur toute la série, qui contiendrait le futur. Dans ce TP, je garde les données telles quelles, pour tous les modèles. Aucune de ces nuits n'est dans une période de test, mais celle du 30 mars 2014 est dans le contexte des premières fenêtres du pli 1.

### 4. Zéros : combien de clients ont plus de 10 % d'heures à zéro, et que signifient ces zéros ? Que deviendrait la MASE d'un client dont la série d'entraînement est constante ?

6 clients ont plus de 10 % d'heures à zéro, et 8 en ont plus de 1 %. Un de ces clients n'a plus aucune valeur non nulle après le 23 septembre 2012, un autre après le 18 décembre 2014. Pour eux, les zéros indiquent sans doute un contrat arrêté ou un compteur muet. Les autres ont encore des valeurs fin 2014, donc ce sont plutôt des activités avec des périodes de fermeture. Le fichier ne permet pas de trancher.

Si la série d'entraînement est constante, la naïve saisonnière ne se trompe jamais. Le dénominateur de la MASE vaut 0 et la métrique n'est pas définie. Le code ajoute 0,001 pour éviter la division par zéro, mais la moindre erreur donnerait alors une MASE énorme qui fausserait la moyenne. Il faudrait exclure ce client.

## Exercice 2 : Un backtesting sans fuite

### 1. La sortie de `make_eval_windows.py` (dates, nombre de fenêtres, empreintes). Pourquoi l'empreinte (`sha`) de chaque pli est-elle recopiée dans chaque fichier de prédictions ?

| Pli | Entraînement | Fin de validation | Fin de test | Fenêtres val. / test | sha |
|---|---|---|---|---|---|
| 1 | 2012-01-01 au 2014-03-09 (19 176 h) | 2014-04-06 | 2014-05-04 | 8 988 / 8 988 | 079a44a0eed12fb4 |
| 2 | 2012-01-01 au 2014-07-06 (22 032 h) | 2014-08-03 | 2014-08-31 | 8 988 / 8 988 | 7a9a691a76f9b503 |
| 3 | 2012-01-01 au 2014-11-02 (24 888 h) | 2014-11-30 | 2014-12-28 | 8 988 / 8 988 | 50c49821067a0891 |

Tous les tests de `test_no_leak.py` passent sur les trois plis.

L'empreinte dépend du contenu des fenêtres de test. Si une seule valeur ou l'ordre des fenêtres change, elle change aussi. `evaluate.py` la compare et refuse les prédictions faites sur d'autres fenêtres. On est donc sûr que tous les modèles du tableau sont évalués sur exactement les mêmes cibles.

### 2. Question de réflexion (normalisation). (a) Quelle information sur le test une normalisation calculée sur toute la série ferait-elle passer dans l'entraînement ? (b) En production, pourriez-vous calculer cette normalisation globale ? (c) Le modèle utilise aussi RevIN : est-ce une fuite ? RevIN rend-il la normalisation par pli inutile ?

(a) Le niveau et la dispersion futurs de chaque client. Par exemple, un client s'arrête le 18 décembre 2014. Une moyenne calculée sur toute la série tient compte de ces zéros, donc les données d'entraînement normalisées dépendraient déjà de cet arrêt.

(b) Non. Le futur n'existe pas encore au moment de prévoir.

(c) RevIN n'est pas une fuite : il utilise la moyenne et l'écart-type du contexte, qui est entièrement connu au moment de prévoir. Il rend la normalisation par pli presque inutile pour l'entrée du réseau, car il recentre chaque fenêtre de toute façon. Elle garde un rôle dans la perte : sans elle, un gros client aurait des erreurs bien plus grandes et pèserait plus dans l'entraînement.

Prédiction : l'effet de la fuite de normalisation devrait être très faible, car RevIN annule presque tout ce qu'elle change.

### 3. Les contextes des fenêtres de test du pli 1 commencent deux semaines avant le 7 avril, donc dans la validation, et ceux du 8 avril contiennent le 7 avril, qui est dans le test. Est-ce une fuite ? Justifiez.

Non. Le 8 avril à minuit, la consommation du 7 avril est déjà connue. Un fournisseur l'utiliserait en vrai. La règle est que le contexte doit être antérieur à l'origine de la prévision, pas au début du test.

Ce serait une fuite si le modèle avait été entraîné ou réglé sur ces valeurs. Ce n'est pas le cas : les poids sont figés avant le test et ces valeurs servent seulement d'entrée.

### 4. Pourquoi ne pas tirer au hasard 10 % des fenêtres comme test, comme pour des images ?

Deux images sont indépendantes, pas deux fenêtres voisines. Avec un pas de 1, deux fenêtres qui se suivent partagent 359 heures sur 360. Une fenêtre de test aurait des voisines presque identiques dans l'entraînement, qui contiennent déjà sa cible. On mesurerait une capacité à interpoler, pas à prévoir. Le modèle apprendrait aussi sur des données postérieures au test.

## Exercice 3 : Baselines et métriques

### 1. Le tableau MASE et CRPS des trois baselines sur les trois plis. Quelle naïve saisonnière gagne, et sur quels plis ? Proposez une explication : quels jours la naïve m = 24 se trompe-t-elle forcément, et quels jours la naïve m = 168 ?

| Baseline | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 |
|---|---|---|---|---|---|---|
| naïve | 3,057 | 3,742 | 3,419 | 0,2541 | 0,2803 | 0,2339 |
| naïve m = 24 | 0,919 | 0,992 | 1,265 | 0,0639 | 0,0590 | 0,0891 |
| naïve m = 168 | 1,101 | 1,300 | 1,163 | 0,0905 | 0,0784 | 0,0768 |

La naïve journalière gagne en avril et en août. La naïve hebdomadaire gagne en décembre.

J'ai calculé la MASE de chaque jour de test pour comprendre (`analyse_jours.py`).

| Jour | naïve m = 24 | naïve m = 168 |
|---|---|---|
| 24 décembre | 1,80 | 1,75 |
| 25 décembre | 4,53 | 5,02 |
| 26 décembre | 5,05 | 0,71 |

Le 25, les deux se trompent : elles recopient un jour ordinaire. Le 26, la naïve journalière recopie Noël et se trompe encore, alors que l'autre recopie le vendredi précédent. Noël lui coûte donc deux jours au lieu d'un. Si je retire les 24, 25 et 26 décembre, la naïve journalière repasse devant sur le pli 3 (0,96 contre 1,00).

La naïve m = 24 se trompe à chaque changement de type de jour. Le lundi, elle recopie le dimanche : sa MASE moyenne y est de 1,24, contre environ 0,9 le mardi et le mercredi. Elle se trompe aussi les jours fériés et leur lendemain, comme à Pâques (1,58 le 20 avril, 1,48 le 21).

La naïve m = 168 se trompe les jours fériés et une semaine après. Surtout, elle recopie un niveau vieux d'une semaine. Le 4 août, au début des vacances, sa MASE est de 1,49.

### 2. La MASE de la naïve m = 24 n'est pas exactement 1 : pourquoi ? Que signifie une MASE de 0,8 ? Le WQL pèse-t-il les clients de la même façon que la MASE ?

Le dénominateur de la MASE est l'erreur de cette naïve sur l'entraînement, pas sur le test. Le mois de test peut être plus facile (0,919 en avril) ou plus difficile (1,265 en décembre) que la moyenne de l'historique.

Une MASE de 0,8 veut dire que l'erreur est 20 % plus faible que celle de la naïve saisonnière sur l'historique d'entraînement.

Non. La MASE est calculée par fenêtre puis moyennée, donc chaque client a le même poids. Le WQL divise la somme des erreurs par la somme des consommations, donc il pèse les clients selon leur volume. MT_362 compte à lui seul pour environ un quart.

### 3. Pourquoi la naïve (dernière valeur) est-elle si mauvaise à l'horizon de 24 heures ?

Elle recopie la valeur de 23 h sur toute la journée. Or la consommation varie du simple au double entre la nuit et le soir. La prévision est une ligne plate : trop haute la nuit, trop basse toute la journée. Elle serait correcte à l'horizon d'une heure, pas sur un cycle complet.

### 4. La couverture de l'intervalle à 80 % des baselines : est-elle de 80 % ? Donnez deux raisons pour lesquelles des quantiles de résidus appris sur la validation ne garantissent pas 80 % sur le test.

| Baseline | Pli 1 | Pli 2 | Pli 3 | Moyenne |
|---|---|---|---|---|
| naïve | 76,6 % | 80,6 % | 70,7 % | 76,0 % |
| naïve m = 24 | 77,8 % | 82,1 % | 75,3 % | 78,4 % |
| naïve m = 168 | 73,0 % | 79,2 % | 76,5 % | 76,3 % |

Elle est proche de 80 %, mais le plus souvent en dessous. C'est le pli de décembre qui est le plus bas pour deux baselines sur trois.

1. La série n'est pas stationnaire. Les erreurs de novembre ne ressemblent pas à celles de décembre, qui contient Noël.
2. Les quantiles sont estimés sur 28 jours seulement par client, et les erreurs d'une même journée sont liées entre elles. L'estimation est donc peu précise, surtout aux extrêmes.

## Exercice 4 : Quatre modèles entraînés

### 1. Du CI 4 au CI 9 : complétez le tableau de l'étape 1 (entrée, sortie, perte), et ajoutez une ligne « génération ». Calculez à la main le nombre de paramètres de chaque couche du `LSTMForecaster` (avec RevIN) et vérifiez avec la sortie de `train.py`.

| | CI 4 (texte, caractère suivant) | CI 9 (série, 24 prochaines heures) |
|---|---|---|
| Entrée | un indice parmi 95 : `nn.Embedding(vocab_size, embedding_dim)` | une valeur réelle : `nn.Linear(1, embedding_dim)` |
| Sortie | des logits à chaque pas : `self.fc(out)` | H × K = 216 quantiles au dernier pas : `self.fc(out[:, -1])` |
| Perte | entropie croisée | pinball sur 9 quantiles |
| Génération | récursive : on tire un caractère, on le réinjecte, on recommence | directe : les 24 heures sortent en un seul appel |

On ne génère pas pas à pas ici car les erreurs s'accumuleraient. À l'entraînement, le modèle ne voit que de vraies valeurs. En récursif, il recevrait ses propres prévisions. La sortie directe évite ce problème et ne demande qu'un passage dans le réseau.

| Couche | Calcul | Paramètres |
|---|---|---|
| RevIN | gamma + bêta | 2 |
| `embedding` | 1 × 64 + 64 | 128 |
| `rnn` | 4 × (256 × (64 + 256) + 2 × 256) | 329 728 |
| `fc` | 256 × 216 + 216 | 55 512 |
| Total | | 385 370 |

C'est bien la valeur affichée par `train.py`. Le facteur 2 × 256 vient de PyTorch, qui met deux vecteurs de biais par porte.

### 2. TCN : calculez le champ réceptif avec `receptive_field()`. Couvre-t-il le contexte ? Combien de blocs faudrait-il au minimum pour couvrir une semaine (168 pas) ?

R = 1 + 2 × (3 - 1) × (1 + 2 + 4 + 8 + 16 + 32 + 64) = 509. Il couvre le contexte de 336 heures.

| Blocs | 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| Champ réceptif | 61 | 125 | 253 | 509 |

Il faut 6 blocs pour couvrir une semaine. Il en faut 7 pour couvrir les deux semaines de contexte.

### 3. PatchTST : combien de tokens l'encodeur voit-il pour L = 336 ? Par quel facteur le coût de l'attention est-il réduit par rapport à un token par heure ? Où se trouvent la plupart des paramètres du modèle ?

(336 - 16) / 8 + 1 = 41 tokens. L'attention est quadratique, donc son coût est divisé par (336 / 41)² = 67.

La tête linéaire contient 41 × 128 × 216 + 216 = 1 133 784 paramètres, soit 74 % des 1 538 650 du modèle. L'encodeur Transformer n'en a que 397 440.

### 4. Indépendance par canal : combien de fenêtres d'entraînement distinctes le pli 1 offre-t-il ? Qu'apporte un seul modèle pour 321 clients, et que perd-on en ignorant les autres clients ?

(19 176 - 360 + 1) × 321 = 6 040 257 fenêtres. Elles se recouvrent beaucoup, donc elles sont loin d'être indépendantes. L'entraînement en tire 2 000 × 256 = 512 000, soit 8 %.

Un seul modèle profite des données de tous les clients. Il apprend des formes communes, surapprend moins, et peut prévoir un nouveau client sans réentraînement. Il n'y a aussi qu'un modèle à maintenir au lieu de 321.

On perd les liens entre clients. Une vague de froid ou un jour férié touche beaucoup de clients en même temps, mais chaque prévision l'ignore.

### 5. Résultats : ajoutez les quatre modèles au tableau de l'exercice 3. Lesquels battent la naïve saisonnière ? DLinear fait-il aussi bien que les modèles plus complexes ? Le meilleur pas est-il le dernier (TensorBoard) : le budget est-il suffisant ?

| Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 |
|---|---|---|---|---|---|---|
| naïve m = 24 | 0,919 | 0,992 | 1,265 | 0,0639 | 0,0590 | 0,0891 |
| naïve m = 168 | 1,101 | 1,300 | 1,163 | 0,0905 | 0,0784 | 0,0768 |
| DLinear | 0,816 | 0,892 | 1,055 | 0,0604 | 0,0568 | 0,0727 |
| LSTM | 0,963 | 1,046 | 1,179 | 0,0691 | 0,0645 | 0,0754 |
| TCN | 0,858 | 0,940 | 1,092 | 0,0628 | 0,0582 | 0,0723 |
| PatchTST | 0,789 | 0,855 | 0,999 | 0,0572 | 0,0509 | 0,0658 |

DLinear, le TCN et PatchTST battent la naïve journalière sur les trois plis. Le LSTM perd sur les deux premiers et ne gagne qu'en décembre, quand la naïve est gênée par Noël.

DLinear fait mieux que le LSTM sur tous les plis. Il bat aussi le TCN en MASE, et les deux sont presque à égalité en CRPS. Seul PatchTST le bat, sur les trois plis, avec dix fois plus de paramètres.

![Perte pinball de validation, pli 1](figs/val_pinball.png)

Le meilleur pas est le dernier pour 10 entraînements sur 12. Les exceptions sont DLinear (1 800) et PatchTST (1 400) sur le pli 2. Les courbes de DLinear et PatchTST sont presque plates à la fin, donc le budget leur suffit à peu près. Le LSTM descend encore nettement, de 0,093 à 0,091 sur les 200 derniers pas, et le TCN un peu aussi. Ces deux modèles sont sous-entraînés. Le mauvais résultat du LSTM vaut pour 2 000 pas, pas pour le LSTM en général.

### 6. Retour sur la question 2.2 (sortie de `ex4b.sh`) : comparez `dlinear-ref`, `dlinear-leakscaler` et `dlinear-leakwindows`. Votre prédiction était-elle juste ? Les fuites se voient-elles dans les chiffres ? Proposez des raisons, en pensant à RevIN, à la capacité de DLinear et à la part du test dans les fenêtres tirées.

| Modèle (pli 1) | MASE | CRPS |
|---|---|---|
| dlinear-ref | 0,816 | 0,0603 |
| dlinear-leakscaler | 0,817 | 0,0604 |
| dlinear-leakwindows | 0,813 | 0,0607 |
| dlinear, graines 1 et 2 | 0,814 et 0,820 | 0,0605 et 0,0616 |

La prédiction était juste. Les fuites ne se voient pas : les écarts sont plus petits que ceux entre deux graines. Une des fuites donne même une MASE meilleure et un CRPS moins bon.

- RevIN recentre chaque fenêtre, donc changer la normalisation par client ne change presque pas l'entrée du réseau.
- DLinear n'a que deux couches linéaires partagées par 321 clients. Il ne peut pas retenir des fenêtres particulières, il apprend une forme moyenne.
- Avec la fuite de fenêtres, seulement 2,7 % des fenêtres tirées ont une cible qui touche le test. Cela fait environ 14 000 tirages pour 223 000 fenêtres possibles, donc la plupart ne sont jamais vues.

Un grand modèle entraîné longtemps, sans RevIN, pourrait bien plus profiter de ces fuites.

### 7. Une fuite qui ne change presque pas les chiffres est-elle acceptable ? Argumentez.

Non. Je sais que l'effet est faible seulement parce que j'ai aussi fait tourner la version propre. Sans elle, je ne pourrais pas le savoir.

L'effet dépend aussi du modèle. Une fuite sans conséquence pour DLinear peut avantager un modèle plus gros, et la comparaison entre les deux serait faussée. Enfin, ce protocole est impossible en production, puisqu'il utilise le futur. Le corriger ne coûte rien.

## Exercice 5 : Chronos-2 en zéro-shot

### 1. Protocole : quelles précautions garantissent que Chronos-2 est évalué comme les autres modèles ? Chronos-2 accepte jusqu'à 8 192 pas de contexte : est-il équitable de le limiter à 336 ?

Il lit les mêmes fenêtres figées, avec la même empreinte. Il reçoit les mêmes 336 heures, prévoit les mêmes 24 heures et les mêmes 9 quantiles. Ses métriques sont calculées par le même `evaluate.py`. Il n'utilise ni l'entraînement ni la validation.

Limiter le contexte à 336 est équitable au sens où tous les modèles ont la même information. Mais cela ne montre pas ce que Chronos-2 peut faire de mieux. J'ai donc ajouté le bonus avec 2 048 heures.

| Contexte | MASE | CRPS | Inférence (s / 1 000 fenêtres) |
|---|---|---|---|
| 336 | 0,784 | 0,0514 | 1,21 |
| 2 048 | 0,759 | 0,0494 | 6,38 |

Le contexte long réduit l'erreur de 3 à 4 %, sur les trois plis, pour un temps 5 fois plus long. Ce résultat n'est pas comparable à celui des autres modèles, qui n'ont pas eu droit à ce contexte.

### 2. Résultats : MASE, CRPS et couverture des trois modèles Chronos-2 sur les trois plis. Comparez-les aux baselines et aux modèles entraînés.

| Modèle | Pli | MASE | CRPS | Couverture 80 % |
|---|---|---|---|---|
| chronos-2 | 1 | 0,716 | 0,0507 | 77,5 % |
| chronos-2 | 2 | 0,758 | 0,0460 | 78,1 % |
| chronos-2 | 3 | 0,878 | 0,0574 | 74,7 % |
| chronos-2-small | 1 | 0,731 | 0,0516 | 76,2 % |
| chronos-2-small | 2 | 0,798 | 0,0490 | 76,0 % |
| chronos-2-small | 3 | 0,987 | 0,0644 | 72,2 % |
| chronos-2-synth | 1 | 0,802 | 0,0576 | 75,0 % |
| chronos-2-synth | 2 | 0,841 | 0,0519 | 76,2 % |
| chronos-2-synth | 3 | 1,011 | 0,0647 | 72,1 % |

Les trois battent les baselines sur tous les plis. `chronos-2` est le meilleur partout : sa MASE moyenne est de 0,784, contre 0,881 pour PatchTST et 1,059 pour la naïve journalière. `chronos-2-small` bat aussi PatchTST sur les trois plis. `chronos-2-synth` fait jeu égal avec PatchTST (0,885 contre 0,881).

Leurs intervalles sont un peu trop étroits, surtout en décembre.

### 3. Contamination : consultez la table 6 de l'article de Chronos-2 (Ansari et al., 2025, arXiv:2510.15821). Electricity y figure-t-il ? Avec quelles fréquences et combien de séries ? Qu'en concluez-vous sur les résultats de `chronos-2` et `chronos-2-small` ? Que vous apprend la comparaison avec `chronos-2-synth` ?

Oui. Electricity figure dans la table avec 370 séries, aux fréquences 15 minutes, 1 heure, 1 jour et 1 semaine. Ce sont les 370 clients du jeu d'origine, donc nos 321 clients en font partie.

Les auteurs précisent que leur corpus ne recouvre pas les parties de test de GIFT-Eval, mais qu'il recouvre en partie ses parties d'entraînement. Cela ne protège pas nos plis, qui ont un autre découpage. Nos périodes de test ont donc pu être vues pendant le pré-entraînement.

Les résultats de `chronos-2` et `chronos-2-small` sont donc probablement optimistes. Ce n'est pas un vrai zéro-shot.

`chronos-2-synth` n'a vu que des données synthétiques et sert de témoin. Sans contamination possible, un modèle de fondation fait déjà aussi bien que PatchTST entraîné sur ces clients. C'est le résultat le plus solide de cet exercice.

L'écart entre `chronos-2` et `chronos-2-synth` est d'environ 11 % en MASE. Il mélange deux effets que je ne peux pas séparer : avoir déjà vu ces séries, et avoir appris sur beaucoup d'autres vraies séries.

### 4. Coût : temps d'inférence pour 1 000 fenêtres, sur CPU et sur GPU, à comparer au temps d'entraînement des modèles de l'exercice 4.

| Modèle | Matériel | Entraînement par pli (s) | Inférence (s / 1 000 fenêtres) |
|---|---|---|---|
| chronos-2-small | CPU, 4 cœurs | 0 | 3,65 |
| chronos-2-small | L4 | 0 | 0,48 (1,19 au premier appel) |
| chronos-2 | L4 | 0 | 1,21 |
| DLinear | H100 | 5 | 0,0003 |
| PatchTST | H100 | 12 | 0,0031 |
| TCN | H100 | 18 | 0,0105 |
| LSTM | H100 | 25 | 0,0062 |

Prévoir un pli avec `chronos-2` prend 11 s, à peu près le temps d'entraîner PatchTST sur ce pli. Mais l'entraînement ne se paie qu'une fois. Ensuite, PatchTST est environ 400 fois plus rapide par prévision. Une partie de cet écart vient du GPU, car la H100 est plus puissante que la L4.

Le premier appel de `chronos-2-small` sur GPU est plus lent, sans doute à cause de l'initialisation. Je retiens 0,48 s. Sur CPU, le petit modèle reste utilisable pour quelques milliers de séries.

## Exercice 6 : Prévision probabiliste et synthèse

### 1. Calibration : la couverture de l'intervalle à 80 % de chaque modèle. Quels modèles sont bien calibrés, lesquels sont trop confiants ou trop prudents ? À couverture comparable, lequel donne l'intervalle le plus étroit ?

| Modèle | Couverture | Largeur |
|---|---|---|
| chronos-2, attention entre clients | 79,3 % | 0,191 |
| TCN | 79,2 % | 0,251 |
| naïve m = 24 | 78,4 % | 0,233 |
| PatchTST | 77,4 % | 0,201 |
| DLinear | 77,2 % | 0,290 |
| chronos-2 | 76,7 % | 0,170 |
| naïve m = 168 | 76,3 % | 0,304 |
| LSTM | 76,2 % | 0,258 |
| chronos-2, contexte 2 048 | 76,2 % | 0,160 |
| naïve | 76,0 % | 0,925 |
| chronos-2-small | 74,8 % | 0,174 |
| chronos-2-synth | 74,4 % | 0,193 |

Aucun modèle n'atteint 80 % en moyenne. Ils sont tous un peu trop confiants, et aucun n'est trop prudent. Les mieux calibrés sont `chronos-2` avec attention entre clients et le TCN. Les plus éloignés sont `chronos-2-synth` et `chronos-2-small`.

Autour de 77 %, `chronos-2` a l'intervalle le plus étroit : 0,170, contre 0,201 pour PatchTST et 0,290 pour DLinear. Autour de 79 %, la version avec attention entre clients bat le TCN (0,191 contre 0,251). La naïve montre pourquoi il faut regarder les deux chiffres : sa couverture est correcte, mais son intervalle est presque aussi large que la consommation elle-même.

### 2. Croisements : quel taux de croisements de quantiles pour chaque modèle ? Pourquoi les modèles entraînés en ont-ils, et Chronos-2 très peu ? Le tri fait par `save_preds` peut-il dégrader la perte pinball ?

| Modèle | Croisements |
|---|---|
| DLinear | 9,08 % |
| PatchTST | 4,24 % |
| LSTM | 2,71 % |
| TCN | 0,93 % |
| chronos-2 | 0,14 % |
| chronos-2-synth | 0,13 % |
| chronos-2-small | 0,11 % |
| baselines | 0 % |

Dans nos modèles, les 9 quantiles sont 9 sorties séparées. Rien n'oblige la sortie 0,4 à rester au-dessus de la sortie 0,3. Quand l'intervalle est étroit, une petite erreur suffit à les inverser. Chronos-2 en a très peu car il a appris sur un corpus immense, donc ses quantiles sont mieux estimés. Le taux n'est pas nul, ce qui montre que l'ordre n'est pas garanti non plus. Les baselines n'en ont pas : elles ajoutent des quantiles empiriques, déjà triés.

Non, le tri ne peut pas dégrader la perte. Prenons deux niveaux a < b avec des prévisions croisées q1 > q2. Si on les échange, la somme des deux pertes baisse de (b - a) × (q1 - q2), qui est positif. Trier revient à faire plusieurs échanges de ce type. La perte moyenne sur les 9 quantiles ne peut donc que baisser ou rester égale.

### 3. Montrez que le CRPS d'une prévision ponctuelle (une distribution concentrée en un point ŷ) est |y - ŷ|. Qu'en déduisez-vous pour comparer un modèle ponctuel et un modèle probabiliste avec le CRPS ?

Le CRPS est l'intégrale sur z de (F(z) - 1{y ≤ z})².

Si toute la distribution est en ŷ, alors F(z) = 1{ŷ ≤ z}. Les deux fonctions valent 0 avant le plus petit des deux points et 1 après le plus grand. Leur différence au carré vaut 1 entre y et ŷ, et 0 ailleurs. L'intégrale est donc la longueur de cet intervalle, c'est-à-dire |y - ŷ|.

On retrouve la même chose avec nos 9 quantiles. S'ils sont tous égaux à ŷ, la moyenne des niveaux vaut 0,5 et (2/K) × la somme des pertes pinball donne aussi |y - ŷ|.

Le CRPS est donc la MAE étendue aux distributions. On peut comparer un modèle ponctuel et un modèle probabiliste sur la même échelle. Le second est avantagé s'il donne une incertitude juste, et pénalisé si ses intervalles sont faux ou trop larges.

### 4. Commentez la figure de `plot_forecast.py` : la largeur de l'intervalle varie-t-elle avec l'heure de la journée, pour chaque modèle ? Pourquoi les baselines ont-elles un intervalle de largeur constante ?

![Prévision du 15 décembre 2014, client MT_297](figs/prevision_2014-12-15_MT_297.png)

| Modèle | Largeur minimale (kWh) | Largeur maximale (kWh) | CRPS (kWh) |
|---|---|---|---|
| naïve m = 24 | 43,3 | 43,3 | 4,7 |
| DLinear | 17,0 à 0 h | 52,1 à 10 h | 6,4 |
| PatchTST | 20,1 à 3 h | 36,0 à 14 h | 5,6 |
| chronos-2 | 7,0 à 3 h | 40,7 à 16 h | 4,8 |

Pour les trois modèles neuronaux, l'intervalle est étroit la nuit et large en journée. C'est logique : la nuit, ce client consomme toujours à peu près la même chose. `chronos-2` est celui qui s'adapte le plus, avec un facteur 6 entre la nuit et l'après-midi. Son intervalle se voit à peine avant 5 h.

La baseline a une largeur constante car ses quantiles de résidus sont calculés par client, toutes heures confondues. Elle ajoute donc la même marge à 3 h et à 16 h. Elle est trop prudente la nuit. Calculer les résidus heure par heure corrigerait ce défaut.

Sur cette fenêtre, la naïve a le meilleur CRPS. Ce client est très régulier, donc recopier la veille marche bien ce jour-là. Un seul exemple ne permet pas de classer les modèles.

## Rapport final

### 1. Tableau général : tous les modèles, avec MASE, gain de MASE par rapport à la naïve saisonnière, CRPS (WQL), couverture et largeur à 80 %, en moyenne sur les trois plis avec l'écart entre plis. Précisez le protocole et le matériel.

| Modèle | MASE | Gain de MASE | CRPS (WQL) | Couverture 80 % | Largeur 80 % |
|---|---|---|---|---|---|
| chronos-2 | 0,784 ± 0,069 | +25,4 % | 0,0514 ± 0,0047 | 76,7 % | 0,170 |
| chronos-2-small | 0,839 ± 0,108 | +20,7 % | 0,0550 ± 0,0067 | 74,8 % | 0,174 |
| PatchTST | 0,881 ± 0,087 | +16,3 % | 0,0580 ± 0,0061 | 77,4 % | 0,201 |
| chronos-2-synth | 0,885 ± 0,090 | +16,0 % | 0,0581 ± 0,0052 | 74,4 % | 0,193 |
| DLinear | 0,921 ± 0,100 | +12,6 % | 0,0633 ± 0,0068 | 77,2 % | 0,290 |
| TCN | 0,963 ± 0,097 | +8,5 % | 0,0644 ± 0,0059 | 79,2 % | 0,251 |
| LSTM | 1,062 ± 0,089 | -1,1 % | 0,0697 ± 0,0045 | 76,2 % | 0,258 |
| naïve m = 24 | 1,059 ± 0,149 | 0 | 0,0707 ± 0,0132 | 78,4 % | 0,233 |
| naïve m = 168 | 1,188 ± 0,083 | -14,3 % | 0,0819 ± 0,0061 | 76,3 % | 0,304 |
| naïve | 3,406 ± 0,280 | -226,7 % | 0,2561 ± 0,0190 | 76,0 % | 0,925 |

Protocole :

- trois plis à origine glissante (avril, août et décembre 2014), 28 jours de validation puis 28 jours de test ;
- contexte L = 336 h, horizon H = 24 h, une origine par jour à minuit, 8 988 fenêtres de test par pli ;
- normalisation par client calculée sur l'entraînement du pli, plus RevIN ;
- 2 000 pas de 256 fenêtres, meilleur pas choisi sur la validation, graine 0 ;
- Chronos-2 sans aucun entraînement ;
- entraînements sur H100 NVL, Chronos-2 sur L4, baselines sur CPU.

### 2. Coût et précision : tableau des paramètres, du temps d'entraînement (somme des plis) et du temps d'inférence pour 1 000 fenêtres. Placez chaque modèle sur un graphique « coût total » contre « CRPS ». Quel gain de CRPS chaque modèle apporte-t-il par rapport à la naïve saisonnière, et à quel coût ? Les écarts entre modèles sont-ils plus grands que les écarts entre plis ?

| Modèle | Paramètres | Entraînement (s) | Inférence (s / 1 000) | Coût total (s) | Gain de CRPS |
|---|---|---|---|---|---|
| naïve m = 24 | 0 | 0 | 0,0033 | 0,09 | 0 |
| DLinear | 145 586 | 14 | 0,0003 | 14 | 10 % |
| TCN | 175 002 | 54 | 0,0105 | 54 | 9 % |
| LSTM | 385 370 | 75 | 0,0062 | 75 | 1 % |
| PatchTST | 1 538 650 | 37 | 0,0031 | 37 | 18 % |
| chronos-2-small | 27 934 624 | 0 | 0,72 | 19 | 22 % |
| chronos-2-synth | 118 985 888 | 0 | 1,22 | 33 | 18 % |
| chronos-2 | 119 477 664 | 0 | 1,21 | 33 | 27 % |

Le gain est calculé sur le CRPS moyen des trois plis. Le coût total est l'entraînement plus l'inférence sur les trois tests. La naïve (dernière valeur) n'est pas sur le graphique car son CRPS de 0,256 écraserait l'échelle.

![Coût total contre CRPS](figs/cout_crps.png)

Les points les plus intéressants sont en bas à gauche. DLinear apporte 10 % pour 14 s de calcul. `chronos-2-small` et `chronos-2` font mieux, pour un coût du même ordre que PatchTST. Le LSTM et le TCN sont dominés : plus chers et moins précis. Ce graphique correspond à trois mois de prévision. Plus on prévoit souvent, plus le coût d'inférence de Chronos-2 compte, et plus PatchTST devient avantageux.

L'écart-type entre plis (0,005 à 0,007 de CRPS) est du même ordre que l'écart entre modèles voisins. Mais tous les modèles neuronaux varient dans le même sens : août est le plus facile, décembre le plus difficile. Il faut donc comparer pli par pli. L'ordre `chronos-2`, `chronos-2-small`, PatchTST, DLinear est le même sur les trois plis. Par contre, le TCN et DLinear s'échangent sur le pli 3, et `chronos-2-synth` et PatchTST aussi. Ces écarts-là ne sont pas fiables.

### 3. Recommandation argumentée : un fournisseur d'électricité doit prévoir chaque soir la consommation du lendemain de 300 000 clients, avec des intervalles pour acheter son énergie. Quel modèle recommandez-vous, avec quel protocole de réentraînement et quelles mesures de suivi en production ? Que changeriez-vous si les données de ces clients étaient dans le corpus de pré-entraînement du modèle de fondation, ou s'il était sous une licence qui interdit l'usage commercial ?

Je recommande `chronos-2`, avec PatchTST en parallèle comme solution de secours.

Le coût n'est pas un obstacle. Avec mes mesures, 300 000 prévisions prendraient environ 6 minutes sur une seule L4, pour un calcul fait une fois par soir. C'est le modèle le plus précis, il n'a pas besoin d'être réentraîné, et un nouveau client est prévu dès qu'il a un peu d'historique. Sa licence Apache 2.0 permet l'usage commercial.

Il y a une condition : confirmer le gain sur les données du fournisseur, postérieures au pré-entraînement. Mes chiffres sont sans doute optimistes à cause de la contamination. Si l'écart avec PatchTST disparaît, je prendrais PatchTST, qui coûte beaucoup moins cher par prévision.

Mise en place :

- prévoir aussi directement la consommation totale du portefeuille. C'est elle qui sert à acheter l'énergie, et on ne peut pas l'obtenir en additionnant les quantiles des clients ;
- recaler les intervalles sur les 28 derniers jours, car la couverture est de 77 % au lieu de 80 % ;
- ajouter le calendrier des jours fériés. Le 25 décembre, la MASE de `chronos-2` monte à 3,91. Chronos-2 accepte des covariables connues dans le futur ;
- réentraîner PatchTST tous les mois avec tout l'historique, et ne remplacer la version en place que si elle est meilleure sur les 28 derniers jours.

Suivi en production :

- MASE et CRPS chaque jour, comparés à la naïve saisonnière ;
- couverture et largeur des intervalles ;
- dérive du niveau de consommation et de la distribution des entrées ;
- qualité des données : zéros, compteurs muets, nuits de changement d'heure ;
- durée du calcul.

Une alerte part si la couverture ou l'avance sur la naïve baisse pendant plusieurs jours, pas sur un seul jour férié.

Si les données des clients étaient dans le corpus, je ne ferais plus confiance à une évaluation sur l'historique. J'évaluerais seulement sur des données postérieures à la date de coupure du modèle. En attendant, je m'appuierais sur la version synthétique comme estimation prudente.

Si la licence interdisait l'usage commercial, je prendrais PatchTST. Il fait jeu égal avec `chronos-2-synth`, l'entreprise garde la maîtrise du modèle, et l'entraînement dure moins d'une minute sur mes données.

### 4. Limites : trois plis, une graine, aucun réglage d'hyperparamètres, contamination : lesquelles de vos conclusions sont solides, lesquelles ne le sont pas ?

Solides :

- la naïve journalière est une baseline sérieuse, que le LSTM ne bat pas avec ce budget ;
- PatchTST bat DLinear. C'est vrai sur les trois plis, et l'écart (0,04 de MASE) est bien plus grand que celui entre graines (moins de 0,01) ;
- un modèle de fondation sans contamination possible (`chronos-2-synth`) égale PatchTST sans entraînement.

Fragiles :

- l'avance de `chronos-2` sur PatchTST. Le classement est stable, mais sa taille est gonflée par la contamination, sans que je sache de combien ;
- le classement du LSTM et du TCN. Ils apprenaient encore à la fin du budget, avec un seul taux d'apprentissage essayé ;
- DLinear contre le TCN : l'écart change de sens selon le pli et la métrique ;
- les résultats de décembre. Trois jours autour de Noël suffisent à inverser le classement des deux naïves.

Trois plis ne couvrent que trois mois d'une seule année. Rien ne dit que l'ordre serait le même en janvier ou pendant une vague de froid. L'effet négligeable des fuites n'est montré que pour DLinear.

### 5. Bonus : `chronos-2` avec `--cross-learning` ou avec `--context-length 2048`, PatchTST ou DLinear avec 3 graines, DLinear sans RevIN avec et sans fuite de normalisation.

Chronos-2 :

| Variante | MASE | CRPS | Couverture | Largeur |
|---|---|---|---|---|
| contexte 336 | 0,784 | 0,0514 | 76,7 % | 0,170 |
| contexte 2 048 | 0,759 | 0,0494 | 76,2 % | 0,160 |
| attention entre clients | 0,823 | 0,0529 | 79,3 % | 0,191 |

Le contexte long aide, sans doute parce que le modèle voit 12 semaines au lieu de 2. L'attention entre clients dégrade la précision sur les trois plis. Ces clients sont très différents, et les mélanger apporte plus de bruit que d'information. Elle élargit les intervalles, ce qui améliore la couverture.

Graines :

| Modèle | MASE, graines 0 / 1 / 2 | CRPS, graines 0 / 1 / 2 |
|---|---|---|
| PatchTST | 0,881 / 0,875 / 0,881 | 0,0580 / 0,0578 / 0,0579 |
| DLinear | 0,921 / 0,919 / 0,919 | 0,0633 / 0,0635 / 0,0642 |

L'écart entre graines est très faible. L'écart entre PatchTST et DLinear est donc réel.

RevIN, DLinear sur le pli 1 :

| Variante | MASE | CRPS |
|---|---|---|
| avec RevIN | 0,816 | 0,0604 |
| sans RevIN | 0,823 | 0,0615 |
| sans RevIN, avec fuite de normalisation | 0,822 | 0,0615 |

RevIN aide un peu. Même sans lui, la fuite de normalisation ne se voit pas. RevIN n'est donc pas la seule explication de la question 4.6 : le niveau de la plupart des clients change sans doute peu entre l'entraînement et le reste de la série, et un modèle linéaire exploite mal ce genre d'information.