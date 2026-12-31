# CI8 : Recommandation de films

Ilyes Belkhir, CSC8607

## Exercice 0 : Mise en place

### 1. Les versions de `torch`, `faiss` et `numpy`, le GPU utilisé, et le résultat du test de FAISS (sortie de `ex0.sh`).

| Élément | Valeur |
|---|---|
| python | 3.10.21 |
| torch | 2.14.1 (CUDA 13.0) |
| numpy | 2.2.6 |
| faiss | 1.14.3, version CPU |
| tensorboard | 2.20.0 |
| GPU | NVIDIA L4, 23,7 Go |

FAISS et `torch.topk` donnent le même top-10 pour toutes les requêtes, en 11,2 ms pour 1 000 requêtes. Les deux bibliothèques cohabitent donc bien dans le même processus.

Les jobs courts ont tourné sur L4 et les entraînements sur H100 NVL.

## Exercice 1 : Préparer MovieLens-1M

### 1. Statistiques du jeu (journal de `ex1.sh`) : utilisateurs, films, interactions, densité, interactions par utilisateur (minimum, médiane, maximum), part des interactions captée par les 20 % de films les plus vus. Qu'en déduisez-vous sur la difficulté de battre la popularité ?

| | Toutes les notes | Notes ≥ 4 |
|---|---|---|
| Utilisateurs | 6 040 | 6 038 |
| Films | 3 706 | 3 533 |
| Interactions | 1 000 209 | 575 281 |
| Densité | 4,47 % | 2,70 % |
| Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 | 1 / 58 / 1 435 |
| Part des 20 % de films les plus vus | 65,2 % | 72,8 % |
| Interactions consécutives à la même date | 53,2 % | 43,0 % |
| Utilisateurs dont les deux derniers films sont ex aequo | 42,1 % | 31,5 % |

Les 20 % de films les plus vus concentrent 65 % des interactions. Le film de test a donc de bonnes chances d'être un film populaire. Une liste identique pour tout le monde part déjà avec un avantage, et un modèle doit apprendre de vraies préférences pour faire mieux.

### 2. Quelle part des interactions consécutives d'un même utilisateur ont exactement la même date ? Pour quelle part des utilisateurs les deux derniers films sont-ils ex aequo ? Que signifie alors « le dernier film vu » ? Pourquoi faut-il un départage déterministe, et quel effet ces ex aequo auront-ils sur un modèle séquentiel (exercice 5) ?

53,2 % des interactions consécutives ont la même date, à la seconde près. Les deux derniers films sont ex aequo pour 42,1 % des utilisateurs.

Personne ne regarde deux films dans la même seconde. La date est celle de la saisie de la note, pas celle du visionnage. Pour ces utilisateurs, « le dernier film vu » est seulement le film de plus grand identifiant parmi les derniers notés.

Sans départage déterministe, le film de test pourrait changer d'une préparation à l'autre. Les modèles ne seraient plus évalués sur les mêmes cibles.

Un modèle séquentiel va apprendre en partie l'ordre de saisie des notes. À l'intérieur d'un lot à la même date, il voit même les films triés par identifiant, un ordre que nous avons fabriqué nous-mêmes.

### 3. On garde toutes les notes, même 1 étoile. Comparez avec les statistiques de `data_r4` (seuil ≥ 4). Que change un seuil sur la définition d'un « positif » ? Sur ce que mesure l'évaluation ? Argumentez votre choix.

Avec le seuil, on perd 42 % des interactions et 173 films. La concentration augmente (72,8 % contre 65,2 %) et seuls 6 035 utilisateurs ont encore assez de films pour être évalués.

Sans seuil, un positif veut dire « a noté ce film ». Avec le seuil, il veut dire « a aimé ce film ». L'évaluation ne mesure donc pas la même chose : retrouver le prochain film noté, ou retrouver un film apprécié.

Je garde toutes les notes. Le TP porte sur des retours implicites, où l'on sait ce qui a été consommé mais pas si cela a plu. On garde aussi plus de données. Le défaut est qu'un film noté 1 étoile compte comme une bonne recommandation. Pour un vrai service, le seuil serait plus proche de ce que veut l'utilisateur.

## Exercice 2 : Évaluer correctement, et la baseline popularité

### 1. Recall@10, NDCG@10, Recall@20 et NDCG@20 de la popularité, sur tout le catalogue.

| Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
|---|---|---|---|
| 0,0353 | 0,0173 | 0,0636 | 0,0244 |

### 2. HR@10 de la popularité avec 100 négatifs échantillonnés (`HR@10_s100`). Comparez avec le Recall@10 sur tout le catalogue et expliquez l'écart à l'aide de la courbe du cours (« Le piège des 100 négatifs échantillonnés »).

Le HR@10 passe à 0,4363, soit 12 fois le Recall@10 sur tout le catalogue (0,0353). Le modèle est pourtant le même.

Avec 100 négatifs, on ne tire que 2,7 % du catalogue. Un film classé 200e a 199 films devant lui, mais seulement 5,4 en moyenne dans le tirage. Il finit donc presque toujours dans les 10 premiers.

| Rang réel du film de test | 50 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| Probabilité de succès au HR@10 échantillonné | 1,00 | 0,96 | 0,72 | 0,35 | 0,12 |
| Succès au Recall@10 sur tout le catalogue | 0 | 0 | 0 | 0 | 0 |

La métrique échantillonnée répond à une question plus facile : le film est-il à peu près dans les 300 premiers ? Elle ne dit rien sur le haut de la liste, qui est la seule partie affichée.

### 3. Popularité sans retirer les films déjà vus (`--no-filter`) : que se passe-t-il, et pourquoi ?

Le Recall@10 tombe de 0,0353 à 0,0164 et le NDCG@10 de 0,0173 à 0,0085. Les scores sont divisés par deux.

Les films les plus populaires sont justement ceux que l'utilisateur a le plus de chances d'avoir déjà vus. Ils prennent les premières places, alors que le film de test n'est jamais l'un d'eux. Celui-ci recule d'autant de rangs.

### 4. Modèle constant avec les ex aequo comptés contre le modèle, puis ignorés (`--ties optimistic`). Expliquez les deux valeurs. Quel modèle réel peut produire beaucoup d'ex aequo ?

| Ex aequo | Recall@10 | NDCG@10 |
|---|---|---|
| Comptés contre le modèle | 0,0 | 0,0 |
| Ignorés | 1,0 | 1,0 |

Tous les films ont le même score. Dans le premier cas, tous les films non vus passent devant la cible, qui finit dernière. Dans le second, aucun film n'a un score strictement plus grand, donc la cible est première pour tout le monde. Un modèle qui n'a rien appris obtient alors un score parfait, d'où le choix pessimiste.

En pratique, on trouve beaucoup d'ex aequo avec un modèle dont les embeddings se sont effondrés sur un même vecteur, une sortie saturée (ReLU à 0, sigmoïde à 1), ou des scores arrondis en basse précision. La popularité en produit aussi pour les films rares, qui ont souvent le même nombre de vues.

### 5. Popularité moyenne, couverture et ΔGAP de la popularité : vous les comparerez à ceux des modèles appris.

| Popularité moyenne | Couverture | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster |
|---|---|---|---|---|
| 0,416 | 5,3 % | +2,84 | +1,66 | +1,03 |

Les films recommandés ont été vus en moyenne par 42 % des utilisateurs. Seuls 198 films sur 3 706 sont recommandés au moins une fois. Le biais touche surtout les utilisateurs de niche : leurs recommandations sont presque 4 fois plus populaires que leur profil.

## Exercice 3 : Two-Tower, négatifs in-batch et FAISS

### 1. Résultats du test de la perte (étape 1). Expliquez les cinq valeurs. Pourquoi « vecteurs indépendants » est-elle au-dessus de log B ?

| Cas | Perte |
|---|---|
| utilisateur = film | 0,049 |
| vecteurs indépendants | 6,931 |
| tous égaux | 6,238 (log B = 6,238) |
| un film deux fois | 0,0 |
| logQ uniforme | 0,049 |

- Utilisateur = film : le positif a un cosinus de 1, donc un logit de 10. Les négatifs ont un cosinus proche de 0. La perte est presque nulle, il reste seulement le poids des 511 négatifs.
- Tous égaux : les 512 logits sont identiques. Le modèle choisit au hasard et la perte vaut log(512).
- Un film deux fois : la copie hors diagonale est masquée. Il ne reste que le positif, donc la perte est nulle. Cela montre que le masque marche.
- logQ uniforme : on retire la même constante à tous les logits. La softmax ne change pas, la perte non plus.
- Vecteurs indépendants : les cosinus ne valent pas exactement 0. En dimension 64 leur écart-type est de 1/8, soit 1,25 après division par tau. L'exponentielle favorise les grandes valeurs, donc quelques négatifs mieux placés par hasard gonflent le dénominateur. Le calcul théorique donne log B + 1,25²/2, soit environ 7,0, proche des 6,93 mesurés. Un modèle au hasard mais sûr de lui fait donc pire qu'un modèle qui hésite.

### 2. Tableau des quatre runs de `ex3.sh` : Recall@10, NDCG@10, `HR@10_s100`, popularité moyenne, couverture, ΔGAP par groupe, meilleure époque, durée. Ajoutez la popularité de l'exercice 2. Insérez les courbes TensorBoard du NDCG@10 de validation.

| Run | Recall@10 | NDCG@10 | HR@10_s100 | Pop. moy. | Couverture | ΔGAP N | ΔGAP D | ΔGAP B | Époque | Durée (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| popularité | 0,0353 | 0,0173 | 0,4363 | 0,416 | 5,3 % | +2,84 | +1,66 | +1,03 | | |
| sm | 0,0434 | 0,0204 | 0,5205 | 0,049 | 99,6 % | -0,88 | -0,74 | -0,47 | 5 | 0,41 |
| sm-logq | 0,0790 | 0,0394 | 0,7008 | 0,195 | 56,3 % | +0,13 | +0,25 | +0,27 | 16 | 0,40 |
| sm-logq-feat | 0,0823 | 0,0409 | 0,6944 | 0,193 | 58,2 % | +0,14 | +0,24 | +0,25 | 20 | 0,70 |
| sm-logq-t05 | 0,0775 | 0,0375 | 0,6656 | 0,181 | 66,0 % | +0,05 | +0,17 | +0,20 | 18 | 0,41 |

![NDCG@10 de validation des quatre Two-Tower](../images/val_ndcg_two_tower.png)

Sans correction, la courbe plafonne vers 0,025 dès la cinquième époque. Les trois runs avec logQ montent au-dessus de 0,04. Le run à tau = 0,05 part plus bas et progresse plus lentement que celui à 0,1. Le run avec features atteint son maximum à la dernière époque, il aurait pu continuer un peu.

### 3. Effet de la correction logQ (`sm` contre `sm-logq`) sur la précision et sur la popularité des recommandations. Expliquez le sens de l'effet à l'aide du cours (« Les négatifs in-batch sont des articles populaires »).

Le NDCG@10 passe de 0,0204 à 0,0394, presque le double. La popularité moyenne passe de 0,049 à 0,195 et la couverture descend de 99,6 % à 56,3 %.

Les négatifs sont les films des autres lignes du batch. Un film y entre aussi souvent qu'il est vu, donc les films populaires sont négatifs dans presque tous les batchs. Sans correction, le modèle apprend à les repousser et recommande la longue traîne : 23 % seulement de ses recommandations sont des films populaires. Or les films de test sont souvent populaires, donc la précision chute.

Retirer log Q(j) pendant l'entraînement compense cette fréquence de tirage. Les films populaires reviennent dans les listes (86 %) et le ΔGAP des utilisateurs de niche passe de -0,88 à +0,13, bien plus proche de leur profil.

Une couverture de presque 100 % n'est donc pas un bon signe en soi. Le run `sm` garde un seul avantage : sur les cibles hors des films populaires, son Recall@20 est de 0,105 contre 0,053.

### 4. Effet des features (`sm-logq-feat`) : comparez le Recall@20 restreint aux utilisateurs dont le film de test est hors des 20 % les plus vus (`R@20_tail`). Quel lien avec le cold-start ? Les features aident-elles en moyenne ?

| Run | NDCG@10 | Recall@20 | R@20_tail |
|---|---|---|---|
| sm-logq, graine 0 | 0,0394 | 0,1387 | 0,0533 |
| sm-logq, graine 1 | 0,0397 | 0,1401 | 0,0529 |
| sm-logq, graine 2 | 0,0397 | 0,1401 | 0,0513 |
| sm-logq-feat, graine 0 | 0,0409 | 0,1386 | 0,0570 |

Les features font monter le R@20_tail de 0,053 à 0,057. C'est un peu au-dessus des trois graines sans features. En moyenne le gain est très faible : le NDCG@10 gagne 0,001 et le Recall@20 ne bouge pas. Je n'ai qu'une graine avec features, donc je ne peux pas affirmer que l'écart est solide. L'entraînement est aussi 1,75 fois plus long.

Le lien avec le cold-start est le suivant. Un film peu vu a un embedding mal appris, et un film nouveau n'en a pas du tout. Le genre et l'année permettent de profiter de ce qui a été appris sur des films proches. Ici le vrai cold-start est presque absent, puisque chaque utilisateur a un historique et que presque tous les films ont été vus. Pour les films bien connus, l'identifiant suffit déjà.

### 5. FAISS : les listes sont-elles identiques à celles de PyTorch ? Latence en lot et par requête. Pourquoi la recherche en lot demande-t-elle autant de voisins (`k = …` dans le journal), et que coûte ce filtrage par sur-sélection ? Pourquoi un index exact suffit-il ici, et pas pour un catalogue de dix millions d'articles ?

Les listes sont identiques pour 100 % des utilisateurs et le Recall@10 est le même (0,0790).

| Mesure | Temps par requête |
|---|---|
| Lot de 6 040 requêtes, k = 2 323 | 314,8 µs (1 902 ms au total) |
| Requête isolée, k = 2 323 | 290 µs |
| Lot de 6 040 requêtes, k = 10 | 1,9 µs |

Un utilisateur a déjà vu 2 313 films. Pour être sûr qu'il lui reste 10 films après filtrage, il faut demander 2 313 + 10 voisins. FAISS prend un seul k pour tout le lot, donc tout le monde paie pour cet utilisateur alors que la médiane est de 96 films.

Le coût est énorme : environ 165 fois plus qu'avec k = 10. On demande 63 % du catalogue, donc presque un tri complet. Grouper les utilisateurs par taille d'historique réduirait déjà beaucoup ce temps. La mesure en lot varie aussi d'un job à l'autre : 92,5 µs par requête pour le même k lors de l'exercice 5.

Avec 3 706 films en dimension 64, une requête coûte 240 000 multiplications. L'index exact est donc suffisant. Son coût est linéaire : pour dix millions d'articles, mes 1,9 µs deviendraient environ 5 ms par requête en occupant les 4 CPU, soit 200 requêtes par seconde. Ce serait trop lent pour un service à fort trafic, et les vecteurs prendraient 2,6 Go. Il faut alors un index approximatif.

### 6. Bonus : rappel de l'index IVF par rapport à l'index exact selon `nprobe`, et gain de temps. Quel `nprobe` choisiriez-vous ?

| nprobe (sur 64) | Rappel de l'index | Temps par requête (µs) |
|---|---|---|
| 1 | 0,418 | 2,8 |
| 2 | 0,632 | 2,8 |
| 4 | 0,822 | 2,7 |
| 8 | 0,932 | 2,5 |
| 16 | 0,984 | 2,5 |
| 64 | 1,000 | 6,6 |
| index exact | 1,000 | 1,9 |

Il n'y a aucun gain de temps : l'index exact est plus rapide que toutes les versions IVF. Le catalogue est trop petit, choisir les cellules coûte plus cher que de tout parcourir. Le temps ne varie presque pas entre 1 et 16, les écarts sont du bruit de mesure.

Si je devais utiliser IVF, je prendrais `nprobe` = 16 : 98 % de rappel pour le même temps que 8. Ici je garde l'index exact.

## Exercice 4 : Pointwise, pairwise, listwise

### 1. Tableau BCE / BPR / softmax / softmax + logQ : moyenne et écart-type sur 3 graines du NDCG@10 et du Recall@10, popularité moyenne. L'écart entre les pertes est-il plus grand que l'écart entre les graines ?

| Perte | NDCG@10 | Recall@10 | HR@10_s100 | Popularité moyenne |
|---|---|---|---|---|
| BCE (pointwise) | 0,0317 ± 0,0017 | 0,0662 ± 0,0035 | 0,6654 ± 0,0088 | 0,223 |
| BPR (pairwise) | 0,0312 ± 0,0006 | 0,0630 ± 0,0008 | 0,6518 ± 0,0023 | 0,170 |
| softmax (listwise) | 0,0206 ± 0,0002 | 0,0437 ± 0,0020 | 0,5257 ± 0,0048 | 0,048 |
| softmax + logQ | 0,0396 ± 0,0002 | 0,0810 ± 0,0017 | 0,6987 ± 0,0021 | 0,195 |

Oui, sauf entre BCE et BPR. La softmax avec logQ est nettement devant et la softmax seule nettement derrière, avec des écarts de NDCG bien plus grands que les écarts-types. BCE et BPR ne sont séparés que de 0,0005 en NDCG, moins que l'écart-type de BCE. Je ne peux pas les départager.

### 2. Combien de négatifs chaque perte voit-elle par positif ? Reliez à la séance 7 (« négatifs = batch ») pour expliquer le classement observé.

| Perte | Négatifs par positif | Tirage |
|---|---|---|
| BCE | 1 | uniforme |
| BPR | 1 | uniforme |
| softmax in-batch | jusqu'à 1 023, moins les doublons masqués | selon la popularité |

Avec InfoNCE, la taille du batch règle le nombre de négatifs, donc la difficulté. Comparer le positif à un millier de films d'un coup apprend mieux à classer que de le comparer à un seul. C'est ce qui place la softmax avec logQ en tête.

Mais le nombre ne suffit pas. La softmax sans correction a autant de négatifs et finit dernière, parce que ses négatifs sont tirés selon la popularité. BCE et BPR n'ont qu'un négatif, mais il est uniforme et ne pénalise pas les films populaires. Il faut donc beaucoup de négatifs et corriger leur tirage.

### 3. Insérez la courbe `train/easy_frac` de BPR. Comment évolue-t-elle, et pourquoi ? Quel est le lien avec les triplets faciles de la séance 7 ? Quel remède proposeriez-vous ?

![Part de paires faciles de BPR](../images/easy_frac_bpr.png)

La part de paires faciles passe de 9 % à la première époque à 27 % à la deuxième, puis se stabilise à 35 % vers la dixième.

Le négatif est tiré uniformément, donc c'est souvent un film peu vu. Le modèle apprend vite à le placer loin derrière le positif.

Une paire est facile quand l'écart de score dépasse 4,6. Le gradient de BPR est proportionnel à 1 - σ(écart), donc il est alors inférieur à 1 % de son maximum. C'est le même problème que les triplets faciles : ils respectent déjà la marge et n'apprennent plus rien au modèle. Ici, un tiers de chaque batch ne sert presque à rien.

Comme remède, je tirerais plusieurs négatifs par positif en gardant les mieux notés par le modèle, ou je mélangerais des négatifs uniformes et des négatifs tirés selon la popularité. Il ne faut pas prendre les plus durs : un film non vu mais très bien noté est peut-être un film que l'utilisateur aimerait, donc un faux négatif.

### 4. Le classement des pertes est-il le même avec `HR@10_s100` (100 négatifs échantillonnés) ? Commentez à la lumière de Krichene et Rendle (2020).

Pour ces quatre pertes, oui : softmax + logQ, BCE, BPR, puis softmax seule.

Les écarts sont par contre écrasés. La softmax avec logQ bat BCE de 22 % en Recall@10 sur tout le catalogue, mais de 5 % seulement en HR@10 échantillonné.

Krichene et Rendle montrent que ces métriques ne sont pas cohérentes avec les métriques exactes et peuvent inverser deux modèles. Garder le même ordre ici est une chance, pas une garantie. Sur l'ensemble de mes modèles, des inversions apparaissent (voir la question 4 du rapport final).

## Exercice 5 : SASRec

### 1. SASRec face au meilleur Two-Tower et à la popularité, sur le même découpage : précision, popularité moyenne, couverture. Insérez la courbe du NDCG@10 de validation.

| Modèle | Recall@10 | NDCG@10 | Recall@20 | R@20_tail | Pop. moy. | Couverture |
|---|---|---|---|---|---|---|
| popularité | 0,0353 | 0,0173 | 0,0636 | 0,000 | 0,416 | 5,3 % |
| Two-Tower (sm-logq-feat) | 0,0823 | 0,0409 | 0,1386 | 0,057 | 0,193 | 58,2 % |
| SASRec | 0,3240 | 0,1874 | 0,4315 | 0,341 | 0,130 | 68,7 % |

![NDCG@10 de validation de SASRec](../images/val_ndcg_sasrec.png)

SASRec est 4,6 fois meilleur que le Two-Tower en NDCG@10 et 11 fois meilleur que la popularité. Il recommande aussi des films moins populaires et couvre plus de catalogue. L'écart est encore plus net sur les cibles peu populaires, avec 0,341 contre 0,057. L'entraînement dure 1,12 minute.

### 2. Ablation (`shuffled`) : l'ordre des séquences d'entraînement est mélangé à chaque époque. Quelle part du gain de SASRec vient de l'ordre ? Reliez à la question 1.2 (dates identiques).

Le NDCG@10 tombe de 0,1874 à 0,0352. Par rapport à la popularité, 89 % du gain vient donc de l'ordre. Sans l'ordre, SASRec passe même sous le Two-Tower avec logQ (0,0394).

Il faut rester prudent. 53 % des interactions consécutives ont la même date, donc les notes ont été saisies par lots. Le modèle apprend sans doute dans quel ordre le site présentait les films à noter, plus que l'ordre de visionnage. Dans un lot à la même date, notre tri par identifiant ajoute un indice : le film suivant a toujours un identifiant plus grand.

Le gain risque donc de ne pas se retrouver sur une vraie plateforme. Pour le vérifier, je pourrais départager les dates identiques au hasard, avec une graine fixe, et refaire l'entraînement.

### 3. Le run `padmask` ajoute `src_key_padding_mask`. Comparez sa perte à la première époque et ses métriques de test à celles du run `ce`. Puis lisez la sortie de `test_padmask.py` : que vaut la sortie de l'encodeur pour une séquence complétée à gauche, en mode entraînement et en mode évaluation ? Expliquez les métriques de `padmask`. Lisez enfin `rank_of_target` dans `common.py` : qu'obtiendrait ce modèle sans la dernière ligne de la fonction ?

| Run | Perte, époque 1 | Recall@10 | NDCG@10 | HR@10_s100 |
|---|---|---|---|---|
| ce (époque 190) | 7,6635 | 0,3240 | 0,1874 | 0,8291 |
| padmask (époque 1) | 7,6632 | 0,0091 | 0,0045 | 0,0974 |

La perte à la première époque est la même. L'entraînement ne montre donc aucun problème. Les métriques de test sont par contre presque nulles. Une partie de l'écart vient du nombre d'époques, mais ce n'est pas la cause principale.

| Appareil | Mode | Ligne avec remplissage | Ligne complète |
|---|---|---|---|
| CPU | entraînement | valeurs finies | valeurs finies |
| CPU | évaluation | NaN à toutes les positions | valeurs finies |
| GPU | entraînement | valeurs finies | valeurs finies |
| GPU | évaluation | NaN à toutes les positions | valeurs finies |

La première position d'une séquence complétée à gauche ne voit qu'elle-même à cause du masque causal. Comme c'est du remplissage, le second masque la cache aussi. Elle n'a plus aucune clé à regarder : la softmax porte sur des -∞ et donne 0/0, donc NaN.

En entraînement, cette version de PyTorch renvoie quand même une valeur finie. En évaluation, elle passe par un chemin de calcul rapide qui laisse passer le NaN. Il gagne ensuite toute la ligne, car un poids d'attention nul multiplié par NaN donne encore NaN.

Le modèle produit donc des NaN pour tous les utilisateurs qui ont moins de 200 films. Leur cible est classée dernière. Seuls ceux dont l'historique remplit les 200 positions ont de vrais scores, et ils donnent à eux seuls les 0,0091 de Recall@10. La couverture et le ΔGAP de ce run ne veulent rien dire, puisque la plupart des listes sont tirées de NaN.

Sans la dernière ligne de `rank_of_target`, toute comparaison avec NaN serait fausse. Aucun film ne passerait devant la cible et son rang vaudrait 0 - 1 = -1. Tous ces utilisateurs compteraient comme des succès, et le Recall@10 serait très élevé. Le NDCG serait même infini, car on diviserait par log2(-1 + 2) = 0. Un modèle cassé aurait l'air excellent.

### 4. Vérifiez avec la sortie de `retrieve_faiss.py` que FAISS retrouve les mêmes listes pour SASRec. Pourquoi le produit scalaire avec `item.weight`, non normalisé, convient-il quand même à `IndexFlatIP` ?

Oui : les listes sont identiques pour 100 % des utilisateurs, avec un Recall@10 de 0,3240 comme dans l'évaluation.

`IndexFlatIP` cherche les plus grands produits scalaires et ne suppose pas que les vecteurs sont normalisés. C'est exactement le score utilisé par SASRec à l'entraînement, donc le classement est le même. La norme d'un film fait partie de ce que le modèle a appris. Normaliser reviendrait à classer par cosinus et changerait les listes.

## Rapport final

### 1. Tableau général : tous les modèles, avec Recall@10, NDCG@10, Recall@20, NDCG@20, `HR@10_s100`, popularité moyenne, couverture, ΔGAP par groupe et durée d'entraînement.

Découpage leave-last-out, graine 0, trié par NDCG@10.

| Modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | Pop. moy. | Couv. | ΔGAP N | ΔGAP D | ΔGAP B | Durée (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SASRec | 0,3240 | 0,1874 | 0,4315 | 0,2145 | 0,8291 | 0,130 | 68,7 % | -0,19 | -0,16 | -0,17 | 1,12 |
| EASE (λ = 300) | 0,0972 | 0,0476 | 0,1642 | 0,0644 | 0,6882 | 0,231 | 37,5 % | +0,59 | +0,50 | +0,36 | 0,03 |
| Two-Tower logQ + features | 0,0823 | 0,0409 | 0,1386 | 0,0551 | 0,6944 | 0,193 | 58,2 % | +0,14 | +0,24 | +0,25 | 0,70 |
| Two-Tower logQ | 0,0790 | 0,0394 | 0,1387 | 0,0544 | 0,7008 | 0,195 | 56,3 % | +0,13 | +0,25 | +0,27 | 0,40 |
| Two-Tower logQ, tau = 0,05 | 0,0775 | 0,0375 | 0,1358 | 0,0521 | 0,6656 | 0,181 | 66,0 % | +0,05 | +0,17 | +0,20 | 0,41 |
| SASRec, ordre mélangé | 0,0702 | 0,0352 | 0,1194 | 0,0474 | 0,6818 | 0,185 | 70,4 % | -0,02 | +0,19 | +0,28 | 1,13 |
| BCE | 0,0695 | 0,0334 | 0,1174 | 0,0453 | 0,6753 | 0,222 | 49,0 % | +0,45 | +0,42 | +0,39 | 0,43 |
| BPR | 0,0632 | 0,0307 | 0,1132 | 0,0432 | 0,6543 | 0,170 | 58,6 % | -0,05 | +0,08 | +0,16 | 0,45 |
| Two-Tower sans logQ | 0,0434 | 0,0204 | 0,0808 | 0,0297 | 0,5205 | 0,049 | 99,6 % | -0,88 | -0,74 | -0,47 | 0,41 |
| Popularité | 0,0353 | 0,0173 | 0,0636 | 0,0244 | 0,4363 | 0,416 | 5,3 % | +2,84 | +1,66 | +1,03 | |

La durée d'EASE (1,7 s) comprend l'essai des quatre valeurs de λ et l'évaluation. La popularité n'a pas d'entraînement. Le run `padmask` n'est pas dans le tableau car ses scores sont invalides.

### 2. Biais de popularité : quels modèles amplifient la popularité par rapport aux profils, et pour quels groupes d'utilisateurs (niche, divers, blockbuster) ? Le meilleur modèle en NDCG est-il aussi le moins biaisé ? Appuyez-vous sur ΔGAP et la couverture.

La popularité, EASE et BCE amplifient la popularité pour les trois groupes, et le plus fort pour les utilisateurs de niche (+2,84, +0,59 et +0,45). Ce sont eux les plus mal servis.

Les Two-Tower avec logQ amplifient aussi, mais moins. Ce sont alors les groupes divers et blockbuster qui sont les plus touchés, autour de +0,25. BPR est le plus proche des profils, avec des écarts de -0,05 à +0,16.

Le Two-Tower sans logQ fait l'inverse : il recommande des films beaucoup moins populaires que les profils, jusqu'à -0,88 pour la niche. C'est aussi un biais.

SASRec est le meilleur en NDCG, mais pas le moins biaisé. Son ΔGAP est d'environ -0,18, plus loin de 0 que BPR. Il a par contre deux qualités : il n'amplifie pas la popularité et il traite les trois groupes de la même façon. Sa couverture est aussi bonne (68,7 %).

La couverture seule ne suffit pas pour juger. La plus élevée (99,6 %) est celle du plus mauvais modèle appris.

### 3. Coupure temporelle globale : nombre d'utilisateurs de validation et de test, part d'utilisateurs de test sans historique d'entraînement (journal de `ex1.sh`), et résultats des trois modèles. Le classement des modèles est-il le même qu'en leave-last-out ? Quel protocole reflète le mieux un déploiement, et pourquoi ? Que fait le Two-Tower (identifiants) pour un utilisateur sans historique d'entraînement, et SASRec ?

La coupure donne 523 utilisateurs en validation et 1 180 en test, contre 6 040 en leave-last-out. 171 utilisateurs de test (14,5 %) n'ont aucune interaction d'entraînement.

| Modèle | R@10 | NDCG@10 | R@20 | HR@10_s100 | R@20_tail | Pop. moy. | NDCG@10 en leave-last-out |
|---|---|---|---|---|---|---|---|
| SASRec | 0,0636 | 0,0324 | 0,1034 | 0,5619 | 0,065 | 0,103 | 0,1874 |
| Popularité | 0,0568 | 0,0309 | 0,0949 | 0,4805 | 0,000 | 0,340 | 0,0173 |
| Two-Tower logQ | 0,0398 | 0,0193 | 0,0746 | 0,4559 | 0,011 | 0,143 | 0,0394 |

Le classement change. La popularité passe devant le Two-Tower. SASRec reste premier, mais son NDCG est divisé par presque 6 et son avance sur la popularité devient très faible : 75 utilisateurs réussis contre 67 au Recall@10. Avec 1 180 utilisateurs et une seule graine, cet écart n'est pas significatif.

La coupure globale est la plus proche d'un déploiement. On entraîne sur le passé et on prédit le futur, pour tout le monde à la même date. En leave-last-out, le modèle voit des interactions d'autres utilisateurs postérieures à la cible. De plus, la cible suit souvent immédiatement l'historique, dans la même session de saisie, ce qui aide beaucoup SASRec.

Pour un utilisateur sans historique d'entraînement, l'embedding du Two-Tower n'a jamais reçu de gradient. Il garde sa valeur aléatoire, donc les recommandations sont arbitraires. Cela n'explique pas tout : même en ne comptant pas ces 171 utilisateurs, le NDCG ne dépasserait pas 0,023 s'ils ont tous échoué.

SASRec n'a pas d'embedding d'utilisateur. Il lit les films vus entre T_val et T_test et peut calculer une représentation sans réentraînement. Il lui faut seulement quelques films, déjà connus à l'entraînement.

Je n'interprète pas le ΔGAP des utilisateurs de niche sur ce découpage (+8,92 pour la popularité). Les utilisateurs sans historique ont un profil vide, compté à 0. Ils tombent tous dans le groupe niche et font exploser le ratio.

### 4. Les métriques échantillonnées : en vous appuyant sur toutes vos mesures, le classement des modèles en `HR@10_s100` est-il le même que sur tout le catalogue ?

Non. Les extrêmes sont les mêmes (SASRec premier, Two-Tower sans logQ et popularité derniers), mais le milieu change.

| Rang | NDCG@10, tout le catalogue | HR@10_s100 |
|---|---|---|
| 1 | SASRec | SASRec |
| 2 | EASE | Two-Tower logQ |
| 3 | logQ + features | logQ + features |
| 4 | Two-Tower logQ | EASE |
| 5 | logQ, tau = 0,05 | SASRec mélangé |
| 6 | SASRec mélangé | BCE |
| 7 | BCE | logQ, tau = 0,05 |
| 8 | BPR | BPR |
| 9 | Two-Tower sans logQ | Two-Tower sans logQ |
| 10 | Popularité | Popularité |

5 paires de modèles sur 45 sont inversées. Le cas le plus parlant est EASE : il bat le Two-Tower logQ de 21 % en NDCG@10, mais passe derrière avec 100 négatifs. Avec ce protocole, j'aurais choisi le mauvais modèle.

EASE place mieux les films en haut de liste. Le Two-Tower place plus souvent la cible dans les quelques centaines de premiers, ce que le HR échantillonné récompense autant.

### 5. Recommandation argumentée : une plateforme de vidéo à la demande a 10 millions d'articles et 50 ms par requête. Proposez une architecture (étages, modèles, pertes, négatifs), un protocole d'évaluation hors ligne, et les mesures que vous suivriez en plus de la précision.

Je propose un entonnoir en trois étages. Les budgets de temps sont des ordres de grandeur.

| Étage | Entrée et sortie | Modèle | Perte et négatifs | Budget |
|---|---|---|---|---|
| Retrieval | 10 millions vers 500 | Two-Tower, avec un encodeur séquentiel type SASRec côté utilisateur et des features de contenu côté article | softmax in-batch avec logQ, plus un lot de négatifs uniformes | 10 ms |
| Ranking | 500 vers 50 | réseau à features croisées (DCN) | BCE multi-objectifs (clic, durée vue), négatifs = articles affichés mais non cliqués | 25 ms |
| Re-ranking | 50 vers 10 | règles, diversité, calibration | aucune | 5 ms |

Il reste 10 ms de marge pour le réseau.

Retrieval : le score doit rester un produit scalaire pour utiliser un index. Un encodeur séquentiel gère les nouveaux utilisateurs dès les premiers films, ce que mon Two-Tower ne savait pas faire. Les features donnent un vecteur aux nouveaux articles. La correction logQ est indispensable d'après mes résultats. J'ajouterais les articles populaires et récents comme seconde source, puisque la popularité bat le Two-Tower avec la coupure globale.

Index : un index approximatif (IVF ou HNSW), avec un réglage qui garde au moins 95 % de rappel par rapport à l'index exact. Pour les films déjà vus, je limiterais la sur-sélection et je filtrerais ensuite. Mon test montre qu'un k trop grand peut coûter 165 fois plus cher.

Évaluation hors ligne :

- coupure temporelle globale, répétée sur plusieurs dates ;
- classement sur tout le catalogue, sans négatifs échantillonnés, films vus retirés ;
- Recall@500 pour le retrieval et NDCG@10 pour le ranking ;
- popularité et factorisation matricielle comme baselines, réglées avec le même budget ;
- plusieurs graines pour savoir si un écart est réel.

Mesures à suivre en plus : ΔGAP par groupe, couverture, popularité moyenne, rappel sur la longue traîne, résultats sur les nouveaux utilisateurs et les nouveaux articles, rappel de l'index, latence au 99e centile.

L'évaluation hors ligne ne suffit pas pour décider, car les données viennent de l'ancien système. Je finirais par un test A/B, avec une petite part de trafic en exploration pour limiter la boucle de rétroaction. Les clics doivent aussi être corrigés du biais de position.

### 6. Bonus : EASE (`python -u baselines.py --model ease`, dernière ligne de `ex2.sh`) : où se place cette baseline linéaire à solution exacte ? Qu'en concluez-vous, avec la leçon de NCF ?

| λ | 100 | 300 | 1 000 | 3 000 |
|---|---|---|---|---|
| NDCG@10 de validation | 0,0478 | 0,0492 | 0,0471 | 0,0442 |

Avec λ = 300, EASE obtient un NDCG@10 de 0,0476 en test. Il est deuxième, derrière SASRec et devant tous les Two-Tower (0,0409 au mieux). Il n'a ni GPU indispensable, ni époques, ni taux d'apprentissage, et le tout prend 1,7 seconde.

C'est la même leçon que pour NCF : un modèle neuronal n'est pas meilleur par principe, il faut le comparer à des baselines simples et bien réglées. Sans EASE, j'aurais pu présenter le Two-Tower comme un bon résultat. Je n'ai aussi essayé que deux valeurs de tau, donc mon Two-Tower est sans doute mal réglé.

EASE a deux limites. Il amplifie la popularité, surtout pour la niche (+0,59). Il demande aussi d'inverser une matrice articles × articles, ce qui est impossible avec 10 millions d'articles. Le Two-Tower garde donc sa place pour un grand catalogue.