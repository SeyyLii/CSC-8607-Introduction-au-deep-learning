# TP7 : Représentations contrastives (CSC8607)

## Exercice 0 : Mise en place

Sortie de `ex0.sh` (job 57740) :

```
python       3.10.21
torch        2.14.1+cu130 | CUDA 13.0
torchvision  0.29.1+cu130
tensorboard  2.20.0
GPU          NVIDIA H100 NVL | 100.0 Go | bf16 : True
CPU du job   4
TP7_CIFAR    /tmp/ibelkhir/tp7/cifar10 OK
TP7_CUB_LOCAL /tmp/ibelkhir/tp7/cub_256 OK
TP7_TEACHER  /mnt/hdd/homes/jromero/tp7/checkpoints OK
poids ResNet18_Weights.IMAGENET1K_V1 : OK
```

Versions : torch 2.14.1 (CUDA 13.0), torchvision 0.29.1, tensorboard 2.20.0.

Le job a obtenu un H100 NVL entier (100 Go) et pas une instance MIG. C'était déjà le cas au TP6. Les durées mesurées sont donc plus courtes que celles du sujet.

## Exercice 1 : Pré-entraîner SimCLR sans étiquettes

### Question 1 : test de la perte

Test sur CPU avec N = 256, D = 128 et τ = 0,2.

| cas | perte |
|---|---|
| deux vues identiques | 1,569 |
| vues indépendantes | 6,356 |
| toutes égales | 6,2364 (log 511 = 6,2364) |

Vues identiques. Le positif a une similarité de 1, donc un logit de 1/τ = 5. Les 510 négatifs sont des vecteurs aléatoires en dimension 128. Leur cosinus est proche de 0, donc leur logit aussi. La perte vaut à peu près log(1 + 510 x 1,1 / e⁵), soit 1,57. Elle n'est pas nulle. Avec τ = 0,2, un positif parfait (e⁵ = 148) ne suffit pas à dominer 510 négatifs.

Vues indépendantes. Le positif est un vecteur aléatoire comme les autres. Le modèle ne peut pas le reconnaître. On retrouve log(511) plus un petit terme dû à la dispersion des logits.

Toutes égales. Tous les logits valent 1/τ. Le softmax est uniforme sur les 2N - 1 = 511 candidats. La perte vaut exactement log(2N - 1).

Au premier pas de l'entraînement (N = 512), la perte vaut 6,900. La valeur log(2N - 1) = log(1023) donne 6,930. Le réseau aléatoire envoie toutes les images au même endroit de la sphère. On est donc proche du cas « toutes égales ». La perte est un peu plus basse car les deux vues d'une même image se ressemblent déjà un peu.

La perte finale vaut 3,08. Le minimum possible pour N = 512 et τ = 0,2 est d'environ 2,07. Il reste donc de la marge.

### Question 2 : taille de la matrice et mémoire

Avec N = 512, le batch contient 2N = 1024 vues. La matrice des logits fait 1024 x 1024. Chaque ancre a 1 positif et 2N - 2 = 1022 négatifs.

En fp32, cette matrice pèse 1024² x 4 octets, soit 4,2 Mo. Le pic mesuré est de 2,64 Go. La matrice représente moins de 1 % du pic.

La mémoire part dans les activations du ResNet-18. La version CIFAR garde la résolution 32 x 32 sur tout le premier étage. Cela coûte environ 2,4 Mo d'activations par image, pour 1024 images. Les paramètres, gradients et moments de SGD ne font que 0,13 Go. Le coût de la matrice InfoNCE ne deviendrait visible qu'avec des batchs bien plus grands.

### Question 3 : courbes TensorBoard

![Perte d'entraînement SimCLR e30](../images/simclr_e30_loss.png)
![Précision k-NN SimCLR e30](../images/simclr_e30_knn.png)

| époque | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|
| perte | 3,944 | 3,719 | 3,543 | 3,379 | 3,190 | 3,080 |
| k-NN | 62,1 % | 67,9 % | 70,8 % | 74,1 % | 76,9 % | 78,0 % |

Les deux courbes progressent encore à la fin. Le k-NN gagne 1,2 point entre les époques 25 et 30. La perte ralentit sur les dernières époques. C'est le taux d'apprentissage qui arrive à zéro en fin de cosinus. Le modèle n'a pas convergé. Il s'arrête parce que le calendrier se termine.

Le run a pris 9,5 minutes, avec 14 à 24 secondes par époque.

### Question 4 : faux négatifs

CIFAR-10 a 10 classes. Dans un batch de 512 images, environ 51 autres images sont de la même classe que l'ancre. Avec deux vues chacune, cela fait environ 102 négatifs sur 1022. Donc 10 % des négatifs sont en fait des images de la même classe.

C'est gênant mais pas bloquant. La perte repousse ces images alors qu'elles devraient rester proches. Les images d'une même classe restent malgré tout plus semblables entre elles. Le k-NN atteint d'ailleurs 78 %. Sur un jeu à 1000 classes, cette proportion tomberait à 0,1 %.

### Question 5 : oublier le masque de la diagonale

On a s_ii = 1 pour tout i, car les vecteurs sont normalisés. Le logit de l'image avec elle-même vaut donc toujours 1/τ = 5. C'est le plus grand logit possible. Il est au moins égal à celui du positif.

Son gradient est nul : la norme vaut 1 quoi que fasse le réseau. Ce terme s'ajoute donc au dénominateur comme une constante. La perte ne peut plus descendre sous log 2. Ce terme prend aussi une bonne part du softmax. Les gradients du positif et des négatifs sont réduits d'autant. L'apprentissage ralentit, surtout quand τ est petit.

## Exercice 2 : Évaluer les représentations

Évaluations sur L4 (jobs 57762 et 57765). Encodeur gelé, k-NN cosinus avec k = 20.

### Question 1 : tableau avec 100 % des étiquettes

| encodeur | k-NN | sonde linéaire | tête propre |
|---|---|---|---|
| aléatoire | 39,0 % | 42,6 % | |
| enseignant, époque 10 | 66,9 % | 73,2 % | |
| enseignant, époque 25 | 70,3 % | 75,9 % | |
| notre SimCLR e30 | 78,0 % | 81,1 % | |
| enseignant, époque 50 | 72,6 % | 77,0 % | |
| enseignant, époque 100 | 71,4 % | 77,5 % | |
| enseignant, époque 200 | 75,0 % | 79,6 % | |
| enseignant, époque 500 | 87,5 % | 88,9 % | |
| supervisé e30 | 92,7 % | 92,7 % | 92,6 % |

### Question 2 : précision selon le nombre d'époques

![Checkpoints de l'enseignant et run e30](../images/simclr_budget.png)
(image généré à l'aide de Claude)

La précision de l'enseignant monte lentement jusqu'à l'époque 200. Le k-NN recule même entre les époques 50 et 100. Elle fait ensuite un grand saut entre 200 et 500 époques : la sonde passe de 79,6 % à 88,9 %.

Le taux d'apprentissage explique ce profil. Il suit un cosinus sur 500 époques. À l'époque 50, il vaut encore 98 % de son maximum. À l'époque 200, il en vaut 66 %. Tant qu'il est haut, les poids bougent beaucoup et la représentation reste bruitée. La baisse finale du taux stabilise les poids. Une grande partie du gain arrive à ce moment.

Notre run de 30 époques fait mieux que le checkpoint de l'époque 25 (81,1 % contre 75,9 % en sonde). Il bat même celui de l'époque 200. La raison est simple. Notre run est allé au bout de son cosinus. Le checkpoint 25 a été pris au milieu d'un run, avec un taux encore maximal. L'exercice 3 va dans le même sens : abl-ref (10 époques complètes) atteint 70,2 % de k-NN, contre 67,9 % pour e30 à son époque 10.

Côté budget, passer de 30 à 500 époques coûte environ 17 fois plus de calcul. On gagne 8 points de sonde et 10 points de k-NN. Le gain par époque diminue mais ne s'arrête pas à 500. SimCLR demande des centaines d'époques pour donner son meilleur résultat.

### Question 3 : sonde sur h ou sur z

| encodeur | étiquettes | sonde sur h | sonde sur z |
|---|---|---|---|
| SimCLR e30 | 100 % | 81,1 % | 76,1 % |
| SimCLR e30 | 10 % | 77,4 % | 74,2 % |
| SimCLR e30 | 1 % | 68,9 % | 65,3 % |
| enseignant, époque 500 | 10 % | 87,3 % | 86,4 % |
| enseignant, époque 500 | 1 % | 80,7 % | 79,6 % |

Le constat de l'article SimCLR se vérifie. La représentation h, prise avant la tête de projection, est toujours meilleure que z. L'écart va de 1 à 5 points.

La perte agit sur z et lui demande d'être invariante aux augmentations. La tête de projection retire donc des informations comme la couleur ou la position. Ces informations ne servent pas à apparier deux vues, mais elles aident à classer. La représentation h les garde. C'est pour cela qu'on jette la tête après le pré-entraînement.

### Question 4 : budget égal

| définition | SimCLR e30 | supervisé e30 |
|---|---|---|
| époques | 30 | 30 |
| images passées dans le réseau | 2 x 97 x 512 x 30 = 2,98 M | 50 000 x 30 = 1,5 M |
| temps GPU | 9,5 min sur H100 entier | 3,8 min sur L4 |

À époques égales, SimCLR traite deux fois plus d'images, car chaque image donne deux vues. Il a aussi tourné sur un GPU bien plus rapide. Au TP6, une L4 était environ 5 fois plus lente qu'un H100. À matériel égal, SimCLR a donc coûté environ 10 fois plus de temps GPU. Il donne pourtant une sonde à 81,1 %, contre 92,7 % pour le supervisé. Comparer à époques égales avantage donc SimCLR.

### Question 5 : avec peu d'étiquettes

| modèle | 100 % | 10 % | 1 % |
|---|---|---|---|
| supervisé e30 (tête propre) | 92,6 % | 64,6 % | |
| sonde sur SimCLR e30 | 81,1 % | 77,4 % | 68,9 % |
| sonde sur l'enseignant (500 époques) | 88,9 % | 87,3 % | 80,7 % |

Avec 10 % des étiquettes, la sonde sur l'enseignant atteint 87,3 %. Le supervisé entraîné sur ces 5 000 images n'atteint que 64,6 %. L'écart est de 22,7 points. Même notre SimCLR de 30 époques fait mieux que le supervisé. Avec 1 % des étiquettes, l'enseignant garde 80,7 %.

Le supervisé sur peu d'étiquettes sur-apprend. Sa perte d'entraînement descend à 0,60 mais le test plafonne à 64,6 %.

Le pré-entraînement auto-supervisé est donc utile quand les étiquettes sont rares et les images sans étiquette nombreuses. Avec toutes les étiquettes, le supervisé reste meilleur et coûte moins cher.

### Question 6 : l'encodeur aléatoire

Un ResNet aléatoire reste une transformation fixe de l'image. Ses filtres aléatoires réagissent aux couleurs, aux contours et aux textures. Le pooling final résume ces statistiques sur toute l'image.

Ces indices simples séparent déjà une partie des classes. Le ciel bleu va avec les avions et les bateaux. Le vert va avec les cerfs, les chevaux et les grenouilles. Deux images d'aspect proche ont donc des représentations proches. D'où 39 % en k-NN et 43 % en sonde, au lieu de 10 %.

## Exercice 3 : Température et augmentations

Job 57761. 10 époques, N = 256, même graine. Une seule variable change par rapport à abl-ref.

### Question 1 : tableau des six runs

| run | τ | augmentations | k-NN | alignement | uniformité | perte finale | perte minimale possible | durée d'une époque |
|---|---|---|---|---|---|---|---|---|
| abl-ref | 0,2 | complètes | 70,2 % | 0,357 | -3,70 | 2,697 | 1,49 | 18,4 s |
| abl-tau005 | 0,05 | complètes | 67,6 % | 0,377 | -3,44 | 0,713 | 0 | 14,0 s |
| abl-tau05 | 0,5 | complètes | 67,0 % | 0,280 | -3,29 | 4,680 | 4,25 | 20,6 s |
| abl-tau1 | 1,0 | complètes | 62,3 % | 0,239 | -2,79 | 5,433 | 5,24 | 21,5 s |
| abl-nocolor | 0,2 | sans couleur | 45,9 % | 0,160 | -3,84 | 2,017 | 1,49 | 9,1 s |
| abl-nocrop | 0,2 | sans recadrage | 43,3 % | 0,020 | -3,92 | 1,604 | 1,49 | 11,9 s |

Pour l'alignement et l'uniformité, plus bas veut dire mieux. La perte minimale possible correspond à des positifs parfaits et des négatifs orthogonaux : log(1 + 510 e^(-1/τ)).

### Question 2 : effet de la température

τ = 0,2 donne le meilleur résultat (70,2 %).

Avec τ grand (0,5 ou 1), le softmax est presque plat. Tous les négatifs pèsent à peu près pareil. Les négatifs difficiles sont donc peu repoussés. On obtient un bon alignement mais une mauvaise uniformité : les embeddings restent tassés dans une petite zone de la sphère. Le k-NN perd 8 points à τ = 1.

Avec τ petit (0,05), le softmax est très piqué. Presque tout le gradient va aux négatifs les plus proches de l'ancre. Or ce sont souvent des faux négatifs, c'est-à-dire des images de la même classe. Le modèle les écarte, ce qui casse la structure par classe. L'optimisation est aussi plus difficile au départ : la perte initiale vaut 8,18.

La perte finale ne sert pas à comparer deux températures. τ change l'échelle des logits, donc la valeur minimale de la perte. Ce minimum va de 0 pour τ = 0,05 à 5,24 pour τ = 1. abl-tau005 a une perte 4 fois plus basse que abl-ref, pour une représentation moins bonne. Il faut juger avec le k-NN, la sonde, ou l'alignement et l'uniformité.

### Question 3 : effet des augmentations

Sans distorsion de couleur, on perd 24 points (45,9 %). La perte et l'alignement sont pourtant meilleurs que pour abl-ref. La tâche est devenue trop facile. Deux recadrages d'une même image ont le même histogramme de couleurs. Le réseau peut apparier les vues par leur couleur, sans apprendre les formes. C'est le raccourci.

Sans recadrage, on perd 27 points (43,3 %). Les deux vues ne diffèrent que par un retournement et la couleur. Elles sont presque identiques (alignement de 0,02). Le réseau n'apprend pas à reconnaître un objet à différentes échelles ou à partir d'une partie.

Ces deux runs ont les pertes les plus basses et les pires représentations. Une perte basse ne veut pas dire une bonne représentation. C'est la combinaison recadrage et couleur qui rend la tâche utile.

### Question 4 : et à 500 époques ?

Pas forcément. À 10 époques, on compare surtout la vitesse d'apprentissage. Un τ petit, plus lent au départ, pourrait rattraper son retard. Les gros écarts liés aux augmentations ont de bonnes chances de rester. Les petits écarts de température (2 à 3 points, une seule graine) sont fragiles.

Pour vérifier, il faudrait relancer les 6 configurations sur 500 époques, avec 2 ou 3 graines chacune. L'enseignant a mis 51 minutes pour 500 époques sur un GPU entier. Avec notre pipeline (10 à 20 secondes par époque), un run prendrait 1,5 à 3 heures. Pour 6 configurations et 3 graines, on arrive à 15 à 50 heures de GPU. Cette ablation a pris 17 minutes.

### Question 5 : taille de batch et accumulation

Job 57777. 10 époques, τ = 0,2.

| run | micro-batch | accumulation | batch effectif | négatifs par ancre | k-NN | alignement | uniformité | perte finale | mémoire |
|---|---|---|---|---|---|---|---|---|---|
| abl-b64 | 64 | 1 | 64 | 126 | 69,7 % | 0,350 | -3,67 | 1,496 | 0,82 Go |
| abl-b64-acc4 | 64 | 4 | 256 | 126 | 69,4 % | 0,352 | -3,66 | 1,519 | 0,87 Go |
| abl-ref | 256 | 1 | 256 | 510 | 70,2 % | 0,357 | -3,70 | 2,697 | 1,42 Go |

L'accumulation ne remplace pas un vrai grand batch pour InfoNCE.

L'accumulation fait la moyenne des gradients de 4 micro-batchs. Cela équivaut à un grand batch quand la perte est une somme sur les exemples, comme l'entropie croisée. InfoNCE ne marche pas comme ça. Chaque ancre n'est comparée qu'aux négatifs de son micro-batch. Avec l'accumulation, elle voit toujours 126 négatifs, contre 510 dans un vrai batch de 256.

abl-b64-acc4 ressemble d'ailleurs beaucoup à abl-b64 : même perte initiale, mêmes alignement et uniformité. Il fait 4 fois moins de mises à jour, ce qui explique le léger retard. Son seul avantage est la mémoire : 0,87 Go contre 1,42 Go.

Les écarts restent faibles ici (moins d'un point, une seule graine). L'effet des grands batchs se voit surtout sur des entraînements longs. Les pertes finales ne sont pas comparables entre N = 64 et N = 256, car le nombre de négatifs change la valeur de départ.

### Question 6 : durée d'une époque

| run | durée d'une époque |
|---|---|
| abl-nocolor | 9,1 s |
| abl-nocrop | 11,9 s |
| abl-tau005, ref, tau05, tau1 | 14,0 s, 18,4 s, 20,6 s, 21,5 s |

Le GPU fait le même travail dans tous les runs. Seule la préparation des images change. Sans couleur, l'époque est deux fois plus courte. Sans recadrage, elle gagne un tiers. Le jitter de couleur et le recadrage avec redimensionnement coûtent cher en CPU.

Les quatre runs de température font exactement le même calcul. Leur durée varie pourtant de 14 à 21,5 secondes. C'est la charge du CPU partagé qui change.

Comme au TP6, l'entraînement est limité par le chargement des données. Le GPU attend les augmentations des 3 workers. On pourrait ajouter des workers, ou faire les augmentations sur le GPU.

## Exercice 4 : Recherche d'images sur CUB-200

Job 57781. 80 espèces pour l'entraînement (4672 images), 20 pour la validation (1192 images), 100 espèces jamais vues pour le test (5924 images). ResNet-18 ImageNet avec une projection 512 vers 128, batchs de 16 espèces x 4 images, 15 époques.

### Question 1 : test des pertes et Recall@k

Test sur CPU : triplet aléatoire à 0,3534 (100 % d'ancres actives), triplet avec classes séparées à 0,0, ArcFace à 13,42 avec un gradient fini.

Quand les classes sont parfaitement séparées, les images d'une même classe sont identiques. La distance au positif vaut donc presque 0. Deux classes différentes sont orthogonales, donc à une distance de √2 = 1,41. Le coût vaut relu(0 - 1,41 + 0,2) = 0. Toutes les ancres respectent la marge.

| embedding | dimension | R@1 | R@2 | R@4 | R@8 |
|---|---|---|---|---|---|
| imagenet (sans entraînement) | 512 | 47,8 % | 60,6 % | 73,3 % | 83,9 % |
| triplet | 128 | 46,6 % | 59,1 % | 71,1 % | 81,9 % |
| ArcFace | 128 | 49,5 % | 61,9 % | 73,0 % | 83,1 % |

Seul ArcFace dépasse un peu la référence imagenet en R@1 (+1,7 point). Le triplet fait moins bien qu'imagenet pour tous les k.

### Question 2 : courbes d'entraînement

![Recall@1 de validation](../images/cub_val_recall1.png)
![Perte d'entraînement](../images/cub_train_loss.png)
![Proportion d'ancres actives du triplet](../images/train_active_frac.png)

| | époque 1 | 5 | 10 | 15 |
|---|---|---|---|---|
| triplet, perte | 0,230 | 0,201 | 0,174 | 0,132 |
| triplet, R@1 val | 82,6 % | 83,6 % | 86,1 % | 84,7 % |
| ArcFace, perte | 12,68 | 3,77 | 2,04 | 1,61 |
| ArcFace, R@1 val | 83,6 % | 86,9 % | 83,2 % | 83,6 % |

Le meilleur modèle est atteint à l'époque 10 pour le triplet et à l'époque 5 pour ArcFace. Ensuite, la validation stagne ou baisse alors que la perte continue de descendre.

Les ancres actives du triplet restent à 100 % jusqu'à l'époque 8. Elles passent ensuite à 97 % (époque 10), 79 % (époque 12) puis 71 % (époque 15).

Au début, toutes les ancres sont actives. Le batch-hard prend pour chaque ancre le positif le plus loin et le négatif le plus proche. Ce pire cas viole presque toujours la marge. La perte reste d'ailleurs autour de 0,20 jusqu'à l'époque 8.

La proportion baisse quand le taux d'apprentissage diminue. Le modèle se stabilise et arrive à repousser certains négatifs difficiles. Elle reste élevée car le minage choisit toujours les cas les plus durs. Cette baisse arrive au moment où la validation cesse de progresser. Le modèle sépare mieux les espèces d'entraînement, mais pas les nouvelles.

### Question 3 : espèces vues, validation et test

| embedding | R@1 espèces d'entraînement (80) | R@1 validation (20) | R@1 test (100) |
|---|---|---|---|
| imagenet | 61,0 % | 86,4 % | 47,8 % |
| triplet | 80,5 % | 86,1 % | 46,6 % |
| ArcFace | 87,7 % | 86,9 % | 49,5 % |

Ces trois colonnes ne se comparent pas directement entre elles. Le Recall@1 dépend du nombre d'espèces dans la galerie. Avec 20 espèces, le plus proche voisin a moins de concurrents qu'avec 100. On compare donc chaque méthode à imagenet sur le même ensemble.

Sur les espèces vues, l'entraînement gagne 20 à 27 points. Sur les espèces nouvelles, il gagne entre -1 et +2 points. L'écart mesure le sur-apprentissage aux espèces d'entraînement. Le réseau apprend ce qui distingue ces 80 espèces, pas une notion générale de ressemblance entre oiseaux.

La perte d'entraînement baisse jusqu'au bout pour les deux méthodes. La validation, elle, atteint son maximum à l'époque 5 ou 10. La perte ne mesure que la séparation des espèces vues. Pour choisir l'époque, il faut des espèces réservées. Choisir sur le test reviendrait à tricher.

### Question 4 : recouvrement entre CUB et ImageNet

Oui, la comparaison est biaisée. Certaines images de CUB sont aussi dans ImageNet, qui contient plusieurs dizaines d'espèces d'oiseaux. Le ResNet-18 pré-entraîné a donc pu voir des images de notre test.

Tous les chiffres de test sont concernés, car les trois embeddings partent du même backbone. La référence imagenet l'est le plus : une partie de sa force est artificielle. Le gain de triplet et d'ArcFace par rapport à imagenet est donc sans doute sous-estimé. La comparaison entre triplet et ArcFace est moins touchée, car elle se fait à backbone égal.

Pour éviter ce biais, on peut retirer d'ImageNet les images de CUB puis réentraîner le backbone. On peut aussi partir d'un backbone entraîné sur des données sans lien avec CUB. À défaut, on retire du test les images présentes dans ImageNet.

### Récapitulatif de ex4bis

Job 57783. R@1 de test sur les 100 espèces jamais vues.

| run | graine | lr encodeur | meilleure époque | R@1 val | R@1 test | R@2 | R@4 | R@8 | R@1 espèces vues |
|---|---|---|---|---|---|---|---|---|---|
| imagenet | | | | 86,4 % | 47,8 % | 60,6 % | 73,3 % | 83,9 % | 61,0 % |
| triplet | 0 | 1e-4 | 10 | 86,1 % | 46,6 % | 59,1 % | 71,1 % | 81,9 % | 80,5 % |
| triplet-s1 | 1 | 1e-4 | 5 | 87,1 % | 46,8 % | 59,6 % | 72,2 % | 81,3 % | 74,3 % |
| arcface | 0 | 1e-4 | 5 | 86,9 % | 49,5 % | 61,9 % | 73,0 % | 83,1 % | 87,7 % |
| arcface-s1 | 1 | 1e-4 | 3 | 87,5 % | 48,3 % | 60,7 % | 72,3 % | 82,1 % | 80,5 % |
| arcface-m05 | 0 | 1e-4 | 3 | 86,1 % | 47,3 % | 60,0 % | 72,2 % | 82,1 % | 80,3 % |
| triplet-lr3e5 | 0 | 3e-5 | 10 | 86,2 % | 47,7 % | 60,8 % | 73,4 % | 83,7 % | 74,4 % |
| arcface-lr3e5 | 0 | 3e-5 | 15 | 87,6 % | 50,4 % | 63,6 % | 74,7 % | 84,2 % | 87,4 % |

La colonne `margin` de `results_cub.csv` vaut 0,2 partout. C'est la marge du triplet. ArcFace utilise `arc_m`.

### Question 5 : seconde graine et marge d'ArcFace

| | graine 0 | graine 1 | moyenne |
|---|---|---|---|
| triplet | 46,6 % | 46,8 % | 46,7 % |
| ArcFace | 49,5 % | 48,3 % | 48,9 % |
| écart | 3,0 points | 1,5 point | 2,2 points |

L'écart entre les deux méthodes (1,5 à 3 points) est plus grand que l'écart entre deux graines (0,2 à 1,2 point). ArcFace est devant pour les deux graines. On peut dire qu'ArcFace est un peu meilleur ici. Mais l'écart reste proche de la variance entre graines. Avec deux graines seulement, il faudrait plus de runs pour l'affirmer.

Aucune des deux méthodes ne s'éloigne beaucoup d'imagenet. Le triplet est en dessous pour les deux graines. ArcFace est au-dessus de 0,5 à 1,7 point.

Pour la marge d'ArcFace, la validation donne 86,9 % avec m = 0,3 et 86,1 % avec m = 0,5. On garde donc m = 0,3. Le test va dans le même sens (49,5 % contre 47,3 %). Une marge plus grande contraint plus fort les espèces d'entraînement. Le meilleur modèle arrive plus tôt (époque 3) et généralise moins bien.

### Question 6 : taux d'apprentissage plus faible

| | lr 1e-4 | lr 3e-5 | imagenet |
|---|---|---|---|
| triplet, R@1 test | 46,6 % | 47,7 % | 47,8 % |
| ArcFace, R@1 test | 49,5 % | 50,4 % | 47,8 % |
| ArcFace, meilleure époque | 5 | 15 | |

Un taux plus faible aide un peu. Il abîme moins les poids ImageNet et retarde le sur-apprentissage. ArcFace progresse encore à la dernière époque. Le gain sur imagenet reste faible : environ 0 pour le triplet et 2,6 points pour ArcFace.

Le problème ne vient donc pas surtout du réglage. Il y a peu de données : 80 espèces et environ 58 images par espèce. La référence est déjà forte, en partie grâce au recouvrement avec ImageNet. Le backbone est petit et la projection passe à 128 dimensions.

On pourrait essayer :
- geler le backbone au début et n'entraîner que la projection ;
- entraîner plus longtemps avec le taux faible ;
- ajouter des augmentations plus fortes ;
- partir d'un backbone plus gros ou d'un modèle auto-supervisé générique ;
- utiliser plus d'espèces pour l'entraînement, avec une validation croisée.

## Exercice 5 : Visualiser et analyser les échecs

Job 57784. Projections UMAP du projector de TensorBoard, colorées par classe. 2000 images de test pour CIFAR-10, 1165 images des 20 premières espèces de test pour CUB.

### Question 1 : CIFAR-10

![Encodeur aléatoire](../images/projector_cifar_random.png)
![SimCLR e30](../images/projector_cifar_simclr.png)
![SimCLR de l'enseignant, 500 époques](../images/projector_cifar_teacher.png)
![Supervisé e30](../images/projector_cifar_sup.png)

Encodeur aléatoire. On voit deux nuages où toutes les couleurs sont mélangées. Les images sont rangées selon leur aspect général, pas selon leur classe.

Notre SimCLR. Les véhicules se détachent. Les autos forment un groupe, avec les camions à côté. Les avions et les bateaux sont ensemble, sans doute à cause du fond bleu. Les six classes d'animaux restent mélangées.

SimCLR de l'enseignant. Les groupes sont plus nets. Les camions sont isolés. Les chevaux, les cerfs et les grenouilles ont chacun leur zone. Les chats et les chiens restent en contact.

Supervisé. Les groupes sont compacts et bien séparés. Il reste quelques confusions : chats et chiens dans un même groupe allongé, autos et camions qui se touchent, avions et oiseaux côte à côte.

Les chiffres de l'exercice 2 ne disaient pas quelles classes se mélangent. Ces confusions ont un sens : deux petits animaux à poils, deux véhicules routiers, des objets sur fond de ciel. On voit aussi que SimCLR sépare d'abord les grandes familles (véhicules et animaux). Il ne sépare les animaux entre eux qu'après un long entraînement. Le passage de 78 % à 87,5 % de k-NN correspond à ce démêlage.

### Question 2 : CUB, triplet et ArcFace

![CUB, triplet](../images/projector_cub_triplet.png)
![CUB, ArcFace](../images/projector_cub_arcface.png)

Avec le triplet, trois espèces forment des groupes isolés : les deux espèces de corbeaux (ensemble), un engoulevent vert-brun et un petit passereau noir et orange. Toutes les autres espèces sont étirées le long d'une seule bande. Dans cette bande, les couleurs se mélangent : des petits oiseaux gris-brun, des pies-grièches et des pipits se suivent sans frontière nette.
 
Avec ArcFace, on retrouve les mêmes trois groupes isolés. D'autres espèces se détachent en plus : deux oiseaux marins (un pélican et un macareux) forment un groupe à part, et quelques petits oiseaux brun-gris forment un groupe séparé du reste. Le nuage central reste mélangé, mais il est plus court et plus resserré que la bande du triplet.
 
Les espèces très typées (corbeaux, plumage noir et orange) sont bien séparées par les deux méthodes. La différence porte sur les espèces moyennes. ArcFace en isole davantage, ce qui va avec son meilleur Recall@1 (49,5 % contre 46,6 %).


### Question 3 : cas d'échec

Chaque ligne montre une requête ratée (cadre bleu) puis ses 5 plus proches voisins. Un cadre vert indique la même espèce, un cadre rouge une autre espèce.

Triplet (3171 échecs sur 5924 requêtes) :

![Échecs du triplet](failures_triplet.png)

ArcFace (2997 échecs sur 5924 requêtes) :

![Échecs d'ArcFace](failures_arcface.png)

Sur les 16 requêtes affichées, j'ai regroupé les erreurs ainsi :

| type d'erreur | nombre | ce qu'on voit | hypothèse | remède |
|---|---|---|---|---|
| espèces très proches | 7 | petits oiseaux jaunes ou verdâtres, oiseaux bruns rayés, oiseaux marins en vol | les espèces ne diffèrent que par des détails fins, peu visibles en 224 px | images plus grandes, modèle qui regarde les parties (tête, ailes), plus d'images par espèce |
| arrière-plan dominant | 3 | même fond que la requête : ciel, rochers, branches sèches | l'oiseau est petit et le fond pèse dans la représentation | recadrer sur l'oiseau avec les boîtes fournies par CUB |
| couleur partagée | 2 | oiseaux éloignés avec les mêmes taches de couleur | le modèle s'appuie trop sur la couleur | augmentations de couleur plus fortes |
| pose ou cadrage | 2 | ailes déployées, oiseau au sol en gros plan | ces poses sont rares à l'entraînement | augmentations d'échelle et de rotation plus fortes |
| mâle et femelle différents | 1 | une femelle grise et jaune proche d'une autre espèce | ArcFace n'a qu'un prototype par espèce | plusieurs prototypes par classe |
| occultation | 1 | oiseau caché dans le feuillage | une partie de l'oiseau manque | effacement aléatoire pendant l'entraînement |

La plupart des échecs viennent d'espèces qui se ressemblent vraiment. Même un humain non spécialiste aurait du mal à les distinguer. Le reste vient surtout du fond et de la pose.

### Question 4 : limites de t-SNE et UMAP

Ces méthodes projettent 512 ou 128 dimensions en 2 ou 3. Elles ne conservent qu'à peu près les voisinages proches.

Les distances entre groupes ne veulent rien dire. Les tailles et les densités des groupes non plus. Le résultat change avec les réglages (nombre de voisins, perplexité), la graine et le nombre d'itérations. UMAP peut aussi faire apparaître des groupes à partir de bruit. En 3D, la vue dépend de l'angle choisi.

Les captures montrent donc des tendances. Les conclusions doivent s'appuyer sur les mesures faites dans l'espace d'origine : k-NN, sonde linéaire et Recall@k.

## Rapport final

### Tableaux comparatifs

Encodeurs CIFAR-10 (ResNet-18, espace h, k = 20) :

| encodeur | k-NN 100 % | sonde 100 % | sonde 10 % | sonde 1 % | coût de l'entraînement |
|---|---|---|---|---|---|
| aléatoire | 39,0 % | 42,6 % | 37,7 % | 26,5 % | aucun |
| SimCLR e30 | 78,0 % | 81,1 % | 77,4 % | 68,9 % | 9,5 min sur H100 |
| enseignant, époque 25 | 70,3 % | 75,9 % | | | étape d'un run de 500 époques |
| enseignant, époque 200 | 75,0 % | 79,6 % | | | étape d'un run de 500 époques |
| enseignant, époque 500 | 87,5 % | 88,9 % | 87,3 % | 80,7 % | 51 min sur GPU entier |
| supervisé, 100 % des étiquettes | 92,7 % | 92,7 % | | | 3,8 min sur L4 |
| supervisé, 10 % des étiquettes | 63,8 % | 65,3 % | | | 0,7 min sur L4 |

Le supervisé à 10 % est évalué sur ses propres 10 % d'étiquettes. Sa tête propre donne 64,6 %.

Ablations SimCLR (10 époques) : τ = 0,2 donne 70,2 %, τ = 0,05 donne 67,6 %, τ = 0,5 donne 67,0 %, τ = 1 donne 62,3 %. Sans couleur : 45,9 %. Sans recadrage : 43,3 %. Batch de 64 : 69,7 %. Batch de 64 avec 4 accumulations : 69,4 %.

Recherche d'images CUB-200 (100 espèces jamais vues) :

| configuration | graine | R@1 | R@2 | R@4 | R@8 | durée |
|---|---|---|---|---|---|---|
| imagenet | | 47,8 % | 60,6 % | 73,3 % | 83,9 % | 0,2 min |
| triplet, lr 1e-4 | 0 | 46,6 % | 59,1 % | 71,1 % | 81,9 % | 1,6 min |
| triplet, lr 1e-4 | 1 | 46,8 % | 59,6 % | 72,2 % | 81,3 % | 1,7 min |
| triplet, lr 3e-5 | 0 | 47,7 % | 60,8 % | 73,4 % | 83,7 % | 1,3 min |
| ArcFace m = 0,3, lr 1e-4 | 0 | 49,5 % | 61,9 % | 73,0 % | 83,1 % | 1,5 min |
| ArcFace m = 0,3, lr 1e-4 | 1 | 48,3 % | 60,7 % | 72,3 % | 82,1 % | 1,6 min |
| ArcFace m = 0,5 | 0 | 47,3 % | 60,0 % | 72,2 % | 82,1 % | 1,6 min |
| ArcFace m = 0,3, lr 3e-5 | 0 | 50,4 % | 63,6 % | 74,7 % | 84,2 % | 1,2 min |

### Analyse

SimCLR n'a pas convergé en 30 époques. Le k-NN gagne encore 1,1 point sur les 5 dernières. Chez l'enseignant, l'essentiel du gain arrive quand le taux d'apprentissage descend en fin de run. Avec toutes les étiquettes, SimCLR coûte plus cher que le supervisé pour un moins bon résultat.

La température 0,2 est le meilleur réglage testé. Une température haute tasse les embeddings. Une température basse insiste trop sur les faux négatifs. La perte finale ne permet pas de comparer les températures.

Les augmentations comptent plus que tout le reste. Sans couleur ou sans recadrage, on perd 24 à 27 points avec une perte plus basse. Elles coûtent aussi la moitié du temps d'une époque, car l'entraînement est limité par le CPU.

Pour le triplet, toutes les ancres restent actives pendant 8 époques. La proportion tombe à 71 % quand le taux d'apprentissage baisse. C'est aussi le moment où la validation arrête de progresser.

Les visualisations confirment les mesures. SimCLR range d'abord par grandes familles. Le supervisé forme des groupes compacts. Sur CUB, ArcFace donne des groupes plus nets que le triplet. La plupart des échecs restent des espèces très proches.

### Recommandation

Cas d'une entreprise avec un million d'images non annotées et 5 000 annotées.

Le pré-entraînement auto-supervisé vaut le coup quand les étiquettes sont rares. Ici, avec 10 % des étiquettes, la sonde sur SimCLR bat le supervisé de 22,7 points. Je le conseillerais surtout si les images sont loin des photos courantes : imagerie médicale, industrielle ou satellite. Dans ce cas, aucun modèle public ne les représente bien.

Il faut prévoir le coût. SimCLR demande des centaines d'époques. 500 époques sur 50 000 images ont pris 51 minutes sur un GPU entier. Sur un million d'images, on parle de plusieurs jours de GPU. Il faut aussi de grands batchs et un chargement de données rapide. Si les images ressemblent à des photos classiques, partir d'un modèle déjà pré-entraîné coûte beaucoup moins cher.

Pour un moteur de recherche de produits similaires, je choisirais ArcFace. C'est la meilleure perte de nos essais (50,4 % de R@1). Elle est aussi plus simple à régler que le triplet. Chaque produit devient une classe.

Côté coût, nos runs traitent 4672 images sur 15 époques en 1,2 minute sur un H100. Pour un catalogue d'un million d'images, il faudrait environ 4 à 5 heures par entraînement avec un ResNet-18. Il faut d'abord mesurer la référence sans entraînement. Ici, elle atteignait déjà 47,8 % et l'entraînement n'ajoutait que 2,6 points.

### Annexe : sortie de summarize.py

#### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.2 |
| triplet | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8607 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8048 | 1.6 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8771 | 1.5 |
| triplet-s1 | triplet | 15 | 5 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.7429 | 1.7 |
| arcface-s1 | arcface | 15 | 3 | 1 | 0.2 | 30.0 | 0.3 | 0.875 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.8046 | 1.6 |
| arcface-m05 | arcface | 15 | 3 | 0 | 0.2 | 30.0 | 0.5 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8029 | 1.6 |
| triplet-lr3e5 | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.7436 | 1.3 |
| arcface-lr3e5 | arcface | 15 | 15 | 0 | 0.2 | 30.0 | 0.3 | 0.8758 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8735 | 1.2 |

#### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
|---|---|---|---|---|---|---|
| random | random | — | h | 1.0 | 0.3901 | 0.4264 |
| random | random | — | h | 0.1 | 0.3227 | 0.3774 |
| random | random | — | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

#### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 18.3 | 9.5 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 18.4 | 3.5 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 14.0 | 2.7 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 20.6 | 3.1 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 21.5 | 3.8 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 9.1 | 1.8 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 11.9 | 2.1 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 18.6 | 3.4 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 22.3 | 2.9 | 0.87 |

#### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
|---|---|---|---|---|---|
| e30 | 30 | 1.0 | 0 | 0.926 | 3.8 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.7 |