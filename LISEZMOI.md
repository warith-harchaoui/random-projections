# Projections aléatoires

Prenez un jeu de données qui vit en plusieurs milliers de dimensions et
multipliez chaque point par une seule matrice dont les entrées sont tirées au
hasard. Le résultat vit en bien moins de dimensions, et pourtant la distance
entre deux points quelconques change à peine. Aucune inspection des données
n'est nécessaire, et la garantie vaut pour n'importe quel jeu de données. Ce fait
surprenant est le lemme de Johnson-Lindenstrauss (JL), et c'est la raison pour
laquelle une projection aléatoire sert de première étape, peu coûteuse, avant la
recherche de plus proches voisins, le partitionnement et l'apprentissage à grande
échelle.

Ce dépôt réunit une note écrite sur les projections aléatoires et le code qui
produit chacune de ses figures. La note se trouve dans `doc/`. Chaque affirmation
est vérifiée par une petite expérience et, pour que le lecteur puisse se fier aux
chiffres, toutes les expériences tournent sur les mêmes quatre jeux de données
réels en grande dimension plutôt que sur des exemples synthétiques.

## Les quatre jeux de données

Toutes les expériences utilisent les mêmes données réelles, récupérées une fois
depuis OpenML puis mises en cache localement (voir
`random_projections/datasets.py`) :

| Jeu de données | Variables | Classes | Nature                                          |
| -------------- | --------- | ------- | ----------------------------------------------- |
| Bioresponse    | 1776      | 2       | descripteurs moléculaires, prédire une réponse  |
| Gina           | 970       | 2       | tâche de chiffres du défi AutoML, mise en table |
| Christine      | 1636      | 2       | table dense du défi AutoML                      |
| 20 Newsgroups  | 2000      | 20      | principales variables TF-IDF de textes          |

Ils couvrent deux régimes choisis exprès : les tables numériques denses et le
texte creux.

## Ce que montrent les expériences

Chaque module écrit une table dans `data/`, que les figures lisent ensuite.

| Module                          | Question traitée                                                              |
| ------------------------------- | ---------------------------------------------------------------------------- |
| `constructions_compare.py`      | Les matrices dense, creuse et de signes donnent la même distorsion.          |
| `jl_concentration.py`           | La distorsion se resserre en `1/racine(k)` quand la dimension cible `k` croît. |
| `rp_vs_pca.py`                  | Quand une projection aléatoire bat l'analyse en composantes principales (ACP), et quand elle échoue. |
| `random_fourier_features.py`    | Les caractéristiques de Fourier aléatoires (*random Fourier features*, RFF) approchent un noyau à mesure qu'on en ajoute. |
| `rff_stacking.py`               | Empiler des RFF puis une projection JL préserve la géométrie du noyau.       |
| `optimized_jl.py`               | Une projection apprise par optimisation bat mille tirages aléatoires.        |
| `distance_matrix_comparison.py` | Une application apprise conserve toute la matrice des distances.             |
| `deep_random_projection.py`     | Un réseau profond préserve les distances avec des poids aléatoires, et mieux une fois entraîné. |
| `benchmark.py`                  | Chaque méthode évaluée par un classifieur des `k` plus proches voisins (`k`-NN). |
| `patch_contrastive.py`          | Un encodeur entraîné avec PatchNCE bat les pixels bruts pour reconnaître un patch perturbé. |

## Organisation

```
random_projections/   la bibliothèque et les scripts d'expériences
data/                 les tables écrites par les expériences (lues par les figures)
dataset_cache/        les jeux de données mis en cache (.npz)
figures/              build_figures.py et les PDF rendus
doc/                  la note LaTeX et sa bibliographie
tests/                la suite pytest
```

## Installation

```bash
pip install -r requirements.txt      # numpy, torch, scipy, scikit-learn
pip install -e .                     # facultatif : importer random_projections partout
```

## Utilisation

Chaque expérience se lance comme un module et écrit sa table dans `data/` :

```bash
python -m random_projections.datasets_cache   # une fois, pour récupérer et cacher les données
python -m random_projections.benchmark        # n'importe quelle expérience, même schéma
```

Reconstruire les figures à partir des tables de `data/` (via
[sprezzature-figures](https://github.com/warith-harchaoui/sprezzature-figures),
du SVG écrit à la main, sans matplotlib ni Vega) :

```bash
~/sprezzature-figures/.venv/bin/python figures/build_figures.py --lang en
```

Compiler la note :

```bash
cd doc && tectonic RANDOM-PROJECTIONS-en.tex
```

Une note compagne, `doc/PATCH-DISTANCE-en.tex`, transpose la même question
de distance aux patchs d'image via une expérience PatchNCE sur une seule
image (`random_projections/patch_contrastive.py`) ; elle se compile de la
même façon.

Des exemples d'utilisation à copier-coller sont dans [`EXAMPLES.md`](EXAMPLES.md).
Les conventions d'ingénierie et de rédaction sont dans [`CODING.md`](CODING.md).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Licence

BSD-3-Clause.

## Auteur

Warith Harchaoui, <https://warith-harchaoui.github.io/>.
