# RayTracing

Un moteur de lancer de rayons (*ray tracing*) écrit en C++20, sans dépendance, qui dessine une voiture de sport sur une piste mouillée, de nuit.

![Rendu de nuit : voiture rouge sur piste mouillée, lampadaires et flou de vitesse](docs/rendu_nuit.jpg)

La particularité du projet : **tout ce qui est dessiné est décrit dans un fichier texte**. La voiture, le décor, le ciel, les lumières, les matériaux et la caméra sont dans [`data/scene.txt`](data/scene.txt), sous forme de formules. Le programme ne contient que le moteur générique : calcul des rayons, matériaux et formes de base.

## Démarrage rapide

Prérequis : `clang++` avec C++20 (Xcode Command Line Tools sur macOS) et `make`.

```bash
make run
```

Cette commande compile le programme et produit `render.ppm` (1280×720, environ 2 minutes sur un Mac à 10 cœurs). Pour obtenir un PNG sur macOS :

```bash
sips -s format png render.ppm --out render.png
```

### Commandes `make`

| Commande       | Effet                                                             |
|----------------|-------------------------------------------------------------------|
| `make release` | compile en mode optimisé (`build/raytracing`)                    |
| `make debug`   | compile avec les contrôles mémoire (AddressSanitizer, UBSan)      |
| `make run`     | compile puis rend `data/scene.txt` dans `render.ppm`              |
| `make clean`   | supprime `build/`, `render.ppm` et `render.png`                   |

### Ligne de commande

```bash
./build/raytracing [scene.txt] [sortie.ppm] [largeur] [rayons_par_pixel]
```

La largeur et le nombre de rayons par pixel remplacent ceux du fichier, en gardant ses proportions. C'est pratique pour un aperçu rapide :

```bash
./build/raytracing data/scene.txt apercu.ppm 640 16
```

Pour connaître la valeur d'une formule écrite avec les noms de la scène :

```bash
./build/raytracing data/scene.txt --eval "body_half_width(1.2)"
```

## Les scènes

| Fichier                                          | Contenu                                                                 |
|--------------------------------------------------|-------------------------------------------------------------------------|
| [`data/scene.txt`](data/scene.txt)               | nuit brumeuse après le coucher du soleil : pilote, lampadaires, route mouillée, flou de vitesse, effet HDR |
| [`data/scene_jour.txt`](data/scene_jour.txt)     | la même voiture de jour, sous un ciel photographié                      |
| `data/sky/kloofendal_48d_partly_cloudy_puresky_4k.hdr` | photo du ciel (Poly Haven, licence CC0)                           |

```bash
./build/raytracing data/scene_jour.txt jour.ppm
```

## Ce que fait le moteur

- **Géométrie** : plans, boîtes, ellipsoïdes, tores, cylindres et surfaces paramétriques (x, y, z formules de u, v), convertis en triangles. Un BVH (découpe SAH) accélère la recherche des intersections, ce qui permet d'afficher plus d'un million de triangles.
- **Matériaux** : mat, métal, verre épais, vitre fine, peinture vernie (avec paillettes métallisées), lumière. Chaque matériau peut avoir une texture et un relief (*bump*) donnés par formule.
- **Zones** (*regions*) : une formule change le matériau d'une partie d'un objet ou y perce un trou (vitres, prises d'air, lignes de la route, flaques).
- **Lumière** : soleil ou lune avec ombres douces, ciel par formules ou par photo HDR équirectangulaire, lampes et projecteurs (phares avec coupure nette du faisceau, lampadaires), rebonds de lumière entre surfaces.
- **Brouillard** : la lumière est atténuée le long des rayons, avec une densité qui peut diminuer en altitude, et le brouillard s'éclaire des lampes (halos, cônes de lumière), de la lune et du ciel.
- **Caméra** : profondeur de champ, et flou de mouvement : les objets peuvent glisser (`shift`) ou tourner (`spin`) pendant la pose.
- **Image** : débruitage qui préserve les contours, exposition, halo autour des lumières (*bloom*), étoiles de diffraction, effet « photo HDR » (contraste local, saturation), courbe de réponse type film.
- **Défauts d'objectif** : vignettage, aberration chromatique et grain de pellicule, tous réglables.
- **Rendu** : parallèle sur tous les cœurs, et identique d'une exécution à l'autre (graine aléatoire fixe par ligne).

## Le format de scène

Le fichier est découpé en sections `[type nom]` contenant des lignes `clé = valeur`. Les valeurs peuvent être des formules (`sin`, `noise`, `fbm`, `smoothstep`, fonctions et courbes définies dans le fichier, etc.). L'en-tête de [`data/scene.txt`](data/scene.txt) documente tout le format. En voici un extrait :

```ini
[variables]
wheel_radius = 0.345
travel = 1.0                    # distance parcourue pendant la pose (flou de vitesse)

[material asphalt]
type = paint
color = 0.105 0.105 0.11
shine = 0.04
bump = 0.00015 * fbm(x * 55, 0.7, z * 55)

[motion wheel_spin]             # les roues roulent sans glisser
spin = -travel/wheel_radius*180/pi

[cylinder wheel_nut]
repeat = k 5
from = 0.043*cos(2*pi*k/5) 0.043*sin(2*pi*k/5) 0.080
to = 0.043*cos(2*pi*k/5) 0.043*sin(2*pi*k/5) 0.094
radius = 0.007
material = chrome
copies = wheels
motion = wheel_spin
```

Une clé mal orthographiée déclenche un avertissement au lancement, et chaque erreur indique son numéro de ligne.

## Organisation du code

| Fichier                 | Rôle                                                           |
|-------------------------|----------------------------------------------------------------|
| `src/main.cpp`          | rendu : rayons, éclairage, ciel, caméra, post-traitement       |
| `src/scene_loader.h`    | construction de la scène à partir du fichier                   |
| `src/config.h`          | lecture du fichier de scène                                    |
| `src/expr.h`            | langage de formules (analyse puis machine à pile)              |
| `src/mesh.h`            | maillage triangulaire et BVH                                   |
| `src/mesh_builders.h`   | formes de base converties en triangles                         |
| `src/shapes.h`          | interface des objets, objets en mouvement                      |
| `src/material.h`        | matériaux                                                      |
| `src/hdr_image.h`       | lecture des images Radiance `.hdr`                             |
| `src/vec3.h`, `src/ray.h` | vecteurs et rayons                                           |

## Crédits

La photo du ciel *Kloofendal 48d Partly Cloudy (Pure Sky)* vient de [Poly Haven](https://polyhaven.com/) et est sous licence CC0.
