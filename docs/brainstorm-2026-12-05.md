# RATION — Extrait du brainstorming (2026-12-05)

> Synthèse de la session de cadrage. Ce document s'appuie sur `ration-spec-v3-hackathon-mistral.md` et sur le schéma d'architecture de l'équipe.
> Légende : **[Décidé]** = validé par l'équipe · **[Proposé]** = proposition de Claude, pas encore validée · **[Ouvert]** = question en suspens.

---

## 1. Vision

- **[Décidé]** RATION n'est pas un simple copilote d'achat. Il aide le commerce à optimiser son **stock**, son **approvisionnement** et ses **finances**, tout en veillant à la **qualité des produits** et aux **tendances du marché**.
- **[Décidé]** Le récit porte sur la **gestion d'une boulangerie**, et non plus sur un commerçant de Rungis (volaille, saumon, fraises).
- **[Décidé]** Le cœur du projet :
  1. **Prévoir avec l'IA** (Timestral).
  2. Utiliser des **LLM pour chercher les postes à risque**. **Le LLM choisit lui-même quelles métriques mesurer** à partir des prévisions.
  3. **Un agent par spécialité** conclut sur son domaine (comme sur le schéma), puis une conclusion finale passe sous supervision humaine.
- **[Décidé]** **Les événements (galette des rois, etc.) doivent être anticipés et pris en compte par les agents. C'est très important.**

## 2. Sorties du système

- **[Décidé]** Recommandations d'**achat**, et recommandation d'**embauche** (renfort) si besoin.
- **[Décidé]** **L'écoulement du stock** sert à calculer les besoins.
- **[Proposé]** Prévoir les **ventes de produits finis** (baguettes, croissants, galettes, bûches), puis passer aux **besoins en ingrédients** grâce aux recettes (1 galette ≈ X g de beurre et Y g d'amandes), et enfin retirer le stock en place pour obtenir la quantité à acheter.
- **[Proposé]** Le volume de production donne les **heures de fournil nécessaires**. Quand il dépasse la capacité de l'équipe, l'agent Personnel recommande un renfort (extra ou apprenti).
- **[Proposé]** Le calcul recettes → ingrédients est un **outil fixe partagé**, pas un agent.

## 3. Interface : dashboard

- **[Décidé]** Un dashboard où le commerçant retrouve :
  - les **recommandations** (valider / modifier / rejeter) ;
  - son **stock**, saisi à la main au début, puis géré automatiquement si possible ;
  - des **graphiques** : **trait plein = données mesurées**, **pointillé = prévision**.
- **[Proposé]** Une bande P10–P90 autour du pointillé.
- Maquettes : reportées. On termine le cahier des charges d'abord.

```
┌ RATION ─────────────────────────────── semaine du 7 déc ┐
│ Recommandations (2)                                      │
│  ▸ Beurre · acheter 40 kg avant S01           [✓][✎][✗]  │
│  ▸ Renfort · 1 personne S01–S02               [✓][✎][✗]  │
├──────────────────────────────────────────────────────────┤
│ Stock            kg   capacité   périme le    [modifier] │
├──────────────────────────────────────────────────────────┤
│ Ventes galettes      ───── mesuré   ┄┄┄┄ prévu (P10–P90) │
└──────────────────────────────────────────────────────────┘
```

## 4. Prévisions

- **[Décidé]** Timestral fait les prévisions.
- **[Décidé]** Horizon de **8 semaines maximum**, découpé en segments plus courts si besoin.
- **[Proposé]** Prévision par jour sur les 2 premières semaines, puis par semaine.

## 5. Données

### Ventes : données réelles
- **[Décidé]** On utilise un vrai jeu de données de boulangerie trouvé sur internet.
- **[Proposé]** **French Bakery Daily Sales** (Kaggle, Matthieu Gimbert, `matthieugimbert/french-bakery-daily-sales`) : environ 234 000 tickets, **janvier 2021 → septembre 2022**, colonnes date, heure, n° de ticket, article, quantité, prix unitaire.
  - À vérifier : la licence, et la présence des galettes et bûches dans la liste des articles.

### Prix d'achat
- **[Décidé]** Utiliser des données de marché **Rungis** et **Metro**.
- **Rungis** : les cotations officielles du **RNM (FranceAgriMer)** sont publiques, y compris sur data.gouv.fr, avec une catégorie « beurre, œuf et fromages ». **À vérifier** : un historique beurre et œufs sur 2021–2022.
- **Metro** : aucun historique public trouvé. **[Proposé]** Récupérer les prix actuels via le compte Metro au démarrage. L'historique vient de Rungis.
- **Trou à combler** : farine, sucre, chocolat (produits secs, probablement absents de Rungis). **[Proposé]** Séries de prix INSEE, ou à défaut des prix fixes affichés comme hypothèse.

### Stock
- **[Décidé]** Les stocks initiaux sont **fictifs**. Ce sont les seules données inventées.

### Ingrédients suivis
- **[Proposé]** Beurre (volatil, congelable), farine (stockage sec), œufs, crème et lait (périssables, sensibles aux crises), chocolat et amandes (pics d'événements, cacao instable), fruits frais (conservation très courte, cas où Qualité bloque).

## 6. Agents

- **[Décidé]** Équipe :
  1. **Rendement + Finance** (fusionnés)
  2. **Qualité**
  3. **Marché**
  4. **Stockage**
  5. **Personnel** (nouveau)
- **[Proposé]** Chaque agent dispose d'un **catalogue de métriques** (taux de perte, trésorerie engagée, saturation du stock, etc.). Il **choisit** celles qu'il calcule et justifie son choix, le tout tracé dans Langfuse.
- **[Proposé]** Un **calendrier des événements** accessible à tous : Épiphanie, Chandeleur, Pâques, fête des mères, Noël, vacances scolaires, jours fériés, fermeture d'août. Chaque agent doit dire quels événements tombent dans les 8 semaines et leur impact sur son domaine.
- **[Décidé]** Agent **Événements** : passe en premier, étudie l'effet de chaque événement sur les ventes de l'an passé, vérifie si la prévision Timestral le capte, et produit une note pour les autres agents.
- **[Décidé]** Un run couvre **toute la boulangerie** ; l'agent final produit un plan business unique (achats + renfort).
- **[Décidé]** Pas de **Contradicteur** dans ce round.
- **[Ouvert]** Autres agents envisagés :
  - **Météo** : nécessite une source de données en plus, gain incertain.

## 7. Backtest

- **Constat** : le jeu de données couvre seulement 21 mois. Les 6 derniers mois (avril–septembre 2022) ne contiennent ni Noël ni galette, ce qui contredit la règle de la spec (3 ans, test sur les 6 derniers mois avec un pic de fêtes).
- **[Proposé]** Test aveugle sur **décembre 2021 – février 2022** (Noël, galette, Chandeleur), en n'entraînant les modèles que sur les données d'avant. On garde ainsi un an d'historique, dont la galette de janvier 2021.

## 8. Constats techniques sur le repo

- Le repo est presque vide. Le `main.py` actuel plante : `langfuse.trace()` n'existe plus dans le SDK Langfuse v5. Il appelle aussi `mistral-large-latest` au lieu de Large 4.
- Seules les dépendances `mistralai` et `langfuse` sont installées.
- Le projet utilise Python 3.14, alors que la spec dit 3.11+. Il faudra vérifier que toutes les bibliothèques sont compatibles.
- Inconnues de la spec (§15) : syntaxe Timestral (SQL ClickHouse ou API Python), instance ClickHouse fournie ou non, contenu du compte Metro.

## 9. Prochaines étapes

1. Trancher la question des agents supplémentaires (Événements / Contradicteur / Météo).
2. Valider les propositions ci-dessus : backtest, ingrédients, découpage des prévisions, catalogue de métriques.
3. Vérifier les données : licence Kaggle et articles, historique RNM beurre et œufs 2021–2022, source pour farine, sucre et chocolat.
4. Comparer les approches de construction, puis rédiger le cahier des charges complet (`docs/superpowers/specs/`).

## Sources

- [French Bakery Daily Sales – notebook kagglehub](https://rajivsam.github.io/r2ds-blog/notebooks/bakery_sales_data.html)
- [Who is the French Bakery?](https://rstudio-pubs-static.s3.amazonaws.com/1214801_a42a8e59be9942caba27d8fd7138323d.html)
- [Transaction pattern analysis](https://anaya33.github.io/transaction-pattern-analysis)
- [RNM – dépliant FranceAgriMer](https://RNM.FranceAgriMer.fr/rnm/depliantRNM.pdf)
- [RNM – mode d'emploi du site](https://www.franceagrimer.fr/content/download/23915/document/Mode%20d%27emploi%20site%20RNM.pdf)
- [Cotations RNM sur data.gouv.fr](https://data.gouv.fr/fr/datasets/r/7058704c-9fa9-4ca2-876a-e8da0b36d333)
- [INSEE – prix moyens à la consommation](https://insee.fr/en/plan-du-site/famille-bdm/103157792)
