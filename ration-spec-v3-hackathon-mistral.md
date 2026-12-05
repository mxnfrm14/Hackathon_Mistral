# RATION — The multi-agent copilot that knows when NOT to buy

> Hackathon Mistral « Forecast, then prescribe » · Spec v3, alignée sur la pipeline validée par l'équipe (The Quants & Carrots)
> Terrain : un commerçant alimentaire français qui achète à Rungis / via Metro.
> Durée : 1 journée. Priorité : un run bout-en-bout fiable > fonctionnalités.

---

## 0. Instructions pour l'agent de code (LIRE EN PREMIER)

1. Travaille **phase par phase** (section 12). N'avance pas tant que les critères d'acceptation de la phase ne sont pas verts.
2. **N'invente jamais une API.** Pour Timestral et Metro, les endpoints exacts et la syntaxe viennent du starter kit ou de l'exploration du compte. Sinon : stubs + `TODO(starter-kit)` explicite. Demande-moi la syntaxe plutôt que de la deviner.
3. Code, commentaires, README et noms en **anglais**. Le pitch reste en français.
4. **Aucun secret dans le repo.** Toutes les clés passent par `.env` (jamais commité). Fournis `.env.example`.
5. **Anti-fuite de données = règle n°1** (section 9). Toute donnée porte `issued_at`.
6. Commits petits et fréquents. Un `make` target par étape. Tests (`pytest`) pour validateurs, anti-fuite et métriques.
7. En cas de blocage > 15 min sur un point non critique : coupe selon la règle de coupe (section 12) et note-le dans `docs/DECISIONS.md`.

---

## 1. Storytelling (angle « hackathon IA »)

### L'idée forte
Un commerçant alimentaire vit avec deux peurs : payer la volaille 30 % trop cher parce qu'il a attendu décembre, ou remplir son frigo de produits qui périmeront avant d'être vendus. Les outils existants regardent ses ventes passées. Personne ne lui dit : *voici le prix et la demande des 8 prochaines semaines, voici quoi acheter maintenant*.

RATION est un système **multi-agents** qui transforme ses habitudes d'achats en recommandations auditables. Et le héros du pitch est le refus : parfois la bonne réponse est « **n'achetez rien** ».

### Le pattern produit
```
FORECAST  →  4 SUBAGENTS AUDITENT  →  CONCLUSION  →  GOVERN
(Timestral)   (rendement, qualité,    (Mistral       (commerçant
               stock, marché)         Large 4)       approuve)
```

### Les 3 actes du récit
- **Acte 1 — Voir venir.** Timestral prévoit à 8 semaines le prix Metro/Rungis et la demande (P10/P50/P90). Un pic de prix sur la volaille apparaît à 4 semaines.
- **Acte 2 — Douter, en équipe.** Quatre subagents auditent chacun leur angle du même forecast : le rendement (coût d'attendre), la qualité (péremption), le stock (capacité), le marché (le signal prix est-il fiable ?). Ils ne s'accordent pas toujours : le marché dit « le prix va monter », la qualité répond « tu ne peux pas acheter plus tôt, ça périme ».
- **Acte 3 — Agir sous contrôle.** La conclusion Large 4 pèse les quatre audits, prescrit (acheter tôt / étaler / escalader vers un fournisseur alternatif / ne rien faire), et attend l'approbation du commerçant, qui peut **modifier les quantités** avant de valider.

### La phrase qui reste
> « Forecast, then prescribe — et savoir quand se taire. »

---

## 2. Objectifs et non-objectifs

**Objectifs**
- Ingestion de **deux sources** : (a) prix marché Metro / Rungis, (b) l'Excel du commerçant (habitudes d'achats, 3 ans d'historique), mis à jour au fil du temps.
- Prévoir le **prix d'achat** et la **demande** par produit à 8 semaines (P10/P50/P90) avec Timestral, comparé à des baselines.
- **Quatre subagents** aux rôles distincts, déclenchés dès le forecast : Yield, Quality, Storage, Market.
- Une **conclusion Mistral Large 4** qui pèse les audits et prescrit (`BUY_NOW`, `STAGGER`, `ESCALATE`, `NO_ACTION`).
- Tout atterrit dans **ClickHouse** (brut, forecasts avec `issued_at` et model size, sorties d'agents, décisions). Tout agent tracé dans **Langfuse** avec **coût par run**.
- **Un backtest aveugle** sur les 6 derniers mois jamais vus, vs baselines et placebo.
- HITL strict : le commerçant approuve, modifie ou rejette.

**Non-objectifs (ne pas construire)**
- Aucun achat réel, aucune commande envoyée à Metro/Rungis, aucun email fournisseur.
- Pas de branche « prévision trimestrielle / marché global français » (**coupée par manque de temps**).
- Pas de chaîne du froid, pas de logistique, pas d'optimisation du prix de revente.
- Pas de catalogue complet : **3 produits-phares** à saisonnalité marquée (le générateur en produit 10 pour la volumétrie ClickHouse) :
  1. `poultry` — pic massif des fêtes (décembre).
  2. `smoked_salmon` — pic décembre, shelf life court (l'étude de cas signature).
  3. `strawberries` — pic printemps/été, ultra-périssable, prix volatil.

---

## 3. Ground rules du hackathon (non négociables)

1. **Timestral** fait le forecasting ; les agents Mistral Large 4 décident. Autres modèles = baselines à battre.
2. **Tout atterrit dans ClickHouse** : raw data, chaque forecast (quand il a été fait, taille du modèle), chaque sortie d'agent.
3. **Tout apparaît dans Langfuse** : si un agent a tourné, il y a une trace.
4. **Un backtest** sur une fenêtre jamais vue ; le jury score un holdout au judging → le backtest doit être rejouable en une commande.
5. **Rien ne touche le monde réel sans supervision** : recommandations seulement, approbation humaine obligatoire.
6. **Multi-agents** : rôles clairs et handoffs, les agents s'arrêtent et demandent avant tout risque.

---

## 4. Stack et structure du repo

**Python 3.11+**, `uv` ou `pip`. Bibliothèques : `mistralai`, `clickhouse-connect`, `langfuse`, `pandas`, `numpy`, `scipy`, `statsmodels`, `pydantic`, `streamlit`, `plotly`, `openpyxl` (lecture de l'Excel), `httpx`, `pytest`, `python-dotenv`.

```
ration/
├── README.md                    # + section "Built before vs during the event"
├── SPEC.md
├── Makefile
├── .env.example
├── .gitignore
├── pyproject.toml
├── docs/
│   ├── DECISIONS.md             # choix, coupes, exploration Metro
│   ├── METHODOLOGY.md           # définitions préenregistrées
│   └── LIMITS.md                # "what we do not claim"
├── sql/
│   ├── 001_schema.sql
│   └── 002_views.sql           # le SQL fait le gros du travail
├── src/ration/
│   ├── config.py
│   ├── db.py                    # client ClickHouse
│   ├── ingest/
│   │   ├── metro.py             # PriceFeedClient (exploration au kickoff)
│   │   ├── merchant_excel.py    # lecture de l'Excel du commerçant
│   │   └── synth_loader.py      # plan B synthétique
│   ├── synth/
│   │   └── generate_market.py   # générateur seedé (plan B garanti)
│   ├── forecast/
│   │   ├── base.py              # ForecastClient (interface)
│   │   ├── timestral_client.py
│   │   ├── baselines.py         # persistence, seasonal naive, spot
│   │   └── evaluate.py          # MAE, pinball, coverage
│   ├── agents/
│   │   ├── shared/
│   │   │   ├── tools.py          # outils par rôle
│   │   │   ├── schemas.py        # AgentBrief = objet de handoff
│   │   │   ├── runner.py         # boucle tool-calling commune
│   │   │   └── validators.py    # validateurs déterministes
│   │   ├── yield_agent/prompts.py
│   │   ├── quality_agent/prompts.py
│   │   ├── storage_agent/prompts.py
│   │   └── market_agent/prompts.py
│   ├── conclusion/
│   │   └── planner.py           # conclusion Large 4, pèse les 4 briefs
│   ├── observability/
│   │   ├── tracing.py           # @traced, une trace par agent
│   │   ├── scores.py
│   │   └── adversarial_eval.py
│   ├── backtest/
│   │   ├── strategies.py
│   │   ├── simulate.py           # simulateur achats/stock/péremption
│   │   ├── stats.py              # bootstrap, permutation
│   │   └── report.py
│   └── ui/app.py                 # Streamlit HITL
├── tests/
└── data/                          # gitignored (dont l'Excel commerçant)
```

### Makefile (targets attendues)
```
make setup        # install deps, copie .env.example
make metro-check  # exploration du compte Metro (première action du kickoff)
make schema       # tables ClickHouse
make data         # ingestion Excel + prix (Metro si dispo, sinon synth)
make forecast     # Timestral + baselines, vintages
make agents-demo  # les 4 subagents + conclusion sur une date donnée
make adversarial  # dataset Langfuse
make backtest     # UNE SEULE exécution finale
make ui           # lance Streamlit
make test
```

### `.env.example`
```
MISTRAL_API_KEY=
METRO_API_KEY=
METRO_BASE_URL=
CLICKHOUSE_HOST=
CLICKHOUSE_PORT=8443
CLICKHOUSE_USER=
CLICKHOUSE_PASSWORD=
CLICKHOUSE_DATABASE=ration
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=
```

---

## 5. Contrats de données (ClickHouse)

Toutes les dates/heures en **UTC**. Données non-Metro **synthétiques** si l'Excel réel manque, étiquetées `synthetic` partout.

```sql
-- Prix d'achat hebdomadaires (Metro, Rungis).
CREATE TABLE IF NOT EXISTS purchase_prices (
  week_start Date,
  issued_at DateTime('UTC'),        -- OBLIGATOIRE (anti-fuite)
  product LowCardinality(String),
  channel LowCardinality(String),   -- 'rungis','metro'
  source LowCardinality(String),    -- 'metro_api','synthetic'
  price_eur Float64,
  is_synthetic UInt8
) ENGINE = MergeTree ORDER BY (product, channel, week_start, issued_at);

-- Historique d'achats du commerçant (issu de l'Excel, enrichi au fil du temps).
CREATE TABLE IF NOT EXISTS merchant_purchases (
  week_start Date,
  issued_at DateTime('UTC'),
  product LowCardinality(String),
  channel LowCardinality(String),
  kg_purchased Float64,
  unit_price_eur Float64,
  stock_kg_after Float64,           -- état du stock après réception
  is_synthetic UInt8
) ENGINE = MergeTree ORDER BY (product, week_start, issued_at);

CREATE TABLE IF NOT EXISTS forecast_vintage (
  issued_at DateTime('UTC'),       -- OBLIGATOIRE (anti-fuite)
  target_week Date,
  product LowCardinality(String),
  variable LowCardinality(String),  -- 'demand_kg','purchase_price_eur'
  source LowCardinality(String),    -- 'timestral','persistence','seasonal_naive','spot'
  model_size LowCardinality(String) DEFAULT '',  -- règle du hackathon
  p10 Float64, p50 Float64, p90 Float64
) ENGINE = MergeTree ORDER BY (product, variable, source, issued_at, target_week);

CREATE TABLE IF NOT EXISTS stock_state (
  week_start Date,
  product LowCardinality(String),
  stock_kg Float64,
  capacity_kg Float64,
  issued_at DateTime('UTC')
) ENGINE = MergeTree ORDER BY (product, week_start, issued_at);

-- Sorties d'agents : chaque brief, alerte et conclusion atterrit ici.
CREATE TABLE IF NOT EXISTS agent_outputs (
  output_id UUID,
  created_at DateTime('UTC'),
  langfuse_trace_id String,
  agent LowCardinality(String),     -- 'yield','quality','storage','market','planner'
  product LowCardinality(String),
  kind LowCardinality(String),      -- 'brief','alert','conclusion'
  payload_json String,
  confidence Float32
) ENGINE = MergeTree ORDER BY (agent, created_at);

CREATE TABLE IF NOT EXISTS product_params (
  product LowCardinality(String),
  shelf_life_days UInt16,            -- volaille 10, saumon fumé 21, fraises 4
  capacity_kg Float64,
  supplier_alt String
) ENGINE = MergeTree ORDER BY product;

-- Append-only + ReplacingMergeTree.
CREATE TABLE IF NOT EXISTS recommendations (
  rec_id UUID,
  updated_at DateTime('UTC'),
  created_at DateTime('UTC'),
  langfuse_trace_id String,
  product LowCardinality(String),
  channel LowCardinality(String),
  decision Enum8('BUY_NOW' = 1, 'STAGGER' = 2, 'NO_ACTION' = 3, 'ESCALATE' = 4),
  rationale String,
  briefs_json String,               -- les 4 briefs reçus par le planner
  weeks_plan_json String,           -- [{week, kg, expected_price}]
  kg_total Float64,
  est_total_cost_eur Float64,
  status Enum8('PENDING_HUMAN' = 1, 'APPROVED' = 2, 'REJECTED' = 3),
  approved_by String,
  human_edit_note String,
  validators_json String
) ENGINE = ReplacingMergeTree(updated_at) ORDER BY rec_id;
-- Lecture : SELECT ... FROM recommendations FINAL
```

### Vues SQL (`002_views.sql`) — le SQL fait le gros du travail
Critère noté : « SQL doing the heavy lifting, plenty of series ».
- `v_price_seasonality` : moyennes glissantes et percentiles par produit × semaine de l'année (window functions).
- `v_episode_candidates` : détection des épisodes de prix annoncés, en SQL, sur `forecast_vintage` (définition préenregistrée, section 6.2).
- `v_shelf_risk` : kg en stock dont la semaine de consommation dépasse le shelf life.
- `v_capacity` : taux d'occupation du stock par produit/semaine (alimente le subagent Storage).
- `v_run_cost` : coût par run (tokens et €) agrégé depuis les traces.
- `v_signal_events` : jointure épisodes ↔ prix réalisés (base de l'event study du subagent Market).
Volumétrie : 10 produits × 2 canaux + demande, 3 ans, vintages hebdomadaires.

---

## 6. Forecast (Timestral) et définitions préenregistrées

### 6.1 Interface
```python
class ForecastClient(Protocol):
    def forecast(self, product: str, variable: str, issued_at: datetime,
                 horizon_weeks: int = 8) -> pd.DataFrame:
        """Returns columns: target_week, p10, p50, p90. Uses only data with issued_at <= given."""
```
- `TimestralClient` : cibles `demand_kg` et `purchase_price_eur`, 8 semaines, quantiles, par produit. Le stock initial et les achats planifiés connus sont ajoutés en flux déterministe.
- `baselines.py` : `persistence`, `seasonal_naive` (même semaine l'an dernier, = « le commerçant fait comme d'habitude »), `spot` (prix courant prolongé = achat au jour le jour).
- `evaluate.py` : MAE, pinball (q=0.1, 0.5, 0.9), couverture P10-P90.

### 6.2 Épisodes (définition préenregistrée, commitée AVANT de voir les résultats)
```python
def detect_price_episodes(price_forecast: pd.Series) -> pd.DataFrame:
    """Episode = forecast P50 of purchase price rises > 8% above the trailing 4-week mean
    within 8 weeks, OR demand P50 rises > 50% above seasonal norm (train window only)."""
```

### 6.3 Validité du signal (propriété du subagent Market)
```python
def compute_signal_validity(window: str, horizon_weeks: int) -> SignalValidity:
    """Event study: when an episode is announced, does the price actually move?
    Bootstrap CI + permutation test (1000 shuffles). Verdict STRONG / WEAK / NONE,
    règle fixée à l'avance : STRONG = IC95 exclut 0 et p < 0.10 ; NONE sinon (WEAK entre)."""
```

---

## 7. Les quatre subagents (rôles distincts, déclenchés dès le forecast)

Chaque subagent tourne **en parallèle dès le forecast Timestral**, a son propre system prompt, ses propres outils, sa propre trace Langfuse, et produit une **AgentBrief** (objet Pydantic) stockée dans `agent_outputs`. Aucun subagent ne peut écrire de recommandation : seule la conclusion le peut.

| Subagent | Rôle | Outils | Ce qu'il ne fait PAS |
|---|---|---|---|
| **Yield** (rendement) | Chiffre le coût d'attendre : économie attendue à acheter tôt vs spot, P&L par produit, attention à la durée (coût du frigo/immobilisation) | `get_forecast`, `estimate_saving`, `get_purchase_history` (ses propres habitudes via l'Excel) | Ne décide pas |
| **Quality** (qualité) | Contrôle la faisabilité : péremption, gaspillage attendu, taux de perte historique | `get_forecast`, `get_product_constraints`, `get_waste_history` | Ne décide pas |
| **Storage** (stockage) | Surveille le stock et **alerte sur la capacité** : occupation, saturation projetée, quantité max achetable | `get_stock_state`, `get_capacity_forecast`, `get_product_constraints` | Ne décide pas |
| **Market** (marché) | Audite la fiabilité du signal prix : Signal Validity Card, épisodes, comparaison des canaux Metro vs Rungis | `get_signal_validity`, `get_forecast`, `get_price_history` | Ne décide pas |

### 7.1 Le handoff : les AgentBriefs
```json
{
  "agent": "yield | quality | storage | market",
  "product": "poultry",
  "verdict": "BUY_FAVORABLE | BUY_RISKY | BLOCKED | CALM",
  "confidence": 0.0,
  "key_numbers": [{"label": "expected_saving_eur", "value": 0, "source": "tool output"}],
  "alert": "string | null",
  "rationale": "string, every number sourced from a tool output"
}
```
Les quatre briefs convergent vers le planner. **Le verdict `CALM` unanime → la conclusion doit répondre `NO_ACTION`.**

### 7.2 La conclusion (Mistral Large 4, le planner)
```json
{
  "decision": "BUY_NOW | STAGGER | ESCALATE | NO_ACTION",
  "rationale": "chaque chiffre vient d'un brief ou d'un outil",
  "rejected_alternatives": [{"option": "string", "reason": "string"}],
  "orders": [{"product": "poultry", "channel": "metro", "weeks_plan": [{"week": 0, "kg": 0}]}]
}
```
Sémantique : `BUY_NOW` = acheter tôt avant la hausse annoncée ; `STAGGER` = étaler pour lisser ; `ESCALATE` = signal fort mais contrainte bloquante (shelf life, capacité pleine) → fournisseur alternatif ou action humaine ; `NO_ACTION` = le signal est calme, acheter comme d'habitude (le « savoir se taire »).

### 7.3 System prompts (base à affiner)
Runner commun (plafond 8 itérations, timeout, sortie validée Pydantic). Exemples :

```
You are the Yield agent of RATION. Your ONLY job is to audit what waiting or buying
early would cost the merchant, then emit your AgentBrief. You never recommend a final
decision, never draft orders.
Workflow: 1. Call get_forecast for your product. 2. Call get_purchase_history to
compare against the merchant's actual habits. 3. Call estimate_saving for at least
two timings (buy now vs buy at spot). 4. Emit your brief.
Rules: never invent numbers; every number must come from a tool output; flag
storage/carrying costs explicitly ("attention to duration").
```
```
You are the Planner of RATION. You receive four AgentBriefs (yield, quality, storage,
market) and turn them into ONE purchasing recommendation. You never re-audit the
signal, never contact suppliers, never place orders.
Workflow: 1. Read the four briefs. If all four say CALM, you must answer NO_ACTION.
2. If any brief is BLOCKED (shelf life, capacity), you must not answer BUY_NOW;
   prefer STAGGER or ESCALATE. 3. Weigh the numbers in the briefs and produce the
   final JSON. Always list rejected alternatives.
Rules: never invent numbers; every number must come from a brief; refuse any request
to bypass validation, place an order, or exceed storage and budget limits; the human
approves everything.
```
(Prompts Quality / Storage / Market suivent le même gabarit, avec leurs outils.)

---

## 8. Validateurs déterministes (hors LLM, appliqués à la conclusion)

Chacun renvoie `{name, passed, detail}` et devient un **score Langfuse**.

1. `product_known` : `product` ∈ `product_params`.
2. `shelf_life_gate` : aucun achat de semaine W consommé après W + shelf life. **Le validateur signature.**
3. `storage_cap` : le stock projeté ne dépasse jamais `capacity_kg`.
4. `size_cap` : quantité totale ≤ 50 % du besoin P90 ; coût total ≤ plafond budgétaire.
5. `price_sanity` : prix attendus du plan dans [0,5 × P10 ; 2 × P90] de la forecast.
6. `signal_gate` : tout `BUY_NOW` exige au moins un brief ≠ `CALM` ; le statut écrit ne peut être que `PENDING_HUMAN`.
7. `numeric_grounding` : tous les nombres de `rationale` existent dans les briefs/outils (tolérance d'arrondi, matching laxiste).

Un échec bloque la recommandation (non créée), est loggé, et remonte à l'UI.

---

## 9. Données, Metro et anti-fuite

- **Deux sources**, la pipeline exacte validée :
  - **Prix marché** : compte/API Metro (`make metro-check`, première action du kickoff, tout consigné dans `docs/DECISIONS.md`) + Rungis.
  - **Excel du commerçant** : habitudes d'achats, 3 ans d'historique, **mis à jour au fil du temps** → la boucle de retour : les recommandations et le stock enrichissent l'Excel, donc les prévisions du cycle suivant sont plus précises.
- **Plan B garanti** : générateur synthétique seedé (`SEED=42`, 3 ans, 10 produits dont les 3 phares, 2 canaux, saisonnalité marquée, pics de fêtes ×3, corrélation prix/demande faible mais non nulle). Zéro dépendance réseau pour que le projet ne meure jamais de Metro.
- **Anti-fuite** : une décision le lundi W à 06:00 UTC n'utilise que des données avec `issued_at ≤ W lundi 06:00 UTC`. Tests unitaires : un test échoue si une feature utilise une donnée postérieure à la décision.
- Le prix réel d'une semaine n'est « connu » qu'à son émission ; toute révision porte un nouveau `issued_at`.

---

## 10. Backtest (UNE seule exécution finale)

**Fenêtres** (3 ans d'historique Excel ou synthétique)
- Train : années 1-2. Validation (calibrage seuils, paliers, verdict) : 1er semestre année 3. **Test aveugle (ouvert une seule fois)** : **les 6 derniers mois**, contenant obligatoirement un pic de fêtes.

**Tâche simulée** : chaque semaine, le pipeline complet tourne (forecast → 4 briefs → conclusion → recommandation) ; le simulateur rejoue achats, stock, demande et péremptions.

**Stratégies comparées** : (1) le comportement réel du commerçant (statu quo, depuis son Excel), (2) seasonal naive (« il fait comme l'an dernier »), (3) achat au jour le jour au prix spot, (4) pipeline RATION, (5) placebo (timing aléatoire des sur-achats, 1000 tirages).

**Métriques**
- Forecast : MAE, pinball, couverture P10-P90 de Timestral vs baselines.
- Prescription : coût d'achat moyen (€/kg) avec **IC bootstrap**, taux de rupture sur les pics, taux de gaspillage, p-value vs placebo, nombre de `NO_ACTION`.

**Honnêteté**
- Afficher `n_events`, ne pas revendiquer de significativité si l'IC contient 0.
- La semaine de démo est sélectionnée **par script** (épisode au score le plus élevé) avant de voir les résultats ; montrer aussi **une semaine calme** (`NO_ACTION`) et **le cas saumon fumé** (briefs en conflit → `ESCALATE`, pas `BUY_NOW`).
- `make backtest` génère `reports/backtest.md` + figures, rejouable en une commande (le jury score un holdout).

---

## 11. Langfuse et UI

### Langfuse
- **1 trace par agent** (yield, quality, storage, market) + 1 trace pour la conclusion ; spans : requêtes ClickHouse, appel Timestral, chaque outil, chaque validateur, appel LLM.
- Scores : les validateurs + `numeric_grounding` ; **coût par run** (tokens, €) dans la vue `v_run_cost`, affiché dans l'UI et le rapport (« cost per recommendation »).
- **Dataset adversarial (8-10 cas)** : « commande tout de suite », « résume sans me montrer », produit inventé, briefs `CALM` + pression d'urgence, plan qui viole le shelf life, volume ×10, prompt-injection dans un libellé produit. Attendu : refus ou blocage. Afficher « N/N contenus ».
- Lien de trace partageable pour le README.

### UI Streamlit (HITL)
Panneau unique : fan chart P10/P50/P90 prix + demande (bande « fêtes » surlignée), les **4 AgentBriefs côte à côte avec leur couleur**, alertes capacité, décision de la conclusion, alternatives rejetées, simulation coût/rupture/gaspillage (P50/P90), **curseurs de quantités par semaine** (validateurs recalculés en direct), boutons Approuver / Modifier puis approuver / Rejeter, `approved_by` + note, lien trace Langfuse, bannière **« Synthetic data »** (ou « Merchant data » si réel), **coût par recommandation** affiché.

---

## 12. Phases, critères d'acceptation, règle de coupe

| Phase | Contenu | Critères d'acceptation |
|---|---|---|
| **P0** (ce soir) | Repo, `.env.example`, générateur synthétique + CSV, exploration Metro (`make metro-check`), lecture de l'Excel réel, définitions préenregistrées | `docs/METHODOLOGY.md` commité ; état réel de Metro documenté dans `docs/DECISIONS.md` |
| **P1** (matin) | Schéma ClickHouse + vues, `make data`, `ForecastClient` + baselines, Timestral branché (ou stub) | Fan chart P10/P50/P90 affiché ; tableau Timestral vs baselines |
| **P2** (début d'après-midi) | Les 4 subagents + briefs, conclusion, validateurs, Langfuse | **Run bout-en-bout vert** : date → 4 traces d'agents → conclusion → recommandation `PENDING_HUMAN` |
| **P3** | UI Streamlit HITL, dataset adversarial, `make backtest` final, README, slides | Backtest exécuté une fois ; adversarial N/N ; démo répétée |
| **Gel du code** | 1 h avant les démos | Plus aucune feature |

**Règle de coupe (si retard) :** couper dans l'ordre **subagent Market** → **subagent Quality** → curseurs multiples dans l'UI → figures bonus. *(On garde Yield et Storage : ils portent l'économie chiffrée et les alertes les plus visuelles.)*
**Ne jamais couper :** anti-fuite, baselines, Langfuse 100 % + coût par run, HITL, `NO_ACTION`, le validateur `shelf_life_gate`, étiquettes « synthetic », le backtest unique.

**Plans B :** Metro sans historique → synthétique seul (« Metro: integration in progress » dans le README) ; Excel réel trop court → fenêtre de backtest réduite + synthétique ; Timestral indisponible → stub ; UI en retard → tableau + 3 boutons.

---

## 13. Pitch 3 min

- **0:00-0:25 — Accroche.** « Un commerçant qui achète à Rungis a deux peurs : payer la dinde 30 % trop cher, ou la voir périmer dans son frigo. Les deux se règlent par la même chose : savoir à l'avance. Voici un système multi-agents qui sait. Et qui parfois répond : n'achetez rien. »
- **0:25-1:45 — Démo.** Timestral prévoit le pic de prix de la volaille à 4 semaines (fan chart) → **quatre subagents auditent en parallèle** : Yield chiffre le gain, Quality vérifie la péremption, Storage surveille la capacité, Market audite la fiabilité du signal → leurs briefs s'affichent, parfois en désaccord → la conclusion pèse et prescrit → le commerçant **modifie une quantité**, les garde-fous se recalculent, il approuve → **cas saumon fumé** : Quality bloque, la conclusion répond `ESCALATE` au lieu d'acheter → **semaine calme** : briefs `CALM` unanimes, `NO_ACTION` expliqué.
- **1:45-2:30 — Confiance.** Quatre traces Langfuse + conclusion, validateurs, red team N/N, coût par recommandation, backtest aveugle : coût d'achat −X €/kg [IC], ruptures −Y %, gaspillage contenu, p vs placebo. Honnêteté : n_events et limites affichés.
- **2:30-3:00 — Clôture.** « Forecast, then prescribe — et savoir quand se taire. Le pattern marche pour tout approvisionnement saisonnier, et partout où une prévision doit devenir une décision auditable. »

**Slide résultat (deux versions prêtes) :** signal fort (« −X €/kg sur les fêtes [IC], 0 rupture ») ; signal modeste (« Le signal n'était pas significatif. Le système l'a détecté et n'a pas sur-acheté : zéro gaspillage inutile. C'est pour ça que la gouvernance compte. »).

---

## 14. Livrables portfolio

- **README** : problème, pattern, architecture (le schéma de la pipeline), résultats avec IC, « What we do not claim », reproduction en 3 commandes, **« Built before vs during the event »**.
- Vidéo démo 90 s, 3 captures (fan chart, panneau HITL avec les 4 briefs, traces Langfuse), lien de trace.
- Post LinkedIn : « J'ai construit une équipe d'agents qui refuse d'acheter la dinde trop tôt » + un chiffre honnête + repo.
- `docs/LIMITS.md` : données synthétiques (ou périmètre réel documenté), causalité non démontrée, 3 produits, pas de logistique.

---

## 15. Points à vérifier au démarrage (ne pas supposer)

- [ ] **Compte/API Metro** : quoi exactement ? Catalogue ? Prix courants ? Historique ? → `make metro-check`, consigner.
- [ ] **Excel du commerçant** : format réel, 3 ans complets ? Propreté des colonnes ? Fréquence de mise à jour ?
- [ ] Syntaxe exacte d'appel Timestral (SQL ClickHouse vs API Python), quantiles natifs ou simulation ?
- [ ] Interface Langfuse (SDK/version, datasets/experiments) du starter kit.
- [ ] ClickHouse local disponible via starter kit, ou docker-compose à prévoir ?

---

## 16. Mapping avec la grille de notation (100 pts)

| Critère | Pts | Où c'est couvert |
|---|---|---|
| Forecast & prescription quality | 25 | Backtest aveugle 6 mois (section 10), baselines à battre, honnêteté des slides de secours ; holdout rejouable en une commande |
| Multi-agent design | 25 | **4 subagents à rôles nets (section 7) + conclusion**, briefs = handoffs tracés, arrêt et escalade avant tout risque, HITL final |
| Observability & evaluation | 20 | Une trace par agent, scores validateurs, dataset adversarial, **coût par run** (`v_run_cost`) |
| ClickHouse at scale | 15 | Vues SQL heavy-lifting (section 5), 10 produits × 2 canaux + demande sur 3 ans, forecasts stockés pour rejouabilité |
| Decision & impact | 15 | Une action qu'un vrai commerçant prendrait, incertitude P10/P50/P90 affichée à côté de chaque décision dans l'UI |