"""Generic bakery assumption tables (recipes, bake time, shelf life) and fictional stock/roster.

Recipe, bake-minute and shelf-life values are ASSUMPTIONS taken from public generic recipes
(see SOURCES), not this bakery's real recipes. Stock, capacity and roster are FICTIONAL.
"""

INGREDIENTS: tuple[str, ...] = ("flour", "butter", "eggs", "sugar", "milk")

ASSUMPTION_NOTE = (
    "Assumption: generic public recipe values (grams per unit sold), not this bakery's recipes."
)
FICTIONAL_NOTE = "Fictional: invented for the demo (stock, capacity, staff roster), not measured."

# --- Sources (public pages) -------------------------------------------------------------
_U_BAGUETTE = "https://meilleurduchef.com/fr/recette/baguette-francaise-tradition.html"
_U_BAGUETTE_LAW = "https://europa.eu/expo2015/sites/default/files/files/recipes/EU-at-EXPO-Milano-2015_FRANCE-Bread-Recipe.pdf"
_U_CROISSANT = "https://condifa.fr/fr/recettes/pate-a-croissants/"
_U_CROISSANT10 = (
    "https://www.alimentarium.org/fr/system/files/atoms/files/PLLEC-07-croissants-au-beurre_0.pdf"
)
_U_GALETTE = "https://voyages.ideoz.fr/recette-galette-des-rois-frangipane/"
_U_CHOUX = "https://webtv.hotellerie-restauration.ac-versailles.fr/IMG/pdf/12-pa_te_a_choux.pdf"
_U_CHOUX2 = (
    "https://www.hotellerie-restauration.ac-versailles.fr/IMG/pdf/La_pate_a_choux-_F_Cecconi.pdf"
)
_U_FEUILLETEE = "https://cuisinedaubery.com/recipe/recette-pate-feuilletee-levee"
_U_BRIOCHE = (
    "https://patissland.fr/en/blogs/blog-de-recettes-patissland/recette-des-croissants-maison"
)
_U_STORAGE = "https://hgic.clemson.edu/factsheet/food-storage/"
_U_STORAGE2 = "https://pubs.nmsu.edu/_e/E118/"
_U_CHOUX_FALLBACK = "https://meilleurduchef.com/fr/recette/pate-choux.html"

# --- Recipe archetypes: grams of ingredient per unit sold (eggs at 60 g each) ------------
# Each article maps to (archetype, per-unit scale). Archetype values are for one reference unit.
_ARCHETYPES: dict[str, tuple[dict[str, float], float, str]] = {
    # name: (grams per reference unit, baker minutes per reference unit, source url)
    "baguette": ({"flour": 180, "milk": 0, "butter": 0, "eggs": 0, "sugar": 0}, 0.9, _U_BAGUETTE),
    "bread": ({"flour": 160, "butter": 0, "eggs": 0, "sugar": 0, "milk": 0}, 1.0, _U_BAGUETTE_LAW),
    "boule": ({"flour": 200, "butter": 0, "eggs": 0, "sugar": 0, "milk": 0}, 1.3, _U_BAGUETTE),
    "croissant": ({"flour": 45, "butter": 25, "eggs": 3, "sugar": 5, "milk": 8}, 1.6, _U_CROISSANT),
    "viennoiserie": (
        {"flour": 50, "butter": 25, "eggs": 6, "sugar": 10, "milk": 8},
        1.8,
        _U_CROISSANT10,
    ),
    "brioche": ({"flour": 55, "butter": 25, "eggs": 15, "sugar": 10, "milk": 10}, 1.5, _U_BRIOCHE),
    "feuillete": (
        {"flour": 55, "butter": 35, "eggs": 6, "sugar": 10, "milk": 0},
        2.0,
        _U_FEUILLETEE,
    ),
    "choux": ({"flour": 25, "butter": 20, "eggs": 45, "sugar": 25, "milk": 40}, 2.5, _U_CHOUX),
    "tartelette": (
        {"flour": 40, "butter": 30, "eggs": 30, "sugar": 30, "milk": 20},
        2.2,
        _U_CHOUX2,
    ),
    "cookie": (
        {"flour": 25, "butter": 20, "eggs": 8, "sugar": 25, "milk": 0},
        0.8,
        _U_CHOUX_FALLBACK,
    ),
    "cake": (
        {"flour": 300, "butter": 220, "eggs": 180, "sugar": 250, "milk": 100},
        14.0,
        _U_CHOUX_FALLBACK,
    ),
    "galette": (
        {"flour": 300, "butter": 330, "eggs": 150, "sugar": 140, "milk": 0},
        18.0,
        _U_GALETTE,
    ),
}

# article -> (archetype, scale)
_ARTICLE_MAP: dict[str, tuple[str, float]] = {
    # Breads
    "TRADITIONAL BAGUETTE": ("baguette", 1.0),
    "BAGUETTE": ("baguette", 0.95),
    "BANETTE": ("baguette", 0.95),
    "PAIN BANETTE": ("baguette", 0.95),
    "CEREAL BAGUETTE": ("baguette", 1.05),
    "BAGUETTE GRAINE": ("baguette", 1.05),
    "DEMI BAGUETTE": ("baguette", 0.5),
    "FICELLE": ("baguette", 0.6),
    "BANETTINE": ("baguette", 0.5),
    "MOISSON": ("baguette", 1.05),
    "COUPE": ("bread", 0.5),
    "SPECIAL BREAD": ("bread", 1.0),
    "VIK BREAD": ("bread", 1.0),
    "QUIM BREAD": ("bread", 1.0),
    "CAMPAGNE": ("boule", 1.1),
    "COMPLET": ("boule", 0.9),
    "SEIGLE": ("boule", 0.9),
    "PAIN": ("bread", 1.0),
    "BOULE 400G": ("boule", 1.0),
    "BOULE 200G": ("boule", 0.5),
    "SANDWICH COMPLET": ("bread", 0.7),
    "SAND JB EMMENTAL": ("bread", 0.7),
    "FORMULE SANDWICH": ("bread", 0.7),
    # Viennoiseries
    "CROISSANT": ("croissant", 1.0),
    "PAIN AU CHOCOLAT": ("viennoiserie", 1.0),
    "PAIN AUX RAISINS": ("viennoiserie", 1.1),
    "CROISSANT AMANDES": ("viennoiserie", 1.2),
    "PAIN CHOCO AMANDES": ("viennoiserie", 1.2),
    "CHAUSSON AUX POMMES": ("feuillete", 1.0),
    "KOUIGN AMANN": ("feuillete", 1.4),
    "GD KOUIGN AMANN": ("feuillete", 4.0),
    "BRIOCHE": ("brioche", 3.0),
    # Pastries
    "TARTELETTE": ("tartelette", 1.0),
    "ECLAIR": ("choux", 1.0),
    "PARIS BREST": ("choux", 1.4),
    "MILLES FEUILLES": ("feuillete", 2.0),
    "FLAN": ("tartelette", 1.2),
    "GRAND FAR BRETON": ("cake", 1.5),
    "FINANCIER X5": ("cookie", 2.0),
    "COOKIE": ("cookie", 1.0),
    # Event articles
    "GALETTE 8 PERS": ("galette", 1.0),
    "GAL POIRE CHOCO 4P": ("galette", 0.55),
    "GAL POIRE CHOCO 6P": ("galette", 0.8),
    "BUCHE 4PERS": ("cake", 1.0),
    "BUCHE 6PERS": ("cake", 1.5),
    "BUCHE 8PERS": ("cake", 2.0),
    "BRIOCHE DE NOEL": ("brioche", 5.0),
    "BRIOCHE DE PAQUES": ("brioche", 5.0),
    "NID DE PAQUES": ("brioche", 3.0),
    "OEUF CHOCOLAT": ("cookie", 6.0),
    "CREPES X6": ("tartelette", 2.0),
    "ENTREMETS 6P": ("cake", 1.5),
    "FRAISIER 6P": ("cake", 1.5),
    "PAIN SURPRISE": ("bread", 2.5),
    "PETITS FOURS X20": ("cookie", 8.0),
}

# Pre-fix: the "baguette" archetype lists milk first for key order only; clean below.
RECIPES: dict[str, dict[str, float]] = {}
BAKE_MINUTES: dict[str, float] = {}
SOURCES: dict[str, str] = {}
for _article, (_arch, _scale) in _ARTICLE_MAP.items():
    _grams, _minutes, _url = _ARCHETYPES[_arch]
    RECIPES[_article] = {ing: round(_grams.get(ing, 0.0) * _scale, 1) for ing in INGREDIENTS}
    BAKE_MINUTES[_article] = round(
        _minutes * _scale if _scale >= 1 else _minutes * (0.5 + _scale / 2), 2
    )
    SOURCES[f"recipe:{_article}"] = _url
    SOURCES[f"bake_minutes:{_article}"] = _url

# Crepes batter is milk/egg heavy: override the tartelette-derived numbers.
RECIPES["CREPES X6"] = {"flour": 150, "butter": 20, "eggs": 120, "sugar": 20, "milk": 300}
SOURCES["recipe:CREPES X6"] = "https://meilleurduchef.com/fr/recette/pate-crepes.html"
# Chocolate egg / easter nests: mostly chocolate (not tracked); keep only the small dairy share.
RECIPES["OEUF CHOCOLAT"] = {"flour": 0, "butter": 20, "eggs": 0, "sugar": 20, "milk": 60}
SOURCES["recipe:OEUF CHOCOLAT"] = _U_CHOUX_FALLBACK

# Shelf life of raw ingredients in days (generic extension-service storage guides).
SHELF_LIFE_DAYS: dict[str, int] = {
    "flour": 180,  # white flour, ~6 months in the pantry
    "butter": 60,  # refrigerated, conservative
    "eggs": 28,  # in-shell, refrigerated, ~4 weeks
    "sugar": 730,  # granulated, ~2 years
    "milk": 7,  # fresh, refrigerated, ~1 week
}
SOURCES.update({f"shelf_life:{i}": _U_STORAGE for i in ("flour", "butter", "sugar")})
SOURCES.update({f"shelf_life:{i}": _U_STORAGE2 for i in ("eggs", "milk")})

ARTICLE_GROUPS: dict[str, tuple[str, ...]] = {
    "galettes": ("GALETTE 8 PERS", "GAL POIRE CHOCO 4P", "GAL POIRE CHOCO 6P"),
    "buches": ("BUCHE 4PERS", "BUCHE 6PERS", "BUCHE 8PERS", "BRIOCHE DE NOEL"),
    "viennoiseries": (
        "CROISSANT",
        "PAIN AU CHOCOLAT",
        "PAIN AUX RAISINS",
        "CROISSANT AMANDES",
        "PAIN CHOCO AMANDES",
        "CHAUSSON AUX POMMES",
        "KOUIGN AMANN",
        "GD KOUIGN AMANN",
        "BRIOCHE",
    ),
    "baguettes": (
        "TRADITIONAL BAGUETTE",
        "BAGUETTE",
        "BANETTE",
        "PAIN BANETTE",
        "CEREAL BAGUETTE",
        "BAGUETTE GRAINE",
        "DEMI BAGUETTE",
        "FICELLE",
        "BANETTINE",
        "MOISSON",
    ),
    "crepes": ("CREPES X6",),
    "easter": ("BRIOCHE DE PAQUES", "NID DE PAQUES", "OEUF CHOCOLAT"),
}

# --- Fictional values (small artisan bakery, ~1,000-1,500 units/day, 4 bakers) -----------
STORAGE_CAPACITY_KG: dict[str, float] = {
    "flour": 1500.0,
    "butter": 200.0,
    "eggs": 120.0,
    "sugar": 300.0,
    "milk": 150.0,
}
INITIAL_STOCK_KG: dict[str, float] = {
    "flour": 700.0,
    "butter": 80.0,
    "eggs": 40.0,
    "sugar": 120.0,
    "milk": 50.0,
}
STAFF_ROSTER: dict = {
    "bakers": [
        {"name": "Baker A", "weekly_hours": 39.0, "leave_weeks": ["2026-08-03", "2026-08-10"]},
        {"name": "Baker B", "weekly_hours": 39.0, "leave_weeks": ["2026-08-10", "2026-08-17"]},
        {"name": "Baker C", "weekly_hours": 35.0, "leave_weeks": ["2026-07-27", "2026-08-03"]},
        {"name": "Baker D", "weekly_hours": 35.0, "leave_weeks": ["2026-08-17", "2026-08-24"]},
    ],
    "max_overtime_hours_per_baker_week": 6.0,
    "temp_hourly_cost_eur": 16.0,
}

# Sales coverage list, queried 2026-12-05 on sales_app_daily (units, 2025-12-08..2026-12-06,
# top 95 %, __CLOSED__ excluded), plus every article with a non-empty `event`:
#   TRADITIONAL BAGUETTE, CROISSANT, PAIN AU CHOCOLAT, COUPE, BANETTE, BAGUETTE, CEREAL BAGUETTE,
#   SPECIAL BREAD, FORMULE SANDWICH, TARTELETTE, BOULE 400G, CAMPAGNE, COOKIE, ECLAIR, VIK BREAD,
#   FICELLE, COMPLET, MOISSON, PAIN BANETTE, BANETTINE, SANDWICH COMPLET, BOULE 200G,
#   PAIN AUX RAISINS, PAIN, KOUIGN AMANN, QUIM BREAD, CROISSANT AMANDES, BAGUETTE GRAINE,
#   CHAUSSON AUX POMMES, PAIN CHOCO AMANDES, SAND JB EMMENTAL, BRIOCHE, GRAND FAR BRETON, SEIGLE,
#   PARIS BREST, FINANCIER X5, DEMI BAGUETTE, MILLES FEUILLES, GD KOUIGN AMANN, FLAN
#   Unmapped on purpose (no recipe): CAFE OU EAU, BOISSON 33CL, TRAITEUR, SUCETTE.
#   Event articles: see _ARTICLE_MAP "Event articles".


def resolve_articles(target: str) -> tuple[str, ...]:
    """Resolve a group name or a single mapped article; KeyError lists the valid groups."""
    if target in ARTICLE_GROUPS:
        return ARTICLE_GROUPS[target]
    if target in RECIPES:
        return (target,)
    raise KeyError(
        f"unknown target {target!r}; valid groups: {sorted(ARTICLE_GROUPS)}; "
        f"or one of the {len(RECIPES)} mapped article names"
    )
