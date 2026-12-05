import pytest

from ration import bakery as b


def test_recipes_and_bake_minutes_same_keys():
    assert set(b.RECIPES) == set(b.BAKE_MINUTES)


def test_recipe_ingredients_valid_and_non_negative():
    for article, recipe in b.RECIPES.items():
        for ing, grams in recipe.items():
            assert ing in b.INGREDIENTS, (article, ing)
            assert grams >= 0, (article, ing)


def test_baguette_flour_plausible():
    assert 120 <= b.RECIPES["TRADITIONAL BAGUETTE"]["flour"] <= 200


def test_shelf_life_keys_are_ingredients():
    assert set(b.SHELF_LIFE_DAYS) <= set(b.INGREDIENTS)


def test_every_recipe_has_source():
    for article in b.RECIPES:
        src = b.SOURCES[f"recipe:{article}"]
        assert src.startswith("http") or src == b.ESTIMATE, article


def test_fictional_tables_cover_ingredients():
    assert set(b.INITIAL_STOCK_KG) == set(b.INGREDIENTS)
    assert set(b.STORAGE_CAPACITY_KG) == set(b.INGREDIENTS)
    assert 3 <= len(b.STAFF_ROSTER["bakers"]) <= 5


def test_resolve_articles():
    galettes = b.resolve_articles("galettes")
    assert galettes and all(a in b.RECIPES for a in galettes)
    assert b.resolve_articles("CROISSANT") == ("CROISSANT",)
    with pytest.raises(KeyError, match="galettes"):
        b.resolve_articles("nope")


def test_groups_are_mapped():
    for name in ("galettes", "buches", "viennoiseries", "baguettes", "crepes", "easter"):
        assert b.ARTICLE_GROUPS[name]
        assert all(a in b.RECIPES for a in b.ARTICLE_GROUPS[name])


def test_buche_and_far_quantities_plausible():
    assert 60 <= b.RECIPES["BUCHE 4PERS"]["flour"] <= 120
    assert b.RECIPES["BUCHE 8PERS"]["flour"] <= 200
    assert b.RECIPES["GRAND FAR BRETON"]["flour"] <= 300


def test_bake_minutes_marked_unsourced():
    assert all(b.SOURCES[f"bake_minutes:{a}"] == b.BAKE_MINUTES_SOURCE for a in b.BAKE_MINUTES)
