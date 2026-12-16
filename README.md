# EX format meta report

Metagame, matchup and decklist analysis of every completed online EX (RS to PK) Pokémon TCG event on Limitless.

Site: https://matadogas.github.io/ptcg-ex-meta/

Rebuild:

```
python3 fetch.py          # download events from the public Limitless API (cached in data/raw)
python3 build_dataset.py  # tidy tables
python3 classify.py       # label decks Limitless calls "Other"
python3 analyze.py        # skill-adjusted matchups, tiers, list variants, card effects
python3 variant_model.py  # deck-version model
python3 build_site.py     # static site into docs/
```
