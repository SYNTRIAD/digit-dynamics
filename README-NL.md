# Digit dynamics

Deze repository onderzoekt vaste punten en cycli van bewerkingen op de cijfers van gehele getallen. Zij bevat expliciete definities, onderzoeksnotities, Python-code en reproduceerbare tellingen. Het oorspronkelijke AI-ondersteunde onderzoek vormde een vertrekpunt voor het latere AXIOM-werk.

De herbeoordeling van november 2026 vervangt de eerdere brede bewijsclaims door afzonderlijke bewijzen, correcties en gecontroleerde eindige berekeningen. Het [oorspronkelijke materiaal](archive/2026-11-18/README.md) blijft bewaard.

## Resultaten

- De formule `b*(b+1)*(b**(k-3)-1)` geeft vaste punten van de ongevulde 1089-trick-map voor `b >= 3`, `k >= 5`. De decimale familie hoort bij [OEIS A393794](https://oeis.org/A393794).
- Het eerdere uniciteitsvermoeden is weerlegd: `108910890` en `109999890` zijn beide negencijferige vaste punten. Een constructie levert aanvullende voorbeelden bij iedere lengte vanaf negen cijfers. Jingwen Fan heeft onafhankelijk dezelfde weerlegging gepubliceerd ([doi:10.5281/zenodo.24647793](https://doi.org/10.5281/zenodo.24647793)). Een correctie van A393794 staat als concept bij de OEIS ter beoordeling.
- Vaste cijferbreedte en natuurlijke cijferlengte leveren verschillende systemen op. Die conventies staan nu expliciet in de definities en code.
- Exact gewogen inputklassen reproduceren de basintellingen, waaronder de twee oorspronkelijke grote vastepuntbasins. Het tellen van cycli en de entropie zijn gecorrigeerd. Een onafhankelijke directe enumeratie controleert kleinere domeinen.

De volledige classificatie van de ongevulde trick-map is hiermee niet vastgesteld. Zie [resultaten](docs/results.md), [correcties](docs/corrections.md) en het [claimregister](review/claims.json).

## Reproduceren

Gebruik Python 3.11 of later en een virtuele omgeving. De bibliotheek gebruikt alleen de standaardbibliotheek; voor tests wordt pytest geïnstalleerd.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce.py --out repro_out
python scripts/verify_reference.py
```

De reproductie bouwt alle 35 gecontroleerde domeinresultaten en de papertabellen opnieuw op. Het gaat om exacte tellingen met onderbouwde reducties, zonder nieuwe GPU-prestatieclaim. De [handleiding](docs/reproducibility.md) specificeert domeinen, controles, hashes en manuscriptbouw.

## Lezen

- [Paper A](papers/paper_A.pdf): definities, vastepuntconstructies en bewijzen.
- [Paper B](papers/paper_B.pdf): technische correctie- en reproductienotitie over attractorbasins.
- [Documentatie](docs/README.md): de actuele technische leesroute is Engelstalig.
- [Eindrapport](review/REPORT.md), [architectuur](ARCHITECTURE.md) en [archief](archive/2026-11-18/README.md).

## OEIS en methode

A393794 is de directe verbinding met digit-dynamics. De latere knoop- en graafbijdragen hebben een eigen scope; het [bijdragenregister](review/oeis.json) onderscheidt nieuwe entries, annotaties en de vastgestelde status. A395029 is inmiddels goedgekeurd.

AI-gebruik wordt feitelijk verantwoord in de [methodebeschrijving](docs/methodology.md). De effectiviteit van de werkwijze ten opzichte van alternatieven is niet gemeten. De papers bieden leesbare wiskundige argumenten en computationele controles; verificatie met een formele bewijsassistent of externe peerreview wordt niet geclaimd.

Manuscriptauteur: Remco Havenaar. Citeer de gebruikte notitie en commit. [MIT-licentie](LICENSE).
