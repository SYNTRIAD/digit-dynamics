# Gefaseerd uitvoeringsplan: herbeoordeling digit-dynamics

- Datum: 18 november 2026
- Status: volledig uitgevoerd en gecontroleerd op 18 november 2026
- Uitgangspunt: commit `99cc274024f080fc8df26adc52440ce199f21df9`

## Opdracht en beoogd resultaat

De repository wordt een compact, professioneel onderzoeksartefact waarin definities, code, resultaten, bewijzen en reproduceerbare experimenten op elkaar aansluiten. De README geeft snel toegang tot die kern. De methodebeschrijving verantwoordt de inzet van AI feitelijk en behandelt de ontstaansgeschiedenis als onderzoeksgeschiedenis.

De uitvoering omvat inhoudelijke herbeoordeling van beide papers, herstel van getroffen code en experimenten, actualisering van literatuur en OEIS-verwijzingen, consolidatie van documentatie en bewaring van historisch materiaal. De oplevering bestaat uit een gecontroleerde lokale werkbranch, bijgewerkte bronnen en PDF's, reproduceerbare resultaten en een eindrapport met resterende beperkingen.

Het aantal overblijvende theorema's, families en papers volgt uit de bevindingen. Een kleinere verzameling houdbare uitspraken is een geslaagde uitkomst. De huidige aantallen en titels zijn geen acceptatiecriteria.

## Werkwijze voor autonome uitvoering

1. Werk de fasen achtereenvolgens af. Ga door zodra het controlepunt van een fase is gehaald. Vraag geen bevestiging voor routinematige keuzes binnen deze opdracht.
2. Toets ook de voorafgaande diagnose opnieuw. Leg waarneming, interpretatie en conclusie afzonderlijk vast. Een fout in de diagnose wordt gecorrigeerd voordat zij als uitgangspunt voor wijzigingen dient.
3. Kies bij onvolledige onderbouwing een aantoonbaar beperktere formulering. Gebruik een vermoeden, een open bewijsverplichting of een historische observatie wanneer dat de juiste status is.
4. Bewaar oorspronkelijke artefacten voordat ze worden vervangen of verplaatst. Registreer oude en nieuwe locaties; houd publiek geciteerde toegangspaden bruikbaar.
5. Gebruik beschikbare modellen voor afleiding, tegenvoorbeelden, implementatie en kritiek. Verhoog een bewijsstatus uitsluitend op grond van de bijbehorende bewijsgrond. Leg gebruikte modellen en gereedschappen vast voor zover die werkelijk bekend zijn.
6. Gebruik een geïsoleerde Python-omgeving. Voer controles uit die passen bij de wijziging. Herhaal omvangrijke berekeningen alleen bij gewijzigde semantiek, relevante codewijzigingen of onverklaarde verschillen.
7. Leg per fase besluiten, uitgevoerde commando's, resultaten en resterend werk vast. Hervat na een onderbreking vanaf dit dossier.
8. Rond de opdracht lokaal af. Externe publicatie, OEIS-mutaties, communicatie met derden en wijzigingen in de private AXIOM-repository vallen buiten deze uitvoering. Publieke bronnen kunnen worden geraadpleegd; private AXIOM-inhoud dient uitsluitend als context en wordt niet overgenomen in de publieke repository.

### Beslisregels bij onzekerheid

| Situatie | Zelfstandig vervolg |
|---|---|
| Een uitspraak is weerlegd | Bewaar het tegenvoorbeeld; corrigeer of trek de uitspraak in en werk afhankelijke claims bij. |
| Het bewijs ondersteunt slechts een deel van de uitspraak | Versmal domein, voorwaarden of conclusie tot wat daadwerkelijk volgt. |
| Alleen een eindig domein is gecontroleerd | Rapporteer exact dat domein en de gebruikte procedure. |
| Er is geen sluitend bewijs | Markeer als vermoeden of onbeslist; verwijder de uitspraak uit het overzicht van bewezen resultaten. |
| Nieuwheid is niet vastgesteld | Beschrijf het resultaat zonder prioriteitsclaim en vermeld de gevonden verwante literatuur. |
| Een historische run is niet reproduceerbaar | Bewaar hem met herkomst en beperkingen; onderscheid hem van nieuw gecontroleerde resultaten. |
| GPU of andere historische hardware ontbreekt | Gebruik exacte CPU-berekeningen, caching of een bewezen equivalente reductie. Publiceer uitsluitend de daadwerkelijk gecontroleerde domeinen. |
| Twee documenten overlappen | Behoud één actuele bron en archiveer de overige versies met verwijzingen. |
| Paper B mist na correcties een zelfstandige bijdrage | Werk de houdbare inhoud uit als technische onderzoeksnotitie of appendix bij het hoofdmanuscript. |
| Een verdere architectuuruitbreiding is niet nodig voor de behouden claims | Houd de implementatie beperkt tot de vereiste semantiek en controles. |

## Fase 0 — Referentietoestand en onderzoeksdossier

**Doel:** vastleggen welke toestand wordt beoordeeld en verlies van historische informatie voorkomen.

Werkzaamheden:

- Controleer werkboom en repository-instructies. Bescherm eventuele inmiddels aanwezige gebruikerswijzigingen.
- Maak een werkbranch voor de herbeoordeling en leg uitgangscommit en omgeving vast.
- Inventariseer centrale bestanden en kopieën onder `EN/` en `NL/`, inclusief inhoudelijke verschillen, coderingen en PDF-versies.
- Inventariseer interne links, extern geciteerde repositorypaden en afhankelijkheden tussen documenten, data en code.
- Leg de oorspronkelijke papers, gepubliceerde claims en databestanden vast in een manifest met hashes en hun oorspronkelijke commitpaden. Bewaar oorspronkelijke bytes bij archivering.
- Maak een voortgangsdossier met fasestatus, beslislogboek, verificatiecommando's en hervatpunten. Houd dit uitvoeringsmateriaal herkenbaar apart van de uiteindelijke gebruikersdocumentatie.

**Oplevering:** inventaris, referentiemanifest, linkoverzicht en voortgangsdossier.

**Controlepunt:** elke voorgenomen verplaatsing of vervanging heeft een traceerbare oorspronkelijke versie; de gezaghebbende huidige bestanden zijn geïdentificeerd.

## Fase 1 — Claims, diagnose, bronnen en OEIS

**Doel:** voor iedere substantiële publieke uitspraak vaststellen wat wordt beweerd en welke onderbouwing beschikbaar is.

Werkzaamheden:

- Maak een machineleesbaar claimregister met stabiele identifiers voor uitspraken uit papers, README, architectuurdocument en centrale documentatie.
- Registreer per claim: oorspronkelijke tekst en locatie, afbeelding/pipeline, grondtal, cijferlengte, domein, nulbeleid, kwantoren, bewijsgrond, afhankelijkheden, bronnen, controles en voorgenomen verwerking.
- Gebruik minimaal de statussen `proved`, `checked_finite_domain`, `conjectured`, `refuted`, `unresolved` en `historical_unverified`. Definities en zuiver redactionele uitspraken krijgen een afzonderlijk type.
- Bewaar bij `proved` ook het bewijstype: volledig wiskundig bewijs, gecontroleerd bewijs voor een eindige ruimte, of bewijs dat door een formele bewijsassistent is gecontroleerd. Deze typen blijven zichtbaar onderscheiden.
- Reproduceer de kritieke bevindingen uit de diagnose met kleine zelfstandige berekeningen die geen kennisbanklabels of bestaande bewijsuitvoer als waarheid aannemen.
- Controleer de genoemde OEIS-entries op inhoud, offset, status, auteurschap, eerdere bijdragen en de precieze relatie met digit-dynamics of AXIOM. Behandel een nieuwe reeks en een aanvulling afzonderlijk.
- Verifieer bibliografische gegevens en vervang onvindbare referenties door controleerbare bronnen waar beschikbaar. Leg onopgeloste bronvragen vast.
- Onderzoek relevante oude en recente literatuur over Kaprekar-dynamiek, omkeer- en complementfamilies, attractorbasins, entropie en AI-ondersteunde wiskunde. Vergelijk per behouden resultaat de concrete bijdrage met die bronnen.

**Verplichte onderzoekspunten uit de eerste diagnose:**

- Overlap en eindigheid van de opgevoerde families; het verschil tussen een invariant cijfermultiset en een vast getal.
- Repunits in grondtal 3; voorwaarden en scherpte van de Armstrong-bovengrens; indexering van de relatie met A001232.
- Voorwaarden van de Lyapunov-uitspraken, inclusief onderscheid tussen daling van het getal en daling van de cijfersom.
- Het compositielemma van Paper B. Herhaal onder expliciete semantiek de onafhankelijke telling op alle vijfcijferige inputs voor `1089 -> digit_pow4`, `digit_pow4 -> 1089` en hun compositie. Controleer ook de aannamen over het domein.
- Cyclusidentiteit, behandeling van nul, betekenis van convergentie en het verband tussen de papertabellen en de opgeslagen hashes.
- Wat de bestaande tests en AI-audits werkelijk controleren.

**Oplevering:** claimregister, reproduceerbare getuigen, bronnenregister en overzicht van correcties op de eerste diagnose.

**Controlepunt:** iedere hoofdclaim heeft een eigenaar in het register, een expliciet domein en een onderbouwde voorlopige status. Semantisch onduidelijke claims blijven onbeslist tot fase 2.

## Fase 2 — Wiskundige en operationele semantiek

**Doel:** precies vastleggen welk systeem iedere behouden claim onderzoekt.

Werkzaamheden:

- Definieer getallen met variabele cijferlengte en cijferstrings met vaste breedte afzonderlijk. Geef voor elke gebruikte afbeelding bronruimte en doelruimte op.
- Behoud de ongevulde omkeerbewerking van de geregistreerde 1089-trick-map als expliciete definitie voor het bijbehorende resultaat.
- Specificeer vaste-breedte-Kaprekar en eventuele geprojecteerde pipelines afzonderlijk wanneer behouden claims die gebruiken. Geef projectie een concrete betekenis op representaties.
- Leg per operator vast: grondtal, breedte, voorloopnullen, nul, cijferproduct met nullen, complement, omkering, lengtegroei en gedrag buiten het gekozen bereik.
- Bewijs sluiting of begrensdheid wanneer een conclusie een eindige toestandsruimte of uiteindelijke periodiciteit vereist. Een eindig startdomein is op zichzelf onvoldoende.
- Leg vast hoe attractoren als cycli worden geïdentificeerd, hoe vaste punten worden onderscheiden van bereikbare attractoren buiten het startdomein, en hoe basins worden geteld.
- Definieer convergentieafstand, dominant basinaandeel, entropie, iteratielimiet en onbesliste trajecten. Een timeout is geen attractor.
- Koppel iedere claim en historische dataset aan de juiste semantiek. Houd resultaten van verschillende modellen gescheiden.

**Zelfstandige keuze:** de bestaande map wordt niet stilzwijgend veranderd om een klassieke stelling of oud resultaat passend te maken. Ondersteun meerdere semantieken alleen waar dat voor de behouden resultaten nodig is.

**Oplevering:** compacte semantische specificatie en bijgewerkt claimregister.

**Controlepunt:** elke behouden claim correspondeert met één ondubbelzinnige definitie; de voorbeelden met `10 -> digit_sum -> reverse` en Kaprekar vanaf `2111` zijn onder elke gebruikte conventie verklaard.

## Fase 3 — Implementatie en betekenisvolle verificatie

**Doel:** code laten rekenen volgens de specificatie en onterechte zekerheid uit de verificatielaag verwijderen.

Werkzaamheden:

- Herstel installatie, module-imports, testconfiguratie en reproduceercommando's vanuit een schone omgeving. Documenteer de daadwerkelijk ondersteunde Python- en afhankelijkheidsversies.
- Implementeer de vereiste semantiek expliciet in de centrale code. Versioneer wijzigingen die bestaande resultaten beïnvloeden.
- Canonicaliseer cycli tot één attractoridentiteit en behoud hun overgangsvolgorde. Gebruik dezelfde identiteit voor aantallen, basins en entropie.
- Behandel nul uitsluitend als vast punt wanneer de betreffende afbeelding nul op nul afbeeldt.
- Maak domeininstellingen daadwerkelijk uitvoerbaar; verwijder of verduidelijk instellingen die alleen metadata blijken te zijn.
- Verwerk onbesliste trajecten, foutcondities en eventuele rekenlimieten expliciet.
- Herstel bewijs- en kennisbanklabels. Een sjabloon of aanwezig `PROVEN`-label mag geen sluitend bewijs suggereren.
- Leg herkomst en resultaatidentiteit vast met semantiekversie, codeversie, parameters, domein en uitkomst. Licht toe wat hashes en certificaten wel aantonen.
- Voeg gerichte regressiecontroles toe voor gevonden fouten en vergelijk de centrale runner op kleine domeinen met een onafhankelijke implementatie.

Verplichte controles omvatten cyclusrotaties, nul onder complement, lengteverlies, verschil tussen vaste en variabele breedte, onbesliste trajecten en de onjuiste modulariteitsclaim voor omkering met getuige `11`.

**Oplevering:** herstelde centrale implementatie, passende tests en uitvoerbare installatie- en reproductiecommando's.

**Controlepunt:** de relevante tests slagen; zelfstandige kleine tellingen stemmen overeen met de runner; de gevonden foutieve bewijsbeoordeling wordt niet meer als volledig bewijs gepresenteerd.

## Fase 4 — Bewijzen en mathematische bijdrage reconstrueren

**Doel:** de inhoud van de papers opnieuw opbouwen vanuit de gecontroleerde definities en bewijzen.

Werkzaamheden:

- Reconstrueer elke te behouden stelling met volledige voorwaarden en een leesbare afleiding. Verwijder impliciete sprongen van eindige controle naar algemene geldigheid.
- Herstel tellingen, grondtalvoorwaarden, indexeringen en onderscheid tussen noodzakelijke en voldoende voorwaarden.
- Behandel de vastepuntfamilie achter A393794 en de classificatie/uniciteit ervan als afzonderlijke bewijsverplichtingen.
- Onderzoek gerichte uitbreidingen, zoals andere grondtallen, wanneer een concrete afleiding binnen de bestaande vraagstelling haalbaar is. Rapporteer nieuwheid uitsluitend na broncontrole.
- Trek weerlegde uitspraken in, inclusief afgeleide conclusies en samenvattingen. Construeer geen kunstmatig disjuncte families uitsluitend om het oude aantal te behouden.
- Herbeoordeel het compositielemma en alle daarop steunende uitleg. Neem alleen een vervangende stelling op als de benodigde aanvullende voorwaarden en het bewijs zelfstandig zijn uitgewerkt.
- Controleer definities en claims over contractiviteit, basin-entropie en groeisnelheden. Definieer termen zoals "mixing" en "generic" of vervang de betreffende uitspraak door een nauwkeurige observatie.
- Gebruik exacte berekeningen of een bewijsassistent waar die een concrete bewijsverplichting helpen afhandelen. Vermeld uitsluitend werkelijk uitgevoerde formele controles.

**Oplevering:** dossier met behouden bewijzen, weerleggingen, open vragen en een gemotiveerde afbakening van de bijdrage per manuscript.

**Controlepunt:** elke als bewezen te publiceren claim heeft een controleerbare bewijsgrond; alle afhankelijke teksten zijn geïdentificeerd. Onbesliste onderzoeksvragen krijgen een passende status en blokkeren de overige resultaten niet.

## Fase 5 — Experimenten en reproduceerbare resultaten

**Doel:** uitsluitend resultaten publiceren die aan een exacte definitie en herhaalbare berekening zijn gekoppeld.

Werkzaamheden:

- Maak een experimentenmatrix voor de behouden claims: pipeline, semantiek, grondtal, inputbereik, uitsluitingen, iteratiebeleid en te rapporteren maten.
- Begin met kleine controleerbare gevallen en voer daarna de relevante grotere domeinen uit. Herbereken alle tabellen die door gewijzigde semantiek of attractortelling zijn geraakt.
- Gebruik caching en reducties alleen met een onderbouwing dat zij de bedoelde telling en basingewichten behouden. Een versnelde controle telt dezelfde mathematische objecten.
- Vergelijk CPU- en GPU-uitvoer op representatieve domeinen als een GPU-route wordt behouden. Houd apparaat- en getalbereikbeperkingen zichtbaar.
- Exporteer exacte tellingen, canonicale cyclusidentiteiten en trajectgetuigen. Leid percentages en entropie af uit de tellingen met vastgelegde afronding.
- Bewaar oude datasets herkenbaar als historische resultaten. Vervang hun hashes niet alsof het dezelfde run betreft.
- Genereer papertabellen en verificatiegegevens uit dezelfde gezaghebbende resultaatbestanden. Controleer aantallen, noemers en de koppeling met hashes.
- Voer de gedocumenteerde reproductieroute uit vanuit een schone checkout of kopie. Bewaar commando's, omgeving, looptijd en manifest.

**Oplevering:** gecontroleerde datasets, generatie van tabellen, resultaatmanifesten en reproductieverslag.

**Controlepunt:** elke actuele numerieke claim is uit meegeleverde gegevens en code te reconstrueren. Niet opnieuw gecontroleerde historische omvang- of hardwareclaims worden als zodanig vermeld en tellen niet mee als nieuwe verificatie.

## Fase 6 — Documentatie consolideren en archief aanleggen

**Doel:** een korte actuele leesroute met behoud van relevante onderzoeksgeschiedenis.

Beoogde actuele kern:

| Bestand | Functie |
|---|---|
| `README.md` | Engelstalige introductie, afgebakende resultaten, snelle start en verwijzingen. Richtomvang 400-650 woorden. |
| `README-NL.md` | Nederlandse ingang met dezelfde kernclaims en verwijzingen. |
| `docs/README.md` | Korte leesroute en onderscheid tussen actuele documentatie en archief. |
| `docs/semantics.md` | Definities en operationele conventies. |
| `docs/results.md` | Resultatenoverzicht met claimstatus, bewijs en experimentverwijzingen. |
| `docs/reproducibility.md` | Installatie, commando's, domeinen, uitvoer en controle. |
| `docs/methodology.md` | Feitelijke AI-bijdragen, menselijk werk, validatie en beperkingen. |
| `ARCHITECTURE.md` | Beknopte beschrijving van de actuele code en de relatie met historische prototypes. |

Werkzaamheden:

- Consolideer de uitvoering tot één centrale codebasis. Vergelijk kopieën vóór archivering en behoud relevante unieke wijzigingen.
- Archiveer eerdere reflecties, prompts, beoordelingen, ontwikkelverhalen, publicatiestrategieën en verouderde handleidingen met datum, oorspronkelijke locatie en status.
- Voeg bij ingetrokken of vervangen wetenschappelijke claims een compacte correctienotitie toe. Bewaar de originele tekst als historisch materiaal.
- Zorg dat historische tests en code niet onbedoeld door de actuele test- of pakketconfiguratie worden meegenomen.
- Vervang oude publiek gebruikte documentatiepaden waar nodig door korte verwijspagina's met de actuele status en bestemming.
- Beschrijf AI-assistentie concreet: welke taken zijn uitgevoerd, welke bewijsgrond er is en welke beperkingen gelden. Houd effectiviteit van de methode gescheiden van de geldigheid van afzonderlijke resultaten.
- Behandel tijdswinst, P↔V-fasen en cognitieve interpretaties als historische analyse tenzij metingen de betreffende uitspraak ondersteunen.
- Beschrijf de relatie met AXIOM als herkomst en vervolgonderzoek op basis van publieke informatie. Houd de wetenschappelijke onderbouwing van deze repository zelfstandig beschikbaar.
- Controleer alle actuele tekst op overbodige herhaling, oude aantallen, antropomorfe claims, onbewezen nieuwheid en ongedefinieerde termen.

**Oplevering:** compacte actuele documentatie, één codebasis, archiefindex en correctieoverzicht.

**Controlepunt:** een nieuwe lezer kan via de README definities, resultaten, bewijsstatus en reproductie vinden. De hoofdroute bevat geen wederzijdse AI-beoordelingen als bewijs voor juistheid.

## Fase 7 — Manuscripten, verwijzingen en publiceerbare artefacten

**Doel:** de gecontroleerde inhoud verwerken tot samenhangende, zelfstandige manuscriptversies.

Werkzaamheden:

- Herschrijf Paper A rond de overblijvende bijdrage. Laat titel, abstract en conclusie de uiteindelijke inhoud volgen.
- Werk Paper B uit als zelfstandig manuscript wanneer er een eigen houdbare bijdrage resteert; kies anders een technische notitie of appendix. Leg die keuze inhoudelijk vast.
- Scheid bekende resultaten, herafleidingen, nieuwe bewezen resultaten, eindige experimenten en vermoedens zichtbaar.
- Werk de literatuurverwijzingen bij met geverifieerde bibliografische gegevens. Verwijder onbewezen prioriteitsclaims.
- Voeg een korte feitelijke AI-verantwoording en expliciete beperkingen toe. Gebruik geen fictieve onafhankelijkheid of formele verificatie.
- Voorzie nieuwe versies van een datum en correctiegeschiedenis. Bewaar eerdere manuscriptversies en houd bestaande publiek geciteerde paperpaden begrijpelijk.
- Compileer de LaTeX-bronnen en controleer citaties, labels en verwijzingen. Render de PDF's en inspecteer pagina's op leesbaarheid, tabellen, afbrekingen en ontbrekende tekens.
- Synchroniseer README, documentatie, claimregister, tabellen en manuscripten.

**Oplevering:** herziene manuscriptbronnen en visueel gecontroleerde PDF's, met versie- en correctiegeschiedenis.

**Controlepunt:** abstract en conclusie bevatten uitsluitend uitspraken die door de tekst en het dossier worden gedragen. Er zijn geen onopgeloste verwijzingen of verschillen tussen bron, tabel en PDF.

## Fase 8 — Eindcontrole en overdracht

**Doel:** aantonen dat de repository als geheel voldoet aan de opdracht.

Werkzaamheden:

- Voer installatie, relevante tests, onafhankelijke referentiegevallen, reproductieroute en manuscriptbouw uit vanuit een schone omgeving.
- Controleer de keten van iedere hoofdclaim: definitie -> implementatie of bewijs -> resultaat -> tabel -> README/manuscript.
- Doe een aparte kritische lezing met nadruk op randgevallen, ontbrekende voorwaarden, te sterke kwantoren, cirkelredeneringen en onbewezen nieuwheid. Dit is een aanvullende controlepass; externe peerreview wordt alleen vermeld wanneer die werkelijk heeft plaatsgevonden.
- Controleer publieke links, archiefverwijzingen, taalconsistentie en de scheiding tussen actuele en historische inhoud.
- Maak per afgeronde fase of samenhangende wijziging een lokale commit. Lever een eindrapport met controles, behouden bijdragen, ingetrokken claims, resterende vermoedens en niet herhaalde historische experimenten.
- Werk dit plan en het voortgangsdossier bij naar de werkelijk bereikte toestand.

**Eindacceptatie:**

- [x] De README is compact, feitelijk en technisch uitvoerbaar.
- [x] Er is één gezaghebbende codebasis en één actuele technische documentatieroute.
- [x] De gebruikte cijferlengte-, nul- en grondtalconventies zijn expliciet.
- [x] Hoofdclaims hebben een passende bewijsstatus en traceerbare onderbouwing.
- [x] Aangetroffen fouten zijn gecorrigeerd of zichtbaar ingetrokken, inclusief afhankelijke uitspraken.
- [x] Actuele attractor- en basinstatistieken gebruiken correcte cyclusidentiteiten en expliciete noemers.
- [x] Hashes, data en papertabellen verwijzen naar dezelfde experimenten.
- [x] De gedocumenteerde installatie-, test- en reproductiecommando's werken.
- [x] Manuscriptbronnen en PDF's komen overeen en zijn inhoudelijk en visueel gecontroleerd.
- [x] OEIS-verwijzingen en bijdragebeschrijvingen zijn gedateerd gecontroleerd.
- [x] Historische inhoud blijft traceerbaar; private AXIOM-inhoud is niet gepubliceerd.
- [x] Het eindrapport vermeldt de werkelijk uitgevoerde controles en resterende beperkingen.

## Voortgang

| Fase | Status | Voorwaarde voor afronding |
|---|---|---|
| 0. Referentietoestand | Afgerond | Inventaris en bescherming van oorspronkelijke artefacten. |
| 1. Claims en bronnen | Afgerond | Volledig hoofdclaimregister en herhaalde diagnosecontroles. |
| 2. Semantiek | Afgerond | Ondubbelzinnige definities voor alle behouden claims. |
| 3. Implementatie | Afgerond | Code en onafhankelijke controles stemmen overeen. |
| 4. Wiskunde | Afgerond | Bewijs, weerlegging of expliciete open status per claim. |
| 5. Experimenten | Afgerond | Traceerbare actuele resultaten en werkende reproductie. |
| 6. Documentatie | Afgerond | Compacte leesroute, centrale code en toegankelijk archief. |
| 7. Manuscripten | Afgerond | Gecorrigeerde bronnen en gecontroleerde PDF's. |
| 8. Eindcontrole | Afgerond | Eindacceptatie en lokale overdracht voltooid. |

## Uitkomst

Alle negen fasen zijn afgerond. Het [eindrapport](REPORT.md), [validatierecord](validation.json) en [voortgangsdossier](PROGRESS.md) leggen de werkelijk uitgevoerde controles en resterende beperkingen vast. De wetenschappelijke bronboom is vanuit een schone checkout en een geïsoleerde Python-omgeving gecontroleerd. De herziene papers bevatten conventionele bewijzen en eindige controles; hun bewijsstatus is niet gebaseerd op formele bewijsassistenten of externe peerreview.
