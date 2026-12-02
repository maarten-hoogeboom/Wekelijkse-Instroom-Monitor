# Wekelijkse-Instroom-Monitor (Eerstejaars Opleiding)
Het voorspellen van de studenteninstroom vraagt om maatwerk. De informatiebehoefte, datastructuren en besluitvormingsprocessen verschillen per universiteit en faculteit. Er is daarom geen one-size-fits-all-oplossing. Een model dat voor de ene toepassing is ontwikkeld, sluit niet zonder aanpassingen aan op de wensen van een andere universiteit of faculteit.

Tegelijkertijd zijn er duidelijke overeenkomsten tussen verschillende toepassingen. Ze werken met deels vergelijkbare gegevens en voeren vergelijkbare verwerkingsstappen uit. Daardoor is er ook overlap in de Python-code die voor deze toepassingen wordt gebruikt.

Het WIM-framework richt zich op het herbruikbare deel van deze Python-code. Het biedt een gedeelde technische basis voor het verwerken van gegevens en het uitvoeren van terugkerende taken, terwijl universiteiten en faculteiten ruimte houden om hun eigen modellen, aannames en dashboards in te richten. Het framework is dus een middel om verschillende maatwerkoplossingen efficiënter en consistenter te ontwikkelen en te onderhouden.

[![Bekijk de documentatie](doc/WIM_Framework_visual.png)](doc/WIM_Framework_visual.pdf)


## Achtergrondinformatie

> [!NOTE]
> In 2025 heeft de Radboud Universiteit, in samenwerking met CEDA, een framework ontwikkeld voor het voorspellen van de studenteninstroom. De code en documentatie zijn beschikbaar in de [GitHub-repository van CEDA](https://github.com/cedanl/studentprognose).

Onder de vlag van het [AI4Business Lab](https://ai4business.uva.nl/) werd binnen de Faculteit Economie en Bedrijfskunde (FEB) van de Universiteit van Amsterdam een project gestart om deze aanpak ook binnen de FEB toe te passen. Hoewel de methode een waardevol vertrekpunt vormde, bleken er enkele praktische beperkingen.


Begin 2025 is binnen de Faculteit Economie en Bedrijfskunde (FEB) van de Universiteit van Amsterdam een project gestart, in samenwerking met [AI4Business](https://ai4business.uva.nl/). Het oorspronkelijke doel was om het ontwikkelde [Radboud/CEDA model](https://github.com/cedanl/studentprognose) te implementeren. Hoewel het [Radboud/CEDA model](https://github.com/cedanl/studentprognose) een erg waardevol vertrekpunt vormde, bleken er enkele praktische beperkingen.



Zo zijn Studielink-telbestanden beschikbaar voor de jaren 2021–2026, maar bevatten deze ook schakelstudenten die buiten de beoogde instroomprognoses vallen. Met individuele Studielink-sleutelbestanden kunnen deze studenten via een koppeling met SIS worden uitgesloten. Deze gegevens zijn echter pas beschikbaar vanaf 2024, waardoor onvoldoende historische gegevens overblijven om het tijdreeksmodel op dezelfde manier toe te passen.

Daarnaast bestond de behoefte om prognoses te maken voor opleidingen en tracks waarvoor weinig of geen historische data beschikbaar waren. Dit vroeg om een flexibelere aanpak dan het [Radboud/CEDA model](https://github.com/cedanl/studentprognose).

Daarom is binnen de FEB een eigen prognosemodel ontwikkeld, waarin verschillende methoden worden gecombineerd om de instroom op verschillende momenten in het aanmeldseizoen te voorspellen. Dit model is inmiddels geïmplementeerd en gekoppeld aan een dashboard. Voor een verdere beschrijving van de meest recente implementatie wordt verwezen naar de [masterscriptie van Roel Lust](doc/Roel_Thesis.pdf).

>[!IMPORTANT]
> De code in deze repository bevat niet het mdoel dat binnen de FEB is ontwikkeld. Dit model is eigendom van de FEB en kan daarom niet openbaar worden gedeeld (helaas). Deze repository bevat uitsluitend het WIM-framework



Het Wekelijkse-Instroom-Monitor (WIM)-framework bouwt voort op de technische ervaring die tijdens dit project is opgedaan. Het richt zich op het herbruikbare deel van de ontwikkelde Python-code, zodat ook andere universiteiten en faculteiten hun eigen prognosemodellen kunnen ontwikkelen op basis van een gedeelde technische basis.





## Installatie

Python 3.12:
```bash
pip install --//--
```

> [!WARNING]
> WIP (Het werkt nog niet)


## Contracten

Vaste voorspelsleutel:
`study_year, program_id, trackgroup_id, fixus, vcode`.

Extra dimensies worden uitsluitend bepaald door `ForecastProfile.group_columns`.
Voorbeelden: `[]`, `["origin"]`, `["studenttype"]`,
`["origin", "studenttype"]`, of andere aangeleverde kolomnamen.
Een studenttype-kolom is nergens in de implementatie hardcoded.

| Tabel | Extra verplichte kolommen |
| --- | --- |
| WIM corebestand | `status`, `count` |
| Applications | `application_count`, `application_var` |
| Conversion rates | `p_estimated`, `p_var` |
| Model prediction | `model_prediction_mean`, `model_prediction_var` |
| Posterior | `posterior_mean`, `posterior_var` |

`status` is `enrolled`, `requested` of `withdrawn`.
`vcode` is een WIM-telweek van 1 tot en met 55, niet een ISO-weeknummer.
Alle variantiekolommen zijn **varianties**, geen standaarddeviaties.
Outputgemiddelden en varianties hebben datatype Float64.

`institution_id`, `type_he` en `origin` zijn optionele standaardkolommen in
het corebestand. Als je meerdere instellingen samen aanlevert, voeg dan
`institution_id` toe aan `group_columns` om vermenging te voorkomen.
Nullwaarden in sleutels, actieve dimensies en verplichte meetkolommen zijn
niet toegestaan. Extra kolommen blijven toegestaan.

De standaard application- en conversiemodellen leveren alleen waargenomen
weken op. De standaard posteriorfunctie maakt **alle 55 weken per priorgroep**:
ontbreekt een modelvoorspelling, dan blijven `posterior_mean` en `posterior_var`
gelijk aan de prior. `prediction_available` maakt dit zichtbaar. Er worden
geen fictieve coretellingen of toekomstprognoses aangemaakt.

## Gebruik

```python
print("Hello Wolrd")
```

<!-- ## Priors en alias-ID's

Een ruwe prior heeft minimaal:
`study_year, program_id, fixus, track_id_type, track_id, prior_mean, prior_var`,
aangevuld met de geconfigureerde groepsdimensies.
Metadata zoals `faculty`, `program`, `track` en `type_he` mag worden meegeleverd.

`track_id="123;456"` koppelt beide aliases aan canonieke `trackgroup_id="123"`.
`track_id_type` is de naam van de corekolom met het alias-ID.
Zonder aparte tracks kan dat `program_id` zijn met `track_id=str(program_id)`.

`prior_to_track_tables` levert:
- `trackgroups`: genormaliseerde priors, inclusief extra dimensies en metadata;
- `id_mapping`: aliases voor koppeling op `program_id`, `fixus` en het alias-ID.

De mapping geldt over studiejaren heen. Een alias kan niet ongemerkt van
canonieke trackgroep veranderen. Niet-gematchte coretellingen vallen bij
`add_trackgroup_id` af, overeenkomstig het prior-universum.

De posteriorfunctie accepteert de **genormaliseerde** prior, zonder `vcode`.
Bij extra dimensies moet de prior hetzelfde groepsniveau hebben. Een prior
op alleen trackniveau wordt niet automatisch gekopieerd naar herkomst- of
studenttypesubgroepen. Aggregeer eerst de modeluitvoer naar trackniveau of
lever passende subgroeppriors aan; aggregatie van varianties vereist eigen
keuzes over onderlinge afhankelijkheid.

## Eenvoudige defaults en aannames

- `simple_counts`: som van aanvragen per groep/week; standaard tellen alle
  drie statussen mee. Variantiebaseline: telling maal `variance_scale`.
  Dit model extrapoleert nog geen toekomstige instroom.
- `beta_binomial`: Beta-gecorrigeerd aandeel `enrolled` in de gekozen
  statuspopulatie. `p_var` betreft onzekerheid over de kans, niet `p*(1-p)`
  als Bernoulli-variantie. Nog openstaande aanvragen zijn geen definitieve
  mislukkingen: deze simpele statusbaseline vervangt geen eindconversiemodel.
- `independent_moments`: exacte momenten van `A*P` **als A en P onafhankelijk
  zijn**. Dit is onzekerheid over verwachte inschrijvingen, zonder aanvullende
  binomiale uitkomstrandomness. Gebruik een custom functie voor gezamenlijke
  draws, covariantie of een posterior predictive count-verdeling.
- `normal_normal`: precisiegewogen Normal-Normal update. De modeluitvoer wordt
  daarbij als benaderde likelihood behandeld. Dit is niet geldig als dezelfde
  prior al in de modeluitvoer zit. Geen sequentiële dubbelweging tussen weken.
  Een modelvariantie van nul resulteert in die deterministische modeluitkomst.
- `credible_interval` is gereserveerd voor eigen uitvoerfuncties: deze defaults
  leveren alleen gemiddelde en variantie, geen intervalkolommen.
- Delta-opslag is instellingsspecifiek en wordt niet door deze pipeline gedaan.

## Eigen functies via de API

Registratie van losse functies:

```python
from wim_framework.api import (
    applications_registry, conversions_registry,
    predictions_registry, posterior_registry,
)

# eigen_applications(core, *, group_columns, **config) -> ApplicationsSchema
applications_registry.register_function("my_applications", eigen_applications)

# eigen_rates(core, *, group_columns, **config) -> ConversionRateSchema
conversions_registry.register_function("my_rates", eigen_rates)

# eigen_prediction(applications, rates, *, group_columns, **config)
# -> ModelPredictionSchema
predictions_registry.register_function("my_prediction", eigen_prediction)

# eigen_posterior(model_prediction, prior, *, group_columns, **config)
# -> PosteriorSchema
posterior_registry.register_function("my_posterior", eigen_posterior)
```

Dit zijn registratiesyntaxvoorbeelden; de vier eigen functies moeten eerst
zelf worden gedefinieerd. Kies vervolgens de registratienamen in het profiel.
Application- en conversieregistraties accepteren ook modelklassen: de
constructor ontvangt de bijbehorende config, en `forecast` ontvangt het
corebestand en `group_columns`. Alle inputs en outputs worden door de API
gevalideerd. Een custom posterior bepaalt zelf of alle 55 weken nodig zijn;
het generieke schema valideert het bereik en de unieke sleutel, niet volledigheid.

`HierarchicalBayesianApplications` en `HierarchicalBinomialConversions` zijn
alleen expliciete compatibiliteitsstubs, niet standaard geregistreerd en niet
bedoeld als werkende Bayesiaanse modellen. -->
