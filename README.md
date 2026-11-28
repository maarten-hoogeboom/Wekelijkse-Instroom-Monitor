# Wekelijkse-Instroom-Monitor (Eerstejaars Opleiding)
Het voorspellen van studenteninstroom vraagt om maatwerk. De informatiebehoefte, datastructuren en besluitvormingsprocessen verschillen per universiteit en faculteit. Zo worden de velden acadplan en subplan binnen de FMG en de FEB verschillend gebruikt. Een model dat voor de ene organisatie goed werkt, is daarom niet zonder meer geschikt voor een andere. Het CEDA-/Npuls-model sluit bijvoorbeeld niet zonder aanpassingen aan op de specifieke wensen van de FEB. Ook het FEB-model vraagt om aanpassingen voordat het bij andere faculteiten, zoals de FMG, kan worden ingezet.

Tegelijkertijd hebben deze toepassingen veel gemeen. Ze gebruiken deels vergelijkbare gegevens en doorlopen vergelijkbare verwerkingsstappen, zoals het inlezen en valideren van data, het koppelen van opleidingen en tracks en het samenvoegen van modeluitkomsten. Daardoor overlapt ook een deel van de Python-code waarmee deze toepassingen worden gebouwd.

Het SID-framework richt zich op dit herbruikbare deel. Het biedt een gedeelde technische basis voor dataverwerking en terugkerende taken, terwijl universiteiten en faculteiten hun eigen modellen, aannames en dashboards kunnen blijven gebruiken. Het framework schrijft dus geen uniforme voorspelmethode voor, maar maakt het mogelijk om verschillende maatwerkoplossingen efficiënter en consistenter te ontwikkelen en te onderhouden.

De huidige Python-implementatie gebruikt de packagenaam wim_framework.



## Installatie

Python 3.12:

```bash
pip install komt er aan
```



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
import polars as pl
from wim_framework.api import forecast_pipeline
from wim_framework.profiles import ForecastProfile
from wim_framework.prior import load_prior_tables, add_trackgroup_id

profile = ForecastProfile(
    profile_id="faculty",
    study_year=2026,
    group_columns=["origin"],
)

# Deze prior moet óók een origin-kolom hebben: één prior per groep/herkomst.
prior, mapping = load_prior_tables("priors/prior_2026.xlsx", profile.group_columns)
core = pl.read_parquet("data/corebestand.parquet")
if "trackgroup_id" not in core.columns:
    core = add_trackgroup_id(core, mapping, profile.group_columns)

result = forecast_pipeline(core=core, prior=prior, profile=profile)
print(result.applications)
print(result.conversion_rates)
print(result.model_prediction)
print(result.posterior)
```

## Priors en alias-ID's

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
bedoeld als werkende Bayesiaanse modellen.
