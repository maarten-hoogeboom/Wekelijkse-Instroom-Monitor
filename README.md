# Wekelijkse-Instroom-Monitor (Eerstejaars Opleiding)
Het voorspellen van de studenteninstroom vraagt om maatwerk. De informatiebehoefte, datastructuren en besluitvormingsprocessen verschillen per universiteit en faculteit. Er is daarom geen one-size-fits-all-oplossing. Een model dat voor de ene toepassing is ontwikkeld, sluit niet zonder aanpassingen aan op de wensen van een andere universiteit of faculteit.

Tegelijkertijd zijn er duidelijke overeenkomsten tussen verschillende toepassingen. Ze werken met deels vergelijkbare gegevens en voeren vergelijkbare verwerkingsstappen uit. Daardoor is er ook overlap in de Python-code die voor deze toepassingen wordt gebruikt.

Het WIM-framework richt zich op het herbruikbare deel van deze Python-code. Het biedt een gedeelde technische basis voor het verwerken van gegevens en het uitvoeren van terugkerende taken, terwijl universiteiten en faculteiten ruimte houden om hun eigen modellen, aannames en dashboards in te richten. Het framework is dus een middel om verschillende maatwerkoplossingen efficiënter en consistenter te ontwikkelen en te onderhouden.

[![Bekijk de documentatie](doc/WIM_Framework_visual.png)](doc/WIM_Framework_visual.pdf)


## Achtergrondinformatie

> [!NOTE]
> In 2025 heeft de Radboud Universiteit, in samenwerking met CEDA, een framework ontwikkeld voor het voorspellen van de studenteninstroom. De code en documentatie zijn beschikbaar in de [GitHub-repository van CEDA](https://github.com/cedanl/studentprognose).

Begin 2025 is binnen de Faculteit Economie en Bedrijfskunde (FEB) van de Universiteit van Amsterdam een project gestart, in samenwerking met [AI4Business](https://ai4business.uva.nl/). Het oorspronkelijke doel was om het ontwikkelde [Radboud/CEDA model](https://github.com/cedanl/studentprognose) te implementeren. Hoewel het [Radboud/CEDA model](https://github.com/cedanl/studentprognose) een erg waardevol vertrekpunt vormde, bleken er enkele praktische beperkingen.



Zo zijn Studielink-telbestanden beschikbaar voor de jaren 2021–2026, maar bevatten deze ook schakelstudenten die buiten de beoogde instroomprognoses vallen. Met individuele Studielink-sleutelbestanden kunnen deze studenten via een koppeling met SIS worden uitgesloten. Deze gegevens zijn echter pas beschikbaar vanaf 2024, waardoor onvoldoende historische gegevens overblijven om het tijdreeksmodel op dezelfde manier toe te passen.

Daarnaast bestond de behoefte om prognoses te maken voor opleidingen en tracks waarvoor weinig of geen historische data beschikbaar waren. Dit vroeg om een flexibelere aanpak dan het [Radboud/CEDA model](https://github.com/cedanl/studentprognose).

Daarom is binnen de FEB een eigen prognosemodel ontwikkeld, waarin verschillende methoden worden gecombineerd om de instroom op verschillende momenten in het aanmeldseizoen te voorspellen. Dit model is inmiddels geïmplementeerd en gekoppeld aan een dashboard. Voor een verdere beschrijving van de meest recente implementatie wordt verwezen naar de [masterscriptie van Roel Lust](doc/Roel_Thesis.pdf).

>[!IMPORTANT]
> De code in deze repository bevat niet het model dat binnen de FEB is ontwikkeld. Dit model is eigendom van de FEB en kan daarom niet openbaar worden gedeeld (helaas). Deze repository bevat uitsluitend het WIM-framework

<figure>
  <img src="doc/FEB_Dashboard_RoelLust.png" alt="WIM Framework" width="700">
  <figcaption><em>Impressie FEB Dashboard uit de master scriptie van Roel Lust</em></figcaption>
</figure>



Het Wekelijkse-Instroom-Monitor (WIM)-framework bouwt voort op de technische ervaring die tijdens dit project is opgedaan. Het richt zich op het herbruikbare deel van de ontwikkelde Python-code, zodat ook andere universiteiten en faculteiten hun eigen prognosemodellen kunnen ontwikkelen op basis van een gedeelde technische basis.





## Installatie

Python 3.12:
```bash
pip install --//--
```

> [!WARNING]
> WIP (Het werkt nog niet)

https://github.com/maarten-hoogeboom/Wekelijkse-Instroom-Monitor