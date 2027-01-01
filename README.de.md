# Absatzprognose & Bestandsplanung

[![Forecast checks](https://github.com/Banamert/demand-planning/actions/workflows/ci.yml/badge.svg)](https://github.com/Banamert/demand-planning/actions/workflows/ci.yml)

[English](README.md) | [Live-Simulator](https://banamert.github.io/demand-planning/?lang=de) | [CSV-Bestellplan](demo/replenishment.csv)

**Python · scikit-learn · Zeitreihenvalidierung · Bestandsmanagement · GitHub Actions**

Reproduzierbares Lern- und Portfolio-Projekt zur Prognose des täglichen Bedarfs und Ableitung von Bestellmengen. Die 8.760 Tagesbeobachtungen für zwölf Produkte sind **synthetisch** und bilden keinen echten Handel oder berufliche Erfahrung ab.

## Modellergebnis

Drei rollierende 28-Tage-Validierungsfenster zur Modellauswahl; der separate Testzeitraum 4.–31.12.2026 bleibt dafür unberührt.

| Modell | WAPE Validierung | WAPE Test | MAE Test |
|---|---:|---:|---:|
| Saisonale Naivprognose (Vorwoche) | 17,77 % | 17,33 % | 8,75 Stück/Tag |
| Ridge-Regression | 10,39 % | 10,19 % | 5,15 Stück/Tag |

Die relative Fehlerreduktion beträgt im simulierten Test 41,2 %. Die aggregierte Prognoseabweichung (Bias) liegt bei +0,51 %. Das ist kein Nachweis realer Kosteneinsparung oder garantierter Genauigkeit.

## Umsetzung

- Kalendermerkmale: Trend, Jahreszyklus, Wochentage und vorab bekannte Aktionen.
- Zeitbasierte Auswertung: Training ausschließlich vor dem jeweiligen Prognosestichtag. WAPE = Summe absoluter Fehler / Summe des tatsächlichen Bedarfs. MAE = mittlerer absoluter Stückfehler.
- Prognosemodell auf allen historischen Daten nachtrainieren; Prognose für 1.–28.01.2027.
- Wöchentliche Bestandsprüfung. Bestandsposition = Lagerbestand + offene Bestellungen − Rückstände. Meldebestand deckt Lieferzeit; Zielbestand deckt Lieferzeit plus sieben Tage inklusive Sicherheitsbestand. Bestellmenge wird auf ganze Verpackungseinheiten aufgerundet.
- Standardplan: Bei sieben der zwölf Produkte wird unter den simulierten Annahmen eine Bestellung empfohlen. Für fünf keine.
- Interaktives Dashboard: Lieferzeit, Servicegrad und Bestandsposition verändern, Kennzahlen vergleichen und Szenario-CSV exportieren.

## Reproduzieren

Python 3.12 empfohlen.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python forecast.py
```

Anschließend `demo/index.html` öffnen. Die 14 automatisierten Tests prüfen Prognosen, zeitliche Datenabgrenzung, Kennzahlen, Bestelllogik und Exporte.

## Grenzen

Konstante Lieferzeiten, bekannte Aktionen, unbeschränkter Bedarf und unabhängige näherungsweise normalverteilte Prognosefehler sind vereinfachende Annahmen. Servicegrad ist eine Zielvorgabe, keine Garantie. Ein Produktivsystem müsste Fehlbestände, Lieferzeitrisiken, Kosten, Mindestbestellmengen, Feiertage und die Güte der Unsicherheitsintervalle berücksichtigen. Vor einer Bewerbung die Modelllogik selbst nachvollziehen und reproduzieren.
