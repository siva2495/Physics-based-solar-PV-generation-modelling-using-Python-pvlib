# PVlib generation model

This project estimates hourly, monthly, and annual PV plant generation using
PVlib and a typical meteorological year (TMY) retrieved from the PVGIS API.

## Project layout

- `config/plant.yaml` - site, system, loss, weather, and output settings
- `src/pv_generation.py` - weather retrieval, PVlib simulation, and exports
- `output/` - generated hourly/monthly CSVs and annual JSON summary

## Run

Python 3.10 or later is recommended. Install dependencies and run from the
project directory:

```powershell
python -m pip install -r requirements.txt
python src\pv_generation.py
```

The simulation makes an HTTPS request to PVGIS, so network access is required.
PVlib generation uses PVGIS TMY weather, PVlib's infinite-sheds bifacial
irradiance model, the PVsyst cell-temperature model, PVWatts DC, and PVWatts
inverter conversion. The output timestamps use the configured plant timezone.

Override the configuration or output directory as needed:

```powershell
python src\pv_generation.py --config config\plant.yaml --output-dir output
```

The output directory contains:

- `hourly_generation.csv` - weather, irradiance, temperatures, DC/AC power,
  interval duration, and energy for every TMY interval
- `monthly_generation.csv` - energy totals for calendar months 1 through 12
- `annual_summary.json` - model version, plant details, interval count, and
  total generation in MWh and GWh

Loss factors and system ratings are configured in `config/plant.yaml`. These
are modeling assumptions and should be updated with verified plant data before
using results for operational or financial decisions.
