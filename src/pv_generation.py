"""PV generation simulation using PVlib and PVGIS typical meteorological year data."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pvlib
import yaml
from pvlib.bifacial.infinite_sheds import get_irradiance

LOGGER = logging.getLogger("pv_generation")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the YAML plant configuration."""
    with path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {path}")
    for section in ("site", "system", "weather", "output"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Configuration section '{section}' is required")

    site = config["site"]
    system = config["system"]
    for key in ("latitude", "longitude", "altitude_m", "timezone"):
        if key not in site:
            raise ValueError(f"Missing site configuration: {key}")
    for key in (
        "dc_capacity_mw",
        "ac_capacity_mw",
        "tilt_deg",
        "azimuth_deg",
        "albedo",
        "bifaciality",
        "ground_coverage_ratio",
        "row_pitch_m",
        "mounting_height_m",
        "rear_shading_loss",
        "rear_mismatch_loss",
        "module_temperature_coefficient_per_c",
        "module_efficiency",
        "temperature_u_c",
        "temperature_u_v",
        "inverter_efficiency",
        "soiling_loss",
        "lid_loss",
        "module_mismatch_loss",
        "string_mismatch_loss",
        "dc_wiring_loss",
        "ac_wiring_loss",
        "availability_loss",
    ):
        if key not in system:
            raise ValueError(f"Missing system configuration: {key}")

    latitude = _finite_number(site["latitude"], "site.latitude")
    longitude = _finite_number(site["longitude"], "site.longitude")
    _finite_number(site["altitude_m"], "site.altitude_m")
    if not isinstance(site["timezone"], str) or not site["timezone"]:
        raise ValueError("site.timezone must be a non-empty timezone name")
    if not -90 <= latitude <= 90:
        raise ValueError("site.latitude must be between -90 and 90")
    if not -180 <= longitude <= 180:
        raise ValueError("site.longitude must be between -180 and 180")

    for key in (
        "dc_capacity_mw",
        "ac_capacity_mw",
        "row_pitch_m",
        "mounting_height_m",
    ):
        if _finite_number(system[key], f"system.{key}") <= 0:
            raise ValueError(f"system.{key} must be greater than zero")

    for key in ("albedo", "bifaciality"):
        if not 0 <= _finite_number(system[key], f"system.{key}") <= 1:
            raise ValueError(f"system.{key} must be between 0 and 1")
    for key in ("module_efficiency", "inverter_efficiency"):
        if not 0 < _finite_number(system[key], f"system.{key}") <= 1:
            raise ValueError(f"system.{key} must be greater than 0 and at most 1")

    for key in (
        "rear_shading_loss",
        "rear_mismatch_loss",
        "soiling_loss",
        "lid_loss",
        "module_mismatch_loss",
        "string_mismatch_loss",
        "dc_wiring_loss",
        "ac_wiring_loss",
        "availability_loss",
    ):
        if not 0 <= _finite_number(system[key], f"system.{key}") < 1:
            raise ValueError(f"system.{key} must be at least 0 and less than 1")

    if not 0 < _finite_number(
        system["ground_coverage_ratio"], "system.ground_coverage_ratio"
    ) <= 1:
        raise ValueError("system.ground_coverage_ratio must be greater than 0 and at most 1")
    if not 0 <= _finite_number(system["tilt_deg"], "system.tilt_deg") <= 180:
        raise ValueError("system.tilt_deg must be between 0 and 180")
    if not 0 <= _finite_number(system["azimuth_deg"], "system.azimuth_deg") <= 360:
        raise ValueError("system.azimuth_deg must be between 0 and 360")
    if _finite_number(system["module_temperature_coefficient_per_c"],
                      "system.module_temperature_coefficient_per_c") > 0:
        raise ValueError("system.module_temperature_coefficient_per_c must be non-positive")
    if int(config["weather"].get("timeout_seconds", 0)) <= 0:
        raise ValueError("weather.timeout_seconds must be greater than zero")
    if config["weather"].get("source") != "pvgis_tmy":
        raise ValueError("Only weather.source 'pvgis_tmy' is supported")
    return config


def _finite_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def get_weather(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch PVGIS TMY weather and normalize its timestamps to plant local time."""
    LOGGER.info("Fetching PVGIS TMY weather data")
    weather, metadata = pvlib.iotools.get_pvgis_tmy(
        latitude=config["site"]["latitude"],
        longitude=config["site"]["longitude"],
        map_variables=True,
        usehorizon=config["weather"].get("use_horizon", True),
        timeout=int(config["weather"]["timeout_seconds"]),
    )
    required = ("ghi", "dni", "dhi", "temp_air", "wind_speed")
    missing = [column for column in required if column not in weather.columns]
    if missing:
        raise ValueError(f"PVGIS weather response is missing columns: {', '.join(missing)}")
    weather = weather.loc[:, required].copy()
    for column in required:
        weather[column] = pd.to_numeric(weather[column], errors="raise").astype(float)

    if weather.index.tz is None:
        weather.index = weather.index.tz_localize("UTC")
    weather.index = weather.index.tz_convert(config["site"]["timezone"])
    if weather.empty or weather.index.has_duplicates or not weather.index.is_monotonic_increasing:
        raise ValueError("PVGIS returned empty, duplicated, or unordered timestamps")
    if not weather.loc[:, required].apply(
        lambda column: column.map(math.isfinite)
    ).all().all():
        raise ValueError("PVGIS weather response contains missing or non-finite measurements")
    return weather, metadata


def simulate(weather: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Calculate hourly bifacial DC/AC generation from PVGIS weather."""
    site_config = config["site"]
    system = config["system"]
    site = pvlib.location.Location(
        latitude=site_config["latitude"],
        longitude=site_config["longitude"],
        tz=site_config["timezone"],
        altitude=site_config["altitude_m"],
    )

    result = weather.copy()
    solar_position = site.get_solarposition(result.index)
    dni_extra = pvlib.irradiance.get_extra_radiation(result.index)
    bifacial_poa = get_irradiance(
        surface_tilt=system["tilt_deg"],
        surface_azimuth=system["azimuth_deg"],
        solar_zenith=solar_position["apparent_zenith"],
        solar_azimuth=solar_position["azimuth"],
        gcr=system["ground_coverage_ratio"],
        height=system["mounting_height_m"],
        pitch=system["row_pitch_m"],
        ghi=result["ghi"],
        dni=result["dni"],
        dhi=result["dhi"],
        albedo=system["albedo"],
        model="haydavies",
        dni_extra=dni_extra,
    )

    result["solar_zenith"] = solar_position["apparent_zenith"]
    result["solar_azimuth"] = solar_position["azimuth"]
    result["poa_front"] = bifacial_poa["poa_front"].clip(lower=0)
    result["poa_back"] = bifacial_poa["poa_back"].clip(lower=0)
    result["effective_poa"] = (
        result["poa_front"]
        + result["poa_back"]
        * system["bifaciality"]
        * (1 - system["rear_shading_loss"])
        * (1 - system["rear_mismatch_loss"])
    ).clip(lower=0)

    result["cell_temperature_c"] = pvlib.temperature.pvsyst_cell(
        poa_global=result["effective_poa"],
        temp_air=result["temp_air"],
        wind_speed=result["wind_speed"],
        u_c=system["temperature_u_c"],
        u_v=system["temperature_u_v"],
        module_efficiency=system["module_efficiency"],
    )
    result["effective_irradiance"] = result["effective_poa"] * (1 - system["soiling_loss"])
    dc_gross_w = pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=result["effective_irradiance"],
        temp_cell=result["cell_temperature_c"],
        pdc0=system["dc_capacity_mw"] * 1_000_000,
        gamma_pdc=system["module_temperature_coefficient_per_c"],
    ).clip(lower=0)
    dc_factor = (
        (1 - system["lid_loss"])
        * (1 - system["module_mismatch_loss"])
        * (1 - system["string_mismatch_loss"])
        * (1 - system["dc_wiring_loss"])
    )
    result["dc_power_w"] = dc_gross_w * dc_factor
    inverter_dc_limit_w = (
        system["ac_capacity_mw"] * 1_000_000 / system["inverter_efficiency"]
    )
    ac_gross_w = pvlib.inverter.pvwatts(
        pdc=result["dc_power_w"],
        pdc0=inverter_dc_limit_w,
        eta_inv_nom=system["inverter_efficiency"],
    ).clip(lower=0)
    result["ac_power_w"] = (
        ac_gross_w
        * (1 - system["ac_wiring_loss"])
        * (1 - system["availability_loss"])
    )
    result["dc_power_mw"] = result["dc_power_w"] / 1_000_000
    result["ac_power_mw"] = result["ac_power_w"] / 1_000_000

    step_hours = (
        result.index.to_series().diff().dt.total_seconds().div(3600)
    )
    step_hours.iloc[0] = 1.0
    if not step_hours.map(lambda interval: math.isfinite(interval) and abs(interval - 1) < 1e-6).all():
        raise ValueError("PVGIS TMY timestamps must be continuous hourly intervals")
    result["interval_hours"] = step_hours.to_numpy()
    result["energy_mwh"] = result["ac_power_mw"] * result["interval_hours"]

    generated_columns = [
        "solar_zenith",
        "solar_azimuth",
        "poa_front",
        "poa_back",
        "effective_poa",
        "cell_temperature_c",
        "effective_irradiance",
        "dc_power_w",
        "dc_power_mw",
        "ac_power_w",
        "ac_power_mw",
        "interval_hours",
        "energy_mwh",
    ]
    if not result[generated_columns].apply(lambda column: column.map(math.isfinite)).all().all():
        raise ValueError("PVlib produced missing or non-finite simulation results")
    return result


def write_outputs(
    results: pd.DataFrame, config: dict[str, Any], output_dir: Path
) -> None:
    """Write hourly and monthly CSVs plus an annual JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hourly = results.copy()
    hourly.index.name = "time_local"
    hourly.to_csv(output_dir / "hourly_generation.csv", index=True)

    monthly = (
        results.groupby(results.index.month)["energy_mwh"]
        .sum()
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("month")
        .reset_index()
    )
    monthly.to_csv(output_dir / "monthly_generation.csv", index=False)

    annual_energy = float(results["energy_mwh"].sum())
    summary = {
        "weather_source": config["weather"]["source"],
        "pvlib_version": pvlib.__version__,
        "site": config["site"],
        "dc_capacity_mw": config["system"]["dc_capacity_mw"],
        "ac_capacity_mw": config["system"]["ac_capacity_mw"],
        "weather_intervals": int(len(results)),
        "annual_generation_mwh": annual_energy,
        "annual_generation_gwh": annual_energy / 1000,
    }
    with (output_dir / "annual_summary.json").open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, allow_nan=False)
        summary_file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate PV plant generation using PVlib and PVGIS TMY weather."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "plant.yaml",
        help="Plant configuration YAML (default: config/plant.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: output/ or the directory in the config)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config = load_config(args.config)
    weather, _metadata = get_weather(config)
    results = simulate(weather, config)
    output_dir = args.output_dir
    if output_dir is None:
        configured_dir = Path(config["output"].get("directory", "output"))
        output_dir = (
            configured_dir if configured_dir.is_absolute() else PROJECT_ROOT / configured_dir
        )
    write_outputs(results, config, output_dir)
    LOGGER.info(
        "Generated %.3f GWh across %d weather intervals; outputs: %s",
        results["energy_mwh"].sum() / 1000,
        len(results),
        output_dir.resolve(),
    )


if __name__ == "__main__":
    main()
