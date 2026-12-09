# AgriXAI–RiceFallow: Synthetic non-multispectral modality prototype

This package contains 60 linked synthetic field records corresponding to RGB0001–RGB0060.

## Included modalities
- Soil: pH, organic carbon, available N/P/K, volumetric moisture, electrical conductivity, texture.
- Weather: 7-day and 30-day rainfall summaries, temperature, relative humidity, wind speed.
- Geography: synthetic coordinates, elevation, slope, topographic wetness index, terrain and drainage class.
- Crop history: current rice stage association, previous rabi land use, sequence, fallow interval, residue management, establishment method.
- Text: synthetic field notes integrating the paired RGB description with the other simulated records.

## Files
- `soil_observations.csv`
- `weather_observations.csv`
- `geography_observations.csv`
- `crop_history.csv`
- `text_observations.csv`
- `field_manifest.csv` (maps FIELD IDs to RGB filenames and original RGB captions)
- `field_master.csv` (wide merged table for convenience)

Each modality table contains an `observation_description` field (or `text_observation_description` in the text table) that explains the record in natural language.

## Important scientific limitations
All non-RGB values, coordinates, histories and field notes in this package are synthetic prototype data. They are not measured sensor readings, surveyed coordinates, farmer histories, or verified agronomic records. They were generated to be internally plausible and broadly consistent with the corresponding RGB caption themes. Visible water does not prove rainfall caused waterlogging; RGB colour does not diagnose nutrient deficiency or disease. Use this package for pipeline development, schema testing, missing-modality handling and prototype demonstrations—not for scientific performance claims or agronomic recommendations.

The weather table contains one seven-day summary per field, not daily time-series measurements. Geography coordinates are simulated placeholders.
