# MOVIQ Data Directory

Structured storage layout for urban mobility datasets supporting the **MOVIQ** platform (pilot city: **Bhopal, Madhya Pradesh, India**).

## Directory Layout

- `raw/synthetic/`: Controlled synthetic datasets generated strictly for isolated pipeline testing and validation. Kept strictly separated from real datasets.
- `raw/real/`: Verified real-world transit, geospatial, and mobility datasets (e.g., GTFS feeds, OpenStreetMap extracts, official schedules).
- `processed/`: Cleaned, normalized, and feature-engineered datasets produced by ingestion and preprocessing scripts.
- `external/`: Reference boundary layers, road network geometries, and third-party contextual datasets.

## Data Governance Rules

1. **No Raw Datasets in Git:** All dataset files inside `raw/`, `processed/`, and `external/` are ignored by `.gitignore`. Only directory structure placeholders (`.gitkeep`) and documentation are version-controlled.
2. **Strict Separation of Synthetic vs. Real Data:** Synthetic test data must never be mixed with verified real-world datasets in `raw/real/`.
3. **No Fabricated Pilot Data:** Do not commit or store unverified or fabricated Bhopal transit records.
