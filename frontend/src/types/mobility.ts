export type RoadType = "arterial" | "collector" | "local";
export type TransitMode = "BRTS_BUS" | "CITY_BUS" | "FEEDER_AUTO" | "E_RICKSHAW" | "WALK";
export type ModelVersion = "hgb" | "rf";
export type HourRegime = "early_late" | "midday" | "peak";

export interface TransitStop {
  stop_id: string;
  stop_name: string;
  area_label: string;
  latitude: number;
  longitude: number;
  accessibility_status: "step_free" | "partial" | "standard";
  routes: string[];
  avg_peak_boardings: number;
  is_synthetic: boolean;
}

export interface TransitRoute {
  route_id: string;
  route_name: string;
  corridor_code: string;
  mode: "BRTS_BUS" | "CITY_BUS" | "FEEDER_SHUTTLE";
  operator_label: string;
  road_type: RoadType;
  headway_minutes: number;
  mean_eta_minutes: number;
  mean_speed_kmph: number;
  traffic_index: number;
  stop_ids: string[];
  color: string;
  is_synthetic: boolean;
}

export interface VehicleTelemetry {
  vehicle_id: string;
  trip_id: string;
  route_id: string;
  latitude: number;
  longitude: number;
  speed_kmph: number;
  heading_degrees: number;
  occupancy_pct: number;
  next_stop_id: string;
  eta_minutes: number;
  data_origin: "synthetic";
}

export interface DisruptionAlert {
  disruption_id: string;
  route_id: string;
  disruption_type: "signal_congestion" | "monsoon_slowdown" | "event_diversion" | "road_work";
  severity: "low" | "moderate" | "high";
  start_time: string;
  end_time: string;
  delay_minutes: number;
  area_label: string;
  summary: string;
  data_origin: "synthetic";
}

export interface EtaRequestPayload {
  route_id: string;
  road_type: RoadType;
  day_of_week: number;
  distance_to_next_stop_km: number;
  hour: number;
  is_peak_hour: 0 | 1;
  traffic_index_0_1: number;
  rain_flag: 0 | 1;
  stop_density_per_km: number;
  expected_dwell_minutes: number;
  estimated_signal_delay_minutes: number;
  estimated_vehicle_speed_kmph?: number;
  model_version?: ModelVersion;
}

export interface EtaPrediction {
  predicted_eta_minutes: number;
  experiment_id: string;
  model_id: string;
  feature_count: number;
  is_telemetry_assisted: boolean;
  is_synthetic_prototype: boolean;
  unseen_categories: Record<string, string[]>;
  warnings: string[];
  provenance: Record<string, string | number | boolean>;
  interval_80_lower: number | null;
  interval_80_upper: number | null;
  calibration_source: string | null;
}

export interface DemandRequestPayload {
  stop_id: string;
  area_label: string;
  day_of_week: number;
  hour: number;
  is_weekend: 0 | 1;
  is_peak_hour: 0 | 1;
  rain_flag: 0 | 1;
  special_event_flag: 0 | 1;
  temperature_c: number;
  scheduled_bus_frequency_per_hour: number;
  model_version?: ModelVersion;
}

export interface DemandPrediction {
  predicted_boardings_per_hour: number;
  rounded_boardings_per_hour: number;
  hour_regime: HourRegime;
  experiment_id: string;
  model_id: string;
  feature_count: number;
  is_synthetic_prototype: boolean;
  unseen_categories: Record<string, string[]>;
  warnings: string[];
  provenance: Record<string, string | number | boolean>;
  interval_80_lower: number | null;
  interval_80_upper: number | null;
  calibration_source: string | null;
}

export interface ItineraryLeg {
  leg_id: string;
  mode: TransitMode;
  route_id?: string;
  route_name?: string;
  from_stop: TransitStop;
  to_stop: TransitStop;
  distance_km: number;
  duration_minutes: number;
  eta_interval?: [number, number];
  fare_inr: number;
  instruction: string;
  coordinates: [number, number][];
}

export interface MultimodalItinerary {
  itinerary_id: string;
  label: string;
  badge: string;
  total_duration_minutes: number;
  duration_interval_80: [number, number];
  total_distance_km: number;
  total_fare_inr: number;
  transfers: number;
  confidence_pct: number;
  co2_saved_grams: number;
  legs: ItineraryLeg[];
}

export interface JourneyPlanRequest {
  origin_stop_id: string;
  destination_stop_id: string;
  hour: number;
  rain_flag: 0 | 1;
  preference: "fastest" | "balanced" | "lowest_fare";
}

export interface ModelBenchmarkMetric {
  task: "ETA_EXP_A" | "ETA_EXP_B" | "DEMAND";
  phase: string;
  model_name: string;
  features: number;
  mae: number;
  rmse: number;
  r2: number;
  p95_abs_err: number;
  latency_ms?: string;
  bundle_size?: string;
  role: "Primary" | "Fallback" | "Active" | "Baseline" | "Benchmark";
}

export interface HourlyDemandPoint {
  hour: number;
  label: string;
  regime: HourRegime;
  mean_boardings: number;
  p95_peak: number;
}
