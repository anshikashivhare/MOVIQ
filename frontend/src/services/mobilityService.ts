import type {
  DemandPrediction,
  DemandRequestPayload,
  DisruptionAlert,
  EtaPrediction,
  EtaRequestPayload,
  HourRegime,
  ItineraryLeg,
  JourneyPlanRequest,
  MultimodalItinerary,
  TransitRoute,
  TransitStop,
  VehicleTelemetry,
} from "@/types/mobility";
import {
  BHOPAL_ROUTES,
  BHOPAL_STOPS,
  DEMAND_CONFORMAL_HALF_WIDTHS,
  ETA_CONFORMAL_HALF_WIDTHS,
  HOURLY_DEMAND_CURVE,
  SIMULATED_VEHICLES,
  SYNTHETIC_DISRUPTIONS,
} from "@/services/bhopalData";
import { getJsonWithFallback, postJsonWithFallback, type ApiCallResult } from "@/services/apiClient";

const EARTH_RADIUS_KM = 6371;

export function haversineKm(a: [number, number], b: [number, number]): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const dLat = toRad(b[0] - a[0]);
  const dLon = toRad(b[1] - a[1]);
  const lat1 = toRad(a[0]);
  const lat2 = toRad(b[0]);
  const h =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.sqrt(h));
}

function getHourRegime(hour: number): HourRegime {
  if ((hour >= 7 && hour <= 10) || (hour >= 16 && hour <= 19)) return "peak";
  if (hour >= 11 && hour <= 15) return "midday";
  return "early_late";
}

export function simulateEtaLocally(req: EtaRequestPayload): EtaPrediction {
  const baseSpeedByRoad: Record<string, number> = {
    arterial: 19.1,
    collector: 15.1,
    local: 10.9,
  };
  const baseSpeed = baseSpeedByRoad[req.road_type] ?? 16.0;
  const effectiveSpeed =
    req.estimated_vehicle_speed_kmph && req.estimated_vehicle_speed_kmph > 0
      ? req.estimated_vehicle_speed_kmph
      : Math.max(
          5.5,
          baseSpeed * (1 - 0.36 * req.traffic_index_0_1) * (req.rain_flag ? 0.86 : 1) * (req.is_peak_hour ? 0.91 : 1)
        );

  const runMinutes = (req.distance_to_next_stop_km / effectiveSpeed) * 60;
  const densityPenalty = req.stop_density_per_km * 0.22;
  const pred = Math.max(
    1.0,
    Number((runMinutes + req.expected_dwell_minutes + req.estimated_signal_delay_minutes + densityPenalty).toFixed(2))
  );

  const isTelemetry = typeof req.estimated_vehicle_speed_kmph === "number" && req.estimated_vehicle_speed_kmph > 0;
  const useHgb = !isTelemetry && (req.model_version ?? "hgb") === "hgb";
  const halfWidth = useHgb ? (ETA_CONFORMAL_HALF_WIDTHS[req.road_type] ?? ETA_CONFORMAL_HALF_WIDTHS.global_fallback) : null;

  return {
    predicted_eta_minutes: pred,
    experiment_id: isTelemetry ? "exp_b_telemetry_assisted" : "exp_a_strict_pre_trip",
    model_id: isTelemetry
      ? "eta_telemetry_assisted_rf"
      : useHgb
      ? "eta_pre_trip_hgb"
      : "eta_pre_trip_rf",
    feature_count: isTelemetry ? 27 : useHgb ? 27 : 31,
    is_telemetry_assisted: isTelemetry,
    is_synthetic_prototype: true,
    unseen_categories: {},
    warnings: ["Simulated client-side response grounded in MOVIQ Bhopal synthetic v1.0 priors."],
    provenance: {
      dataset: "MOVIQ_Bhopal_Synthetic_Dataset_v1.0",
      mode: "frontend_simulation",
    },
    interval_80_lower: halfWidth !== null ? Number(Math.max(0, pred - halfWidth).toFixed(2)) : null,
    interval_80_upper: halfWidth !== null ? Number((pred + halfWidth).toFixed(2)) : null,
    calibration_source: halfWidth !== null ? "oof_5fold_conformal_alpha_0.20" : null,
  };
}

export function simulateDemandLocally(req: DemandRequestPayload): DemandPrediction {
  const stop = BHOPAL_STOPS.find((s) => s.stop_id === req.stop_id);
  const baseStopScale = stop ? stop.avg_peak_boardings / 39.0 : 1.0;
  const hourPoint = HOURLY_DEMAND_CURVE.find((h) => h.hour === req.hour) ?? HOURLY_DEMAND_CURVE[4];
  const regime = getHourRegime(req.hour);

  let pred = hourPoint.mean_boardings * baseStopScale;
  if (req.is_weekend === 1) pred *= 0.69;
  if (req.rain_flag === 1) pred *= 1.12;
  if (req.special_event_flag === 1) pred *= 1.92;
  if (req.scheduled_bus_frequency_per_hour > 0) {
    pred *= 0.92 + Math.min(req.scheduled_bus_frequency_per_hour, 8) * 0.025;
  }
  const tempDelta = Math.abs(req.temperature_c - 24) * 0.14;
  pred = Math.max(1, Number((pred - tempDelta).toFixed(2)));

  const useHgb = (req.model_version ?? "hgb") === "hgb";
  const subgroupKey = `${regime}_ev${req.special_event_flag}`;
  const halfWidth = useHgb
    ? (DEMAND_CONFORMAL_HALF_WIDTHS[subgroupKey] ?? DEMAND_CONFORMAL_HALF_WIDTHS.global_fallback)
    : null;

  return {
    predicted_boardings_per_hour: pred,
    rounded_boardings_per_hour: Math.round(pred),
    hour_regime: regime,
    experiment_id: "demand_stop_area",
    model_id: useHgb ? "demand_hgb" : "demand_rf",
    feature_count: useHgb ? 13 : 71,
    is_synthetic_prototype: true,
    unseen_categories: {},
    warnings: ["Simulated client-side forecast calibrated with MOVIQ Bhopal v1.0 conformal quantiles."],
    provenance: {
      dataset: "MOVIQ_Bhopal_Synthetic_Dataset_v1.0",
      mode: "frontend_simulation",
    },
    interval_80_lower: halfWidth !== null ? Number(Math.max(0, pred - halfWidth).toFixed(2)) : null,
    interval_80_upper: halfWidth !== null ? Number((pred + halfWidth).toFixed(2)) : null,
    calibration_source: halfWidth !== null ? "oof_groupkfold_conformal_alpha_0.20" : null,
  };
}

function findStop(stopId: string): TransitStop {
  return BHOPAL_STOPS.find((s) => s.stop_id === stopId) ?? BHOPAL_STOPS[0];
}

function buildRouteCoordinates(route: TransitRoute, fromId: string, toId: string): [number, number][] {
  const fromIdx = route.stop_ids.indexOf(fromId);
  const toIdx = route.stop_ids.indexOf(toId);
  if (fromIdx === -1 || toIdx === -1) {
    const a = findStop(fromId);
    const b = findStop(toId);
    return [
      [a.latitude, a.longitude],
      [b.latitude, b.longitude],
    ];
  }
  const slice =
    fromIdx <= toIdx
      ? route.stop_ids.slice(fromIdx, toIdx + 1)
      : [...route.stop_ids.slice(toIdx, fromIdx + 1)].reverse();
  return slice.map((id) => {
    const st = findStop(id);
    return [st.latitude, st.longitude];
  });
}

export function simulateMultimodalPlan(req: JourneyPlanRequest): MultimodalItinerary[] {
  const origin = findStop(req.origin_stop_id);
  const destination = findStop(req.destination_stop_id);
  if (origin.stop_id === destination.stop_id) return [];

  const isPeak: 0 | 1 = (req.hour >= 7 && req.hour <= 10) || (req.hour >= 16 && req.hour <= 19) ? 1 : 0;
  const directRoute = BHOPAL_ROUTES.find(
    (r) => r.stop_ids.includes(origin.stop_id) && r.stop_ids.includes(destination.stop_id)
  );

  const hubStop = findStop("ST017"); // MP Nagar Zone II central interchange
  const itineraries: MultimodalItinerary[] = [];

  if (directRoute) {
    const dist = Math.max(1.4, Number((haversineKm([origin.latitude, origin.longitude], [destination.latitude, destination.longitude]) * 1.24).toFixed(2)));
    const eta = simulateEtaLocally({
      route_id: directRoute.route_id,
      road_type: directRoute.road_type,
      day_of_week: 2,
      distance_to_next_stop_km: dist,
      hour: req.hour,
      is_peak_hour: isPeak,
      traffic_index_0_1: isPeak ? 0.68 : 0.39,
      rain_flag: req.rain_flag,
      stop_density_per_km: 2.3,
      expected_dwell_minutes: 0.7,
      estimated_signal_delay_minutes: isPeak ? 1.6 : 0.9,
    });
    const waitMin = Math.round(directRoute.headway_minutes / 2);
    const totalMin = Number((eta.predicted_eta_minutes + waitMin).toFixed(1));
    const lower = Number(((eta.interval_80_lower ?? eta.predicted_eta_minutes - 2.5) + waitMin).toFixed(1));
    const upper = Number(((eta.interval_80_upper ?? eta.predicted_eta_minutes + 2.5) + waitMin).toFixed(1));

    itineraries.push({
      itinerary_id: "ITIN-DIRECT",
      label: `${directRoute.corridor_code} Direct Express`,
      badge: "Zero Transfer",
      total_duration_minutes: totalMin,
      duration_interval_80: [lower, upper],
      total_distance_km: dist,
      total_fare_inr: Math.min(35, Math.max(12, Math.round(10 + dist * 2.4))),
      transfers: 0,
      confidence_pct: 81,
      co2_saved_grams: Math.round(dist * 112),
      legs: [
        {
          leg_id: "LEG-1",
          mode: directRoute.mode === "FEEDER_SHUTTLE" ? "FEEDER_AUTO" : directRoute.mode,
          route_id: directRoute.route_id,
          route_name: directRoute.route_name,
          from_stop: origin,
          to_stop: destination,
          distance_km: dist,
          duration_minutes: eta.predicted_eta_minutes,
          eta_interval: [
            eta.interval_80_lower ?? eta.predicted_eta_minutes - 2.4,
            eta.interval_80_upper ?? eta.predicted_eta_minutes + 2.4,
          ],
          fare_inr: Math.min(35, Math.max(12, Math.round(10 + dist * 2.4))),
          instruction: `Board ${directRoute.corridor_code} (${directRoute.operator_label}) toward ${destination.stop_name}.`,
          coordinates: buildRouteCoordinates(directRoute, origin.stop_id, destination.stop_id),
        },
      ],
    });
  }

  // Multimodal 2-leg itinerary via MP Nagar Hub (or Rani Kamalapati)
  const interchange = origin.stop_id === hubStop.stop_id || destination.stop_id === hubStop.stop_id
    ? findStop("ST019")
    : hubStop;

  const leg1Route =
    BHOPAL_ROUTES.find((r) => r.stop_ids.includes(origin.stop_id) && r.stop_ids.includes(interchange.stop_id)) ??
    BHOPAL_ROUTES[0];
  const leg2Route =
    BHOPAL_ROUTES.find((r) => r.stop_ids.includes(interchange.stop_id) && r.stop_ids.includes(destination.stop_id)) ??
    BHOPAL_ROUTES[4];

  const d1 = Math.max(0.9, Number((haversineKm([origin.latitude, origin.longitude], [interchange.latitude, interchange.longitude]) * 1.2).toFixed(2)));
  const d2 = Math.max(0.9, Number((haversineKm([interchange.latitude, interchange.longitude], [destination.latitude, destination.longitude]) * 1.22).toFixed(2)));

  const eta1 = simulateEtaLocally({
    route_id: leg1Route.route_id,
    road_type: leg1Route.road_type,
    day_of_week: 2,
    distance_to_next_stop_km: d1,
    hour: req.hour,
    is_peak_hour: isPeak,
    traffic_index_0_1: isPeak ? 0.65 : 0.37,
    rain_flag: req.rain_flag,
    stop_density_per_km: 2.4,
    expected_dwell_minutes: 0.6,
    estimated_signal_delay_minutes: 1.1,
  });

  const eta2 = simulateEtaLocally({
    route_id: leg2Route.route_id,
    road_type: leg2Route.road_type,
    day_of_week: 2,
    distance_to_next_stop_km: d2,
    hour: req.hour,
    is_peak_hour: isPeak,
    traffic_index_0_1: isPeak ? 0.61 : 0.35,
    rain_flag: req.rain_flag,
    stop_density_per_km: 2.1,
    expected_dwell_minutes: 0.5,
    estimated_signal_delay_minutes: 0.9,
  });

  const walkMin = 3.0;
  const totalMulti = Number((eta1.predicted_eta_minutes + eta2.predicted_eta_minutes + walkMin).toFixed(1));
  const totalDist = Number((d1 + d2 + 0.25).toFixed(2));
  const legs: ItineraryLeg[] = [
    {
      leg_id: "M-LEG-1",
      mode: leg1Route.mode === "FEEDER_SHUTTLE" ? "FEEDER_AUTO" : leg1Route.mode,
      route_id: leg1Route.route_id,
      route_name: leg1Route.route_name,
      from_stop: origin,
      to_stop: interchange,
      distance_km: d1,
      duration_minutes: eta1.predicted_eta_minutes,
      eta_interval: [
        eta1.interval_80_lower ?? eta1.predicted_eta_minutes - 2.4,
        eta1.interval_80_upper ?? eta1.predicted_eta_minutes + 2.4,
      ],
      fare_inr: Math.max(10, Math.round(8 + d1 * 2.2)),
      instruction: `Ride ${leg1Route.corridor_code} from ${origin.stop_name} to ${interchange.stop_name}.`,
      coordinates: buildRouteCoordinates(leg1Route, origin.stop_id, interchange.stop_id),
    },
    {
      leg_id: "M-LEG-2",
      mode: "WALK",
      from_stop: interchange,
      to_stop: interchange,
      distance_km: 0.25,
      duration_minutes: walkMin,
      fare_inr: 0,
      instruction: `Interchange concourse transfer at ${interchange.stop_name} (step-free skywalk).`,
      coordinates: [
        [interchange.latitude, interchange.longitude],
        [interchange.latitude + 0.0006, interchange.longitude + 0.0006],
      ],
    },
    {
      leg_id: "M-LEG-3",
      mode: "E_RICKSHAW",
      route_id: leg2Route.route_id,
      route_name: `${interchange.area_label} — ${destination.area_label} IPT Feeder`,
      from_stop: interchange,
      to_stop: destination,
      distance_km: d2,
      duration_minutes: eta2.predicted_eta_minutes,
      eta_interval: [
        eta2.interval_80_lower ?? eta2.predicted_eta_minutes - 3.2,
        eta2.interval_80_upper ?? eta2.predicted_eta_minutes + 3.2,
      ],
      fare_inr: Math.max(15, Math.round(10 + d2 * 3.1)),
      instruction: `Connect via MOVIQ E-Rickshaw / Feeder directly to ${destination.stop_name}.`,
      coordinates: buildRouteCoordinates(leg2Route, interchange.stop_id, destination.stop_id),
    },
  ];

  itineraries.push({
    itinerary_id: "ITIN-MULTIMODAL",
    label: `BRTS + Smart IPT via ${interchange.stop_name.split(" ")[0]}`,
    badge: "AI Multimodal Optimal",
    total_duration_minutes: totalMulti,
    duration_interval_80: [
      Number(Math.max(4, totalMulti - 3.9).toFixed(1)),
      Number((totalMulti + 4.1).toFixed(1)),
    ],
    total_distance_km: totalDist,
    total_fare_inr: legs.reduce((acc, l) => acc + l.fare_inr, 0),
    transfers: 1,
    confidence_pct: 83,
    co2_saved_grams: Math.round(totalDist * 118),
    legs,
  });

  // Sort according to user preference
  return itineraries.sort((a, b) => {
    if (req.preference === "lowest_fare") return a.total_fare_inr - b.total_fare_inr;
    if (req.preference === "fastest") return a.total_duration_minutes - b.total_duration_minutes;
    return a.transfers - b.transfers || a.total_duration_minutes - b.total_duration_minutes;
  });
}

export async function predictEta(payload: EtaRequestPayload): Promise<ApiCallResult<EtaPrediction>> {
  const endpoint =
    payload.estimated_vehicle_speed_kmph && payload.estimated_vehicle_speed_kmph > 0
      ? "/ml/eta/telemetry"
      : "/ml/eta/pre-trip";
  return postJsonWithFallback(endpoint, payload, simulateEtaLocally);
}

export async function predictDemand(payload: DemandRequestPayload): Promise<ApiCallResult<DemandPrediction>> {
  return postJsonWithFallback("/ml/demand", payload, simulateDemandLocally);
}

export async function planMultimodalTrip(
  payload: JourneyPlanRequest
): Promise<ApiCallResult<MultimodalItinerary[]>> {
  return postJsonWithFallback("/routing/plan", payload, simulateMultimodalPlan);
}

export async function getLiveFleetAndDisruptions(): Promise<
  ApiCallResult<{ vehicles: VehicleTelemetry[]; disruptions: DisruptionAlert[]; routes: TransitRoute[] }>
> {
  return getJsonWithFallback("/transit/live", () => ({
    vehicles: SIMULATED_VEHICLES,
    disruptions: SYNTHETIC_DISRUPTIONS,
    routes: BHOPAL_ROUTES,
  }));
}
