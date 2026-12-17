"use client";

import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Gauge } from "lucide-react";
import { BHOPAL_ROUTES } from "@/services/bhopalData";
import { predictEta } from "@/services/mobilityService";
import type { EtaPrediction, ModelVersion, RoadType } from "@/types/mobility";

export function EtaPredictorLab() {
  const [mode, setMode] = useState<"pre_trip" | "telemetry">("pre_trip");
  const [modelVersion, setModelVersion] = useState<ModelVersion>("hgb");
  const [routeId, setRouteId] = useState("R01");
  const [roadType, setRoadType] = useState<RoadType>("arterial");
  const [distanceKm, setDistanceKm] = useState(3.4);
  const [hour, setHour] = useState(9);
  const [traffic, setTraffic] = useState(0.72);
  const [rainFlag, setRainFlag] = useState<0 | 1>(0);
  const [speedKmph, setSpeedKmph] = useState(18.5);
  const [result, setResult] = useState<EtaPrediction | null>(null);

  useEffect(() => {
    let active = true;
    const isPeak: 0 | 1 = (hour >= 7 && hour <= 10) || (hour >= 16 && hour <= 19) ? 1 : 0;

    predictEta({
      route_id: routeId,
      road_type: roadType,
      day_of_week: 2,
      distance_to_next_stop_km: distanceKm,
      hour,
      is_peak_hour: isPeak,
      traffic_index_0_1: traffic,
      rain_flag: rainFlag,
      stop_density_per_km: 2.4,
      expected_dwell_minutes: 0.65,
      estimated_signal_delay_minutes: isPeak ? 1.2 : 0.7,
      ...(mode === "telemetry" ? { estimated_vehicle_speed_kmph: speedKmph } : {}),
      model_version: modelVersion,
    }).then((res) => {
      if (active) setResult(res.data);
    });

    return () => {
      active = false;
    };
  }, [mode, modelVersion, routeId, roadType, distanceKm, hour, traffic, rainFlag, speedKmph]);

  return (
    <div className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8 shadow-editorial">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-espresso/12">
        <div>
          <span className="font-mono text-[10px] tracking-[0.2em] text-terracotta uppercase">
            Experiment A vs Experiment B Isolation
          </span>
          <h3 className="font-display text-2xl font-bold tracking-editorial text-espresso">
            Interactive ETA Conformal Simulator
          </h3>
        </div>

        <div className="inline-flex rounded-full border border-espresso/15 bg-ivory p-1">
          <button
            type="button"
            onClick={() => setMode("pre_trip")}
            className={`rounded-full px-4 py-1.5 text-xs font-medium transition-colors ${
              mode === "pre_trip" ? "bg-espresso text-ivory" : "text-espresso/70"
            }`}
          >
            Exp A · Strict Pre-trip
          </button>
          <button
            type="button"
            onClick={() => setMode("telemetry")}
            className={`rounded-full px-4 py-1.5 text-xs font-medium transition-colors ${
              mode === "telemetry" ? "bg-espresso text-ivory" : "text-espresso/70"
            }`}
          >
            Exp B · Telemetry RF
          </button>
        </div>
      </div>

      <div className="mt-6 grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Controls */}
        <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Corridor
            </span>
            <select
              value={routeId}
              onChange={(e) => setRouteId(e.target.value)}
              className="w-full rounded-2xl border border-espresso/15 bg-ivory/70 px-4 py-2.5 text-sm font-medium text-espresso"
            >
              {BHOPAL_ROUTES.map((r) => (
                <option key={r.route_id} value={r.route_id}>
                  {r.route_id} · {r.route_name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Road Class
            </span>
            <select
              value={roadType}
              onChange={(e) => setRoadType(e.target.value as RoadType)}
              className="w-full rounded-2xl border border-espresso/15 bg-ivory/70 px-4 py-2.5 text-sm font-medium text-espresso"
            >
              <option value="arterial">Arterial (±2.46m HGB band)</option>
              <option value="collector">Collector (±3.48m HGB band)</option>
              <option value="local">Local (±6.17m HGB band)</option>
            </select>
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Segment Distance ({distanceKm.toFixed(1)} km)
            </span>
            <input
              type="range"
              min={0.5}
              max={8.0}
              step={0.1}
              value={distanceKm}
              onChange={(e) => setDistanceKm(Number(e.target.value))}
              className="w-full accent-espresso mt-2"
            />
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Traffic Index ({traffic.toFixed(2)})
            </span>
            <input
              type="range"
              min={0.05}
              max={1.0}
              step={0.01}
              value={traffic}
              onChange={(e) => setTraffic(Number(e.target.value))}
              className="w-full accent-espresso mt-2"
            />
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Hour of Day ({String(hour).padStart(2, "0")}:00)
            </span>
            <input
              type="range"
              min={5}
              max={22}
              value={hour}
              onChange={(e) => setHour(Number(e.target.value))}
              className="w-full accent-espresso mt-2"
            />
          </label>

          {mode === "telemetry" ? (
            <label className="block space-y-1.5">
              <span className="font-mono text-[10px] tracking-[0.16em] text-terracotta uppercase">
                Live Vehicle Speed ({speedKmph.toFixed(1)} km/h)
              </span>
              <input
                type="range"
                min={6}
                max={34}
                step={0.5}
                value={speedKmph}
                onChange={(e) => setSpeedKmph(Number(e.target.value))}
                className="w-full accent-terracotta mt-2"
              />
            </label>
          ) : (
            <div className="flex items-end gap-2">
              <button
                type="button"
                onClick={() => setModelVersion((v) => (v === "hgb" ? "rf" : "hgb"))}
                className="flex-1 rounded-2xl border border-espresso/15 bg-ivory px-4 py-2.5 text-xs font-medium text-espresso hover:bg-ivory-200"
              >
                Model: {modelVersion === "hgb" ? "HGB Primary" : "RF Fallback"}
              </button>
              <button
                type="button"
                onClick={() => setRainFlag((v) => (v === 1 ? 0 : 1))}
                className={`rounded-2xl border px-4 py-2.5 text-xs font-medium ${
                  rainFlag
                    ? "border-slateTeal bg-slateTeal text-ivory"
                    : "border-espresso/15 bg-ivory text-espresso"
                }`}
              >
                {rainFlag ? "Rain ON" : "Dry"}
              </button>
            </div>
          )}
        </div>

        {/* Output Panel */}
        <div className="lg:col-span-5 rounded-[1.75rem] bg-espresso text-ivory p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] tracking-[0.18em] text-ivory/60 uppercase">
              {result?.experiment_id ?? "exp_a_strict_pre_trip"}
            </span>
            <Gauge className="h-4 w-4 text-terracotta-light" />
          </div>

          <div className="my-6">
            <div className="font-mono text-[10px] tracking-[0.16em] text-ivory/60 uppercase">
              Predicted Segment Arrival
            </div>
            <div className="mt-1 font-display text-5xl font-bold tracking-monumental">
              {result?.predicted_eta_minutes ?? "—"}
              <span className="text-lg font-normal text-ivory/75 ml-1.5">min</span>
            </div>

            {result?.interval_80_lower !== null && result?.interval_80_upper !== null ? (
              <div className="mt-3 inline-flex items-center gap-2 rounded-full border border-ivory/20 bg-ivory/10 px-3.5 py-1 font-mono text-xs text-ivory">
                <CheckCircle2 className="h-3.5 w-3.5 text-terracotta-light" />
                <span>
                  80% Conformal: {result?.interval_80_lower} – {result?.interval_80_upper} min
                </span>
              </div>
            ) : (
              <div className="mt-3 inline-flex items-center gap-2 rounded-full border border-ivory/15 px-3.5 py-1 font-mono text-[11px] text-ivory/65">
                <AlertCircle className="h-3.5 w-3.5" />
                <span>Conformal interval available in HGB Pre-trip</span>
              </div>
            )}
          </div>

          <div className="border-t border-ivory/15 pt-4 font-mono text-[11px] text-ivory/70 space-y-1">
            <div>Bundle: {result?.model_id}</div>
            <div>Transformed features: {result?.feature_count}</div>
            <div>
              Speed leakage guard:{" "}
              {mode === "pre_trip" ? "Strictly excluded" : "Live telemetry active"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
