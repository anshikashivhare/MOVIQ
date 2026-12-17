"use client";

import { useEffect, useState } from "react";
import { Calendar, CloudRain, Sparkles } from "lucide-react";
import { BHOPAL_STOPS, HOURLY_DEMAND_CURVE } from "@/services/bhopalData";
import { predictDemand } from "@/services/mobilityService";
import type { DemandPrediction } from "@/types/mobility";

export function DemandForecastChart() {
  const [stopId, setStopId] = useState("ST017");
  const [selectedHour, setSelectedHour] = useState(8);
  const [isWeekend, setIsWeekend] = useState<0 | 1>(0);
  const [rainFlag, setRainFlag] = useState<0 | 1>(0);
  const [specialEvent, setSpecialEvent] = useState<0 | 1>(0);
  const [prediction, setPrediction] = useState<DemandPrediction | null>(null);

  const selectedStop = BHOPAL_STOPS.find((s) => s.stop_id === stopId) ?? BHOPAL_STOPS[0];

  useEffect(() => {
    let active = true;
    const isPeak: 0 | 1 =
      (selectedHour >= 7 && selectedHour <= 10) || (selectedHour >= 16 && selectedHour <= 19)
        ? 1
        : 0;

    predictDemand({
      stop_id: selectedStop.stop_id,
      area_label: selectedStop.area_label,
      day_of_week: isWeekend ? 6 : 1,
      hour: selectedHour,
      is_weekend: isWeekend,
      is_peak_hour: isPeak,
      rain_flag: rainFlag,
      special_event_flag: specialEvent,
      temperature_c: rainFlag ? 22.0 : 26.5,
      scheduled_bus_frequency_per_hour: isPeak ? 5 : 3,
      model_version: "hgb",
    }).then((res) => {
      if (active) setPrediction(res.data);
    });

    return () => {
      active = false;
    };
  }, [selectedStop, selectedHour, isWeekend, rainFlag, specialEvent]);

  const stopScale = selectedStop.avg_peak_boardings / 39.0;
  const maxVal = Math.max(
    80,
    ...HOURLY_DEMAND_CURVE.map(
      (pt) =>
        pt.mean_boardings *
        stopScale *
        (isWeekend ? 0.69 : 1) *
        (rainFlag ? 1.12 : 1) *
        (specialEvent ? 1.92 : 1)
    )
  );

  return (
    <div className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8 shadow-editorial">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-6 border-b border-espresso/12">
        <div>
          <span className="font-mono text-[10px] tracking-[0.2em] text-terracotta uppercase">
            Demand HGB · 13 Native-Ordinal Features
          </span>
          <h3 className="font-display text-2xl font-bold tracking-editorial text-espresso">
            Hourly Boarding Forecast (05:00 — 22:00)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={stopId}
            onChange={(e) => setStopId(e.target.value)}
            className="rounded-full border border-espresso/15 bg-ivory px-4 py-2 text-xs font-medium text-espresso focus:outline-none"
          >
            {BHOPAL_STOPS.map((st) => (
              <option key={st.stop_id} value={st.stop_id}>
                {st.stop_id} · {st.stop_name}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setIsWeekend((v) => (v === 1 ? 0 : 1))}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors ${
              isWeekend
                ? "border-espresso bg-espresso text-ivory"
                : "border-espresso/15 bg-ivory text-espresso/75"
            }`}
          >
            <Calendar className="h-3.5 w-3.5" />
            <span>{isWeekend ? "Weekend" : "Weekday"}</span>
          </button>

          <button
            type="button"
            onClick={() => setRainFlag((v) => (v === 1 ? 0 : 1))}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors ${
              rainFlag
                ? "border-slateTeal bg-slateTeal text-ivory"
                : "border-espresso/15 bg-ivory text-espresso/75"
            }`}
          >
            <CloudRain className="h-3.5 w-3.5" />
            <span>Rain</span>
          </button>

          <button
            type="button"
            onClick={() => setSpecialEvent((v) => (v === 1 ? 0 : 1))}
            className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors ${
              specialEvent
                ? "border-terracotta bg-terracotta text-ivory"
                : "border-espresso/15 bg-ivory text-espresso/75"
            }`}
          >
            <Sparkles className="h-3.5 w-3.5" />
            <span>Special Event</span>
          </button>
        </div>
      </div>

      {/* Interactive Bar Curve */}
      <div className="mt-8">
        <div className="flex h-56 items-end gap-1.5 sm:gap-2.5 border-b border-espresso/15 pb-3">
          {HOURLY_DEMAND_CURVE.map((pt) => {
            const val =
              pt.mean_boardings *
              stopScale *
              (isWeekend ? 0.69 : 1) *
              (rainFlag ? 1.12 : 1) *
              (specialEvent ? 1.92 : 1);
            const heightPct = Math.max(8, Math.min(100, (val / maxVal) * 100));
            const isSelected = pt.hour === selectedHour;
            const isPeak = pt.regime === "peak";

            return (
              <button
                key={pt.hour}
                type="button"
                onClick={() => setSelectedHour(pt.hour)}
                className="group relative flex-1 h-full flex flex-col justify-end items-center focus:outline-none"
                title={`${pt.label} · ~${Math.round(val)} boardings/hr`}
              >
                <div
                  style={{ height: `${heightPct}%` }}
                  className={`w-full rounded-t-xl transition-all duration-300 ease-flight ${
                    isSelected
                      ? "bg-espresso"
                      : isPeak
                      ? "bg-terracotta/75 group-hover:bg-terracotta"
                      : "bg-espresso/20 group-hover:bg-espresso/45"
                  }`}
                />
              </button>
            );
          })}
        </div>
        <div className="mt-2 flex justify-between font-mono text-[10px] text-espresso/55">
          {HOURLY_DEMAND_CURVE.filter((_, i) => i % 2 === 0).map((pt) => (
            <span key={pt.hour}>{pt.label}</span>
          ))}
        </div>
      </div>

      {/* Selected Hour Conformal Readout */}
      {prediction && (
        <div className="mt-7 grid grid-cols-1 gap-4 rounded-2xl bg-ivory p-5 border border-espresso/10 sm:grid-cols-3">
          <div>
            <div className="font-mono text-[10px] tracking-[0.16em] text-espresso/55 uppercase">
              Selected Window · {String(selectedHour).padStart(2, "0")}:00
            </div>
            <div className="mt-1 font-display text-2xl font-bold text-espresso">
              {prediction.rounded_boardings_per_hour} boardings/hr
            </div>
            <div className="font-mono text-[11px] text-espresso/60 capitalize">
              Regime: {prediction.hour_regime.replace("_", " / ")}
            </div>
          </div>

          <div>
            <div className="font-mono text-[10px] tracking-[0.16em] text-espresso/55 uppercase">
              80% Conformal Interval
            </div>
            <div className="mt-1 font-mono text-xl font-semibold text-terracotta">
              {prediction.interval_80_lower} — {prediction.interval_80_upper}
            </div>
            <div className="font-mono text-[11px] text-espresso/60">
              OOF GroupKFold calibration
            </div>
          </div>

          <div>
            <div className="font-mono text-[10px] tracking-[0.16em] text-espresso/55 uppercase">
              Active Model Bundle
            </div>
            <div className="mt-1 font-mono text-sm font-semibold text-espresso">
              {prediction.model_id} ({prediction.feature_count} cols)
            </div>
            <div className="font-mono text-[11px] text-espresso/60">
              {selectedStop.area_label.replace(/_/g, " ")}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
