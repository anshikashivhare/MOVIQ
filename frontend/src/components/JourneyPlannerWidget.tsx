"use client";

import { useState } from "react";
import { ArrowRight, CloudRain, IndianRupee, Leaf, Route, Sparkles } from "lucide-react";
import { BHOPAL_STOPS } from "@/services/bhopalData";
import { useJourneyPlanner } from "@/hooks/useMobilityQuery";
import type { JourneyPlanRequest, MultimodalItinerary, TransitMode } from "@/types/mobility";

interface JourneyPlannerWidgetProps {
  onSelectItinerary?: (itinerary: MultimodalItinerary | null) => void;
  compact?: boolean;
}

const MODE_LABELS: Record<TransitMode, string> = {
  BRTS_BUS: "BRTS Corridor",
  CITY_BUS: "City Bus",
  FEEDER_AUTO: "Smart Feeder",
  E_RICKSHAW: "E-Rickshaw IPT",
  WALK: "Walk Transfer",
};

export function JourneyPlannerWidget({
  onSelectItinerary,
  compact = false,
}: JourneyPlannerWidgetProps) {
  const [originId, setOriginId] = useState("ST001"); // Bairagarh Terminal
  const [destId, setDestId] = useState("ST025"); // Kolar Road Junction
  const [hour, setHour] = useState(9);
  const [rainFlag, setRainFlag] = useState<0 | 1>(0);
  const [preference, setPreference] = useState<JourneyPlanRequest["preference"]>("balanced");
  const [activeId, setActiveId] = useState<string | null>(null);

  const { itineraries, source, loading, runPlan } = useJourneyPlanner({
    origin_stop_id: "ST001",
    destination_stop_id: "ST025",
    hour: 9,
    rain_flag: 0,
    preference: "balanced",
  });

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await runPlan({
      origin_stop_id: originId,
      destination_stop_id: destId,
      hour,
      rain_flag: rainFlag,
      preference,
    });
  };

  const selectedItinerary =
    itineraries.find((it) => it.itinerary_id === activeId) ?? itineraries[0] ?? null;

  const handleChoose = (it: MultimodalItinerary) => {
    setActiveId(it.itinerary_id);
    onSelectItinerary?.(it);
  };

  return (
    <div className="space-y-6">
      {/* Inquiry Form */}
      <form
        onSubmit={handleSubmit}
        className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8 shadow-editorial"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 pb-6 border-b border-espresso/10">
          <div>
            <span className="font-mono text-[10px] tracking-[0.2em] text-terracotta uppercase">
              Multimodal Dispatch
            </span>
            <h3 className="font-display text-2xl font-bold tracking-editorial text-espresso">
              Plan a Bhopal Journey
            </h3>
          </div>
          <span className="rounded-full border border-espresso/15 bg-ivory px-3.5 py-1 font-mono text-[10px] tracking-[0.14em] text-espresso/70 uppercase">
            {source === "backend" ? "FastAPI Live" : "Local Conformal Engine"}
          </span>
        </div>

        <div className={`mt-6 grid grid-cols-1 gap-4 ${compact ? "md:grid-cols-2" : "md:grid-cols-4"}`}>
          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Origin Hub
            </span>
            <select
              value={originId}
              onChange={(e) => setOriginId(e.target.value)}
              className="w-full rounded-2xl border border-espresso/15 bg-ivory/70 px-4 py-3 text-sm font-medium text-espresso focus:border-espresso focus:outline-none"
            >
              {BHOPAL_STOPS.map((stop) => (
                <option key={stop.stop_id} value={stop.stop_id}>
                  {stop.stop_name} ({stop.area_label.replace(/_/g, " ")})
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Destination Hub
            </span>
            <select
              value={destId}
              onChange={(e) => setDestId(e.target.value)}
              className="w-full rounded-2xl border border-espresso/15 bg-ivory/70 px-4 py-3 text-sm font-medium text-espresso focus:border-espresso focus:outline-none"
            >
              {BHOPAL_STOPS.map((stop) => (
                <option key={stop.stop_id} value={stop.stop_id}>
                  {stop.stop_name} ({stop.area_label.replace(/_/g, " ")})
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Departure Hour ({String(hour).padStart(2, "0")}:00)
            </span>
            <input
              type="range"
              min={5}
              max={22}
              value={hour}
              onChange={(e) => setHour(Number(e.target.value))}
              className="w-full accent-espresso mt-3"
            />
          </label>

          <div className="space-y-1.5">
            <span className="font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase">
              Priority &amp; Weather
            </span>
            <div className="flex items-center gap-2">
              <select
                value={preference}
                onChange={(e) => setPreference(e.target.value as JourneyPlanRequest["preference"])}
                className="flex-1 rounded-2xl border border-espresso/15 bg-ivory/70 px-3 py-3 text-sm font-medium text-espresso focus:border-espresso focus:outline-none"
              >
                <option value="balanced">Balanced</option>
                <option value="fastest">Fastest</option>
                <option value="lowest_fare">Lowest Fare</option>
              </select>
              <button
                type="button"
                onClick={() => setRainFlag((prev) => (prev === 1 ? 0 : 1))}
                title="Toggle Monsoon Rain Simulation"
                className={`inline-flex h-[46px] items-center gap-1.5 rounded-2xl border px-3.5 text-xs font-medium transition-colors ${
                  rainFlag === 1
                    ? "border-slateTeal bg-slateTeal text-ivory"
                    : "border-espresso/15 bg-ivory/70 text-espresso/75 hover:bg-ivory-200"
                }`}
              >
                <CloudRain className="h-4 w-4" />
                <span>{rainFlag === 1 ? "Rain" : "Dry"}</span>
              </button>
            </div>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
          <p className="font-mono text-[11px] text-espresso/60">
            80% OOF conformal prediction intervals active · Peak window: 07–10 &amp; 16–19 hrs
          </p>
          <button
            type="submit"
            disabled={loading || originId === destId}
            className="inline-flex items-center gap-2 rounded-full bg-espresso px-7 py-3 text-xs font-semibold tracking-wider text-ivory uppercase transition-all duration-300 ease-flight hover:bg-espresso-800 disabled:opacity-40"
          >
            <span>{loading ? "Computing Graph..." : "Compute Multimodal Route"}</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </form>

      {/* Itinerary Results */}
      {originId === destId ? (
        <div className="rounded-3xl border border-espresso/15 bg-ivory-200/70 p-6 text-sm text-espresso/75">
          Origin and destination hubs match. Choose two distinct Bhopal stops to compute an itinerary.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {itineraries.map((itin) => {
            const isSelected = selectedItinerary?.itinerary_id === itin.itinerary_id;
            return (
              <button
                key={itin.itinerary_id}
                type="button"
                onClick={() => handleChoose(itin)}
                className={`text-left rounded-[1.75rem] border p-6 transition-all duration-300 ease-flight ${
                  isSelected
                    ? "border-espresso bg-espresso text-ivory shadow-editorial"
                    : "border-espresso/15 bg-white text-espresso hover:border-espresso/40"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`rounded-full px-3 py-1 font-mono text-[10px] tracking-[0.14em] uppercase ${
                      isSelected
                        ? "bg-terracotta text-ivory"
                        : "bg-ivory-200 text-espresso/80"
                    }`}
                  >
                    {itin.badge}
                  </span>
                  <span
                    className={`font-mono text-[11px] ${
                      isSelected ? "text-ivory/70" : "text-espresso/60"
                    }`}
                  >
                    {itin.transfers === 0 ? "Direct" : `${itin.transfers} Transfer`} ·{" "}
                    {itin.total_distance_km} km
                  </span>
                </div>

                <div className="mt-4 flex items-baseline justify-between gap-4">
                  <h4 className="font-display text-xl font-bold tracking-editorial">
                    {itin.label}
                  </h4>
                  <div className="text-right shrink-0">
                    <div className="font-display text-3xl font-bold">
                      {itin.total_duration_minutes}
                      <span className="text-sm font-normal ml-1">min</span>
                    </div>
                    <div
                      className={`font-mono text-[10px] ${
                        isSelected ? "text-ivory/65" : "text-espresso/55"
                      }`}
                    >
                      80% CI: {itin.duration_interval_80[0]}–{itin.duration_interval_80[1]}m
                    </div>
                  </div>
                </div>

                {/* Leg Breakdown */}
                <div
                  className={`mt-5 space-y-2.5 border-t pt-4 ${
                    isSelected ? "border-ivory/15" : "border-espresso/10"
                  }`}
                >
                  {itin.legs.map((leg) => (
                    <div key={leg.leg_id} className="flex items-start justify-between gap-3 text-xs">
                      <div className="flex items-start gap-2.5">
                        <Route
                          className={`h-3.5 w-3.5 mt-0.5 shrink-0 ${
                            isSelected ? "text-terracotta-light" : "text-terracotta"
                          }`}
                        />
                        <div>
                          <span className="font-semibold">{MODE_LABELS[leg.mode]}</span>
                          <p className={isSelected ? "text-ivory/70" : "text-espresso/65"}>
                            {leg.instruction}
                          </p>
                        </div>
                      </div>
                      <span className="font-mono shrink-0 opacity-80">
                        {leg.duration_minutes}m
                      </span>
                    </div>
                  ))}
                </div>

                <div
                  className={`mt-5 flex items-center justify-between border-t pt-4 font-mono text-[11px] ${
                    isSelected ? "border-ivory/15 text-ivory/75" : "border-espresso/10 text-espresso/65"
                  }`}
                >
                  <span className="inline-flex items-center gap-1">
                    <IndianRupee className="h-3 w-3" /> ₹{itin.total_fare_inr} est. fare
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Sparkles className="h-3 w-3" /> {itin.confidence_pct}% conf.
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Leaf className="h-3 w-3" /> {itin.co2_saved_grams}g CO₂ saved
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
