"use client";

import { useState } from "react";
import { Bus, Layers, MapPin } from "lucide-react";
import { BHOPAL_ROUTES } from "@/services/bhopalData";
import { BhopalTransitMap } from "@/maps/BhopalTransitMap";

export default function LiveMapPage() {
  const [selectedRoutes, setSelectedRoutes] = useState<string[]>([]);
  const [showVehicles, setShowVehicles] = useState(true);
  const [showStops, setShowStops] = useState(true);

  const toggleRoute = (routeId: string) => {
    setSelectedRoutes((prev) =>
      prev.includes(routeId) ? prev.filter((id) => id !== routeId) : [...prev, routeId]
    );
  };

  return (
    <div className="min-h-screen bg-ivory pt-28 pb-24 px-6 sm:px-10">
      <div className="mx-auto max-w-7xl space-y-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-8 border-b border-espresso/12">
          <div>
            <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-3">
              OpenStreetMap + Leaflet Geospatial Layer
            </p>
            <h1 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
              Bhopal Live Corridor Map
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowVehicles((v) => !v)}
              className={`inline-flex items-center gap-2 rounded-full border px-4 py-2 text-xs font-medium transition-colors ${
                showVehicles
                  ? "border-terracotta bg-terracotta text-ivory"
                  : "border-espresso/15 bg-white text-espresso/75"
              }`}
            >
              <Bus className="h-3.5 w-3.5" />
              <span>Vehicles</span>
            </button>
            <button
              type="button"
              onClick={() => setShowStops((v) => !v)}
              className={`inline-flex items-center gap-2 rounded-full border px-4 py-2 text-xs font-medium transition-colors ${
                showStops
                  ? "border-espresso bg-espresso text-ivory"
                  : "border-espresso/15 bg-white text-espresso/75"
              }`}
            >
              <MapPin className="h-3.5 w-3.5" />
              <span>Transit Hubs</span>
            </button>
          </div>
        </div>

        {/* Route Filter Chips */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] tracking-[0.16em] text-espresso/60 uppercase mr-2">
            <Layers className="h-3.5 w-3.5" /> Corridors:
          </span>
          <button
            type="button"
            onClick={() => setSelectedRoutes([])}
            className={`rounded-full px-3.5 py-1.5 font-mono text-[11px] transition-colors ${
              selectedRoutes.length === 0
                ? "bg-espresso text-ivory"
                : "border border-espresso/15 bg-white text-espresso/75"
            }`}
          >
            All (06)
          </button>
          {BHOPAL_ROUTES.map((route) => {
            const active = selectedRoutes.includes(route.route_id);
            return (
              <button
                key={route.route_id}
                type="button"
                onClick={() => toggleRoute(route.route_id)}
                className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 font-mono text-[11px] transition-colors ${
                  active
                    ? "border-espresso bg-espresso text-ivory"
                    : "border-espresso/15 bg-white text-espresso/80 hover:bg-ivory-200"
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: route.color }}
                />
                <span>
                  {route.corridor_code} · {route.route_id}
                </span>
              </button>
            );
          })}
        </div>

        <BhopalTransitMap
          selectedRouteIds={selectedRoutes}
          showVehicles={showVehicles}
          showStops={showStops}
          heightClassName="h-[540px] sm:h-[620px]"
        />
      </div>
    </div>
  );
}
