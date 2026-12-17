"use client";

import { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import {
  BHOPAL_CENTER,
  BHOPAL_ROUTES,
  BHOPAL_STOPS,
  SIMULATED_VEHICLES,
} from "@/services/bhopalData";
import type { MultimodalItinerary } from "@/types/mobility";

export interface BhopalMapClientProps {
  selectedRouteIds?: string[];
  highlightedItinerary?: MultimodalItinerary | null;
  showVehicles?: boolean;
  showStops?: boolean;
  heightClassName?: string;
}

export default function BhopalMapClient({
  selectedRouteIds,
  highlightedItinerary,
  showVehicles = true,
  showStops = true,
  heightClassName = "h-[520px]",
}: BhopalMapClientProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);

  // Initialize Leaflet map once with clean teardown for React StrictMode
  useEffect(() => {
    const el = containerRef.current;
    if (!el || mapRef.current) return;

    const map = L.map(el, {
      center: BHOPAL_CENTER,
      zoom: 12,
      scrollWheelZoom: true,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    }).addTo(map);

    const group = L.layerGroup().addTo(map);
    mapRef.current = map;
    layerGroupRef.current = group;

    return () => {
      group.clearLayers();
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  // Sync routes, highlighted itinerary, stops, and simulated vehicles
  useEffect(() => {
    const map = mapRef.current;
    const group = layerGroupRef.current;
    if (!map || !group) return;

    group.clearLayers();

    const activeRoutes = selectedRouteIds?.length
      ? BHOPAL_ROUTES.filter((r) => selectedRouteIds.includes(r.route_id))
      : BHOPAL_ROUTES;

    const stopLookup = new Map(BHOPAL_STOPS.map((s) => [s.stop_id, s]));

    // Base transit corridors
    for (const route of activeRoutes) {
      const positions = route.stop_ids
        .map((id) => stopLookup.get(id))
        .filter((s): s is NonNullable<typeof s> => Boolean(s))
        .map((s) => [s.latitude, s.longitude] as [number, number]);

      if (positions.length >= 2) {
        L.polyline(positions, {
          color: route.color,
          weight: highlightedItinerary ? 2.5 : 4,
          opacity: highlightedItinerary ? 0.35 : 0.78,
          dashArray: route.mode === "FEEDER_SHUTTLE" ? "6 6" : undefined,
        })
          .bindPopup(
            `<div style="padding:6px">
              <div style="font-family:monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#B85D3B">${route.corridor_code} · ${route.road_type}</div>
              <div style="font-weight:700;font-size:14px;color:#312726;margin-top:2px">${route.route_name}</div>
              <div style="font-family:monospace;font-size:11px;color:#5F504D;margin-top:4px">Mean ETA: ${route.mean_eta_minutes} min · Headway: ${route.headway_minutes} min</div>
            </div>`
          )
          .addTo(group);
      }
    }

    // Highlighted planned multimodal itinerary
    if (highlightedItinerary && highlightedItinerary.legs.length > 0) {
      const allCoords: [number, number][] = [];

      for (const leg of highlightedItinerary.legs) {
        allCoords.push(...leg.coordinates);
        L.polyline(leg.coordinates, {
          color: leg.mode === "WALK" ? "#312726" : leg.mode === "E_RICKSHAW" ? "#2F5D62" : "#B85D3B",
          weight: 6,
          opacity: 0.95,
          dashArray: leg.mode === "WALK" ? "4 8" : undefined,
        })
          .bindPopup(
            `<div style="padding:6px">
              <div style="font-family:monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#B85D3B">${leg.mode.replace(/_/g, " ")}</div>
              <div style="font-weight:600;font-size:12px;color:#312726;margin-top:2px">${leg.instruction}</div>
              <div style="font-family:monospace;font-size:11px;color:#5F504D;margin-top:4px">${leg.distance_km} km · ${leg.duration_minutes} min</div>
            </div>`
          )
          .addTo(group);
      }

      if (allCoords.length >= 2) {
        map.fitBounds(allCoords, { padding: [48, 48], maxZoom: 14 });
      }
    }

    // Bhopal transit stops
    if (showStops) {
      for (const stop of BHOPAL_STOPS) {
        L.circleMarker([stop.latitude, stop.longitude], {
          radius: 6,
          color: "#312726",
          weight: 2,
          fillColor: "#FFF8ED",
          fillOpacity: 1,
        })
          .bindPopup(
            `<div style="padding:6px;min-width:170px">
              <div style="font-family:monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#6E5E5B">${stop.stop_id} · ${stop.area_label.replace(/_/g, " ")}</div>
              <div style="font-weight:700;font-size:14px;color:#312726;margin-top:2px">${stop.stop_name}</div>
              <div style="font-family:monospace;font-size:11px;color:#5F504D;margin-top:4px">Routes: ${stop.routes.join(", ")} · Peak: ~${stop.avg_peak_boardings}/hr</div>
            </div>`
          )
          .addTo(group);
      }
    }

    // Simulated live fleet positions
    if (showVehicles) {
      for (const vehicle of SIMULATED_VEHICLES) {
        L.circleMarker([vehicle.latitude, vehicle.longitude], {
          radius: 8,
          color: "#FFF8ED",
          weight: 2.5,
          fillColor: "#B85D3B",
          fillOpacity: 0.95,
        })
          .bindPopup(
            `<div style="padding:6px;min-width:170px">
              <div style="font-family:monospace;font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#B85D3B">${vehicle.vehicle_id} · Route ${vehicle.route_id}</div>
              <div style="font-family:monospace;font-size:12px;font-weight:600;color:#312726;margin-top:2px">Speed: ${vehicle.speed_kmph} km/h · Load: ${vehicle.occupancy_pct}%</div>
              <div style="font-family:monospace;font-size:11px;color:#5F504D;margin-top:4px">Next stop ${vehicle.next_stop_id} in ${vehicle.eta_minutes} min (synthetic)</div>
            </div>`
          )
          .addTo(group);
      }
    }
  }, [selectedRouteIds, highlightedItinerary, showVehicles, showStops]);

  return (
    <div
      className={`relative w-full overflow-hidden rounded-[2rem] border border-espresso/15 shadow-editorial moviq-map-tiles ${heightClassName}`}
    >
      <div ref={containerRef} className="h-full w-full z-10" />

      {/* Editorial Map Floating Legend */}
      <div className="pointer-events-none absolute bottom-4 left-4 z-20 flex flex-wrap gap-2">
        <div className="rounded-full border border-espresso/15 bg-ivory/90 px-3.5 py-1.5 backdrop-blur-md font-mono text-[10px] tracking-[0.14em] text-espresso uppercase shadow-sm">
          ● OpenStreetMap · Bhopal 23.2599° N
        </div>
        {showVehicles && (
          <div className="rounded-full border border-espresso/15 bg-ivory/90 px-3.5 py-1.5 backdrop-blur-md font-mono text-[10px] tracking-[0.14em] text-terracotta uppercase shadow-sm">
            ● Live Simulated Fleet ({SIMULATED_VEHICLES.length})
          </div>
        )}
      </div>
    </div>
  );
}
