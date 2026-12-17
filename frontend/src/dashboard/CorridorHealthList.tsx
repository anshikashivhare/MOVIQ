"use client";

import { AlertTriangle } from "lucide-react";
import { useLiveNetwork } from "@/hooks/useMobilityQuery";

export function CorridorHealthList() {
  const { routes, disruptions, source } = useLiveNetwork();

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Routes Health */}
      <div className="lg:col-span-8 rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8 shadow-editorial">
        <div className="flex items-center justify-between pb-5 border-b border-espresso/12">
          <div>
            <span className="font-mono text-[10px] tracking-[0.2em] text-espresso/55 uppercase">
              Bhopal Corridor Telemetry
            </span>
            <h3 className="font-display text-2xl font-bold tracking-editorial text-espresso">
              Active Transit Lines (R01 — R06)
            </h3>
          </div>
          <span className="rounded-full border border-espresso/15 bg-ivory px-3 py-1 font-mono text-[10px] uppercase text-espresso/70">
            {source}
          </span>
        </div>

        <div className="mt-4 divide-y divide-espresso/10">
          {routes.map((route) => (
            <div
              key={route.route_id}
              className="py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
            >
              <div className="flex items-center gap-3.5">
                <span
                  className="h-3 w-3 rounded-full shrink-0"
                  style={{ backgroundColor: route.color }}
                />
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-espresso">
                      {route.corridor_code}
                    </span>
                    <span className="font-display text-base font-semibold text-espresso">
                      {route.route_name}
                    </span>
                  </div>
                  <div className="font-mono text-[11px] text-espresso/60">
                    {route.operator_label} · {route.road_type} · {route.stop_ids.length} mapped hubs
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-5 font-mono text-xs text-espresso">
                <div>
                  <span className="text-espresso/50 mr-1">ETA</span>
                  {route.mean_eta_minutes}m
                </div>
                <div>
                  <span className="text-espresso/50 mr-1">SPD</span>
                  {route.mean_speed_kmph} km/h
                </div>
                <span className="rounded-full bg-ivory-200 px-3 py-1 text-[10px] uppercase">
                  Every {route.headway_minutes}m
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Synthetic Disruptions */}
      <div className="lg:col-span-4 rounded-[2rem] border border-espresso/15 bg-espresso text-ivory p-6 sm:p-8 shadow-editorial">
        <div className="flex items-center justify-between pb-5 border-b border-ivory/15">
          <div>
            <span className="font-mono text-[10px] tracking-[0.2em] text-terracotta-light uppercase">
              Active Alerts
            </span>
            <h3 className="font-display text-2xl font-bold tracking-editorial">
              Corridor Disruptions
            </h3>
          </div>
          <AlertTriangle className="h-5 w-5 text-terracotta-light" />
        </div>

        <div className="mt-5 space-y-4">
          {disruptions.map((alert) => (
            <div
              key={alert.disruption_id}
              className="rounded-2xl border border-ivory/15 bg-ivory/5 p-4 space-y-2"
            >
              <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider">
                <span className="text-terracotta-light">
                  {alert.route_id} · {alert.area_label.replace(/_/g, " ")}
                </span>
                <span className="rounded-full border border-ivory/20 px-2 py-0.5 text-ivory/80">
                  +{alert.delay_minutes} min
                </span>
              </div>
              <p className="text-xs leading-relaxed text-ivory/85">{alert.summary}</p>
              <div className="font-mono text-[10px] text-ivory/50">
                Window: {alert.start_time} — {alert.end_time} · {alert.severity}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
