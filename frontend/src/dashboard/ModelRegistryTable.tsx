"use client";

import { useState } from "react";
import { ML_BENCHMARK_METRICS } from "@/services/bhopalData";
import type { ModelBenchmarkMetric } from "@/types/mobility";

export function ModelRegistryTable() {
  const [filter, setFilter] = useState<ModelBenchmarkMetric["task"] | "ALL">("ALL");

  const rows =
    filter === "ALL"
      ? ML_BENCHMARK_METRICS
      : ML_BENCHMARK_METRICS.filter((m) => m.task === filter);

  return (
    <div className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8 shadow-editorial">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-espresso/12">
        <div>
          <span className="font-mono text-[10px] tracking-[0.2em] text-terracotta uppercase">
            Phases 4 — 6 Held-Out Test Benchmarks (Synthetic v1.0)
          </span>
          <h3 className="font-display text-2xl font-bold tracking-editorial text-espresso">
            Inference Model Registry
          </h3>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {(["ALL", "ETA_EXP_A", "ETA_EXP_B", "DEMAND"] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setFilter(tab)}
              className={`rounded-full px-3.5 py-1.5 font-mono text-[10px] tracking-wider uppercase transition-colors ${
                filter === tab
                  ? "bg-espresso text-ivory"
                  : "border border-espresso/15 bg-ivory text-espresso/75 hover:bg-ivory-200"
              }`}
            >
              {tab.replace(/_/g, " ")}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-espresso/15 font-mono text-[10px] tracking-[0.16em] text-espresso/55 uppercase">
              <th className="py-3 pr-4">Model &amp; Phase</th>
              <th className="py-3 px-3">Task</th>
              <th className="py-3 px-3 text-right">Cols</th>
              <th className="py-3 px-3 text-right">MAE</th>
              <th className="py-3 px-3 text-right">RMSE</th>
              <th className="py-3 px-3 text-right">R²</th>
              <th className="py-3 px-3 text-right">P95 Err</th>
              <th className="py-3 pl-3 text-right">Role</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-espresso/10 text-sm">
            {rows.map((row) => (
              <tr key={`${row.task}-${row.model_name}`} className="hover:bg-ivory/60">
                <td className="py-3.5 pr-4">
                  <div className="font-medium text-espresso">{row.model_name}</div>
                  <div className="font-mono text-[11px] text-espresso/55">
                    {row.phase}
                    {row.latency_ms ? ` · ${row.latency_ms} · ${row.bundle_size}` : ""}
                  </div>
                </td>
                <td className="py-3.5 px-3 font-mono text-xs text-espresso/75">
                  {row.task.replace(/_/g, " ")}
                </td>
                <td className="py-3.5 px-3 text-right font-mono text-xs">{row.features}</td>
                <td className="py-3.5 px-3 text-right font-mono font-semibold text-espresso">
                  {row.mae.toFixed(4)}
                </td>
                <td className="py-3.5 px-3 text-right font-mono text-xs text-espresso/80">
                  {row.rmse.toFixed(4)}
                </td>
                <td className="py-3.5 px-3 text-right font-mono text-xs text-slateTeal font-semibold">
                  {row.r2.toFixed(4)}
                </td>
                <td className="py-3.5 px-3 text-right font-mono text-xs text-espresso/75">
                  {row.p95_abs_err.toFixed(4)}
                </td>
                <td className="py-3.5 pl-3 text-right">
                  <span
                    className={`inline-block rounded-full px-2.5 py-0.5 font-mono text-[10px] uppercase ${
                      row.role === "Primary" || row.role === "Active"
                        ? "bg-espresso text-ivory"
                        : row.role === "Fallback"
                        ? "bg-terracotta/15 text-terracotta"
                        : "bg-ivory-200 text-espresso/70"
                    }`}
                  >
                    {row.role}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
