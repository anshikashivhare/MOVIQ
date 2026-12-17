import { KpiStrip } from "@/dashboard/KpiStrip";
import { DemandForecastChart } from "@/dashboard/DemandForecastChart";
import { CorridorHealthList } from "@/dashboard/CorridorHealthList";

export default function DashboardPage() {
  return (
    <div className="min-h-screen bg-ivory pt-28 pb-24 px-6 sm:px-10">
      <div className="mx-auto max-w-7xl space-y-10">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-8 border-b border-espresso/12">
          <div>
            <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-3">
              Operator Analytics · Bhopal Pilot v1.0
            </p>
            <h1 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
              Mobility Control Cockpit
            </h1>
          </div>
          <p className="max-w-md text-sm text-espresso/70">
            Real-time synthetic corridor telemetry, disruption monitoring, and 18-hour conformal
            boarding demand curves across Bhopal transit stops.
          </p>
        </div>

        <KpiStrip />
        <DemandForecastChart />
        <CorridorHealthList />
      </div>
    </div>
  );
}
