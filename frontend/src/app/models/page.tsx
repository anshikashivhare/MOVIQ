import { EtaPredictorLab } from "@/dashboard/EtaPredictorLab";
import { ModelRegistryTable } from "@/dashboard/ModelRegistryTable";

export default function ModelsLabPage() {
  return (
    <div className="min-h-screen bg-ivory pt-28 pb-24 px-6 sm:px-10">
      <div className="mx-auto max-w-7xl space-y-10">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-8 border-b border-espresso/12">
          <div>
            <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-3">
              Phase 6 Inference Exports &amp; OOF Calibration
            </p>
            <h1 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
              ML Telemetry Lab
            </h1>
          </div>
          <p className="max-w-md text-sm text-espresso/70">
            Explore strict pre-trip HGB vs. telemetry-assisted RF models and inspect held-out
            benchmarks calibrated on MOVIQ Bhopal Synthetic Dataset v1.0.
          </p>
        </div>

        <EtaPredictorLab />

        {/* Conformal Calibration Summary Strip */}
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8">
            <span className="font-mono text-[10px] tracking-[0.18em] text-terracotta uppercase">
              ETA Exp A HGB Conformal Half-Widths
            </span>
            <h3 className="mt-2 font-display text-xl font-bold text-espresso">
              5-Fold OOF Stratified by Road Type (80.75% Coverage)
            </h3>
            <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Arterial</div>
                <div className="mt-1 text-base font-semibold text-espresso">±2.46 min</div>
              </div>
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Collector</div>
                <div className="mt-1 text-base font-semibold text-espresso">±3.48 min</div>
              </div>
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Local</div>
                <div className="mt-1 text-base font-semibold text-espresso">±6.17 min</div>
              </div>
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Fallback</div>
                <div className="mt-1 text-base font-semibold text-espresso">±3.29 min</div>
              </div>
            </div>
          </div>

          <div className="rounded-[2rem] border border-espresso/15 bg-white p-6 sm:p-8">
            <span className="font-mono text-[10px] tracking-[0.18em] text-slateTeal uppercase">
              Demand HGB Conformal Half-Widths
            </span>
            <h3 className="mt-2 font-display text-xl font-bold text-espresso">
              5-Fold GroupKFold by Regime &amp; Event (78.72% Coverage)
            </h3>
            <div className="mt-5 grid grid-cols-2 sm:grid-cols-3 gap-3 font-mono text-xs">
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Early/Late</div>
                <div className="mt-1 text-base font-semibold text-espresso">±4.19 / hr</div>
              </div>
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Midday</div>
                <div className="mt-1 text-base font-semibold text-espresso">±5.44 / hr</div>
              </div>
              <div className="rounded-2xl bg-ivory p-3.5 border border-espresso/10">
                <div className="text-espresso/55 text-[10px] uppercase">Peak Normal</div>
                <div className="mt-1 text-base font-semibold text-espresso">±7.99 / hr</div>
              </div>
            </div>
          </div>
        </div>

        <ModelRegistryTable />
      </div>
    </div>
  );
}
