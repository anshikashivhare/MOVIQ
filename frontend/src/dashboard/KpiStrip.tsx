"use client";

interface KpiItem {
  label: string;
  value: string;
  sublabel: string;
}

const KPI_ITEMS: KpiItem[] = [
  {
    label: "Active Pilot Corridors",
    value: "06 / 36",
    sublabel: "Routes R01–R06 across 36 stops",
  },
  {
    label: "Mean Segment ETA",
    value: "19.19 min",
    sublabel: "24,000 synthetic observations",
  },
  {
    label: "Peak Boarding Surge",
    value: "38.8 / hr",
    sublabel: "vs 14.9 / hr off-peak mean",
  },
  {
    label: "Conformal Coverage",
    value: "80.75%",
    sublabel: "OOF 5-fold target α = 0.20",
  },
];

export function KpiStrip() {
  return (
    <div className="grid grid-cols-1 gap-0 rounded-[2rem] border border-espresso/15 bg-white shadow-editorial sm:grid-cols-2 lg:grid-cols-4 overflow-hidden">
      {KPI_ITEMS.map((item, idx) => (
        <div
          key={item.label}
          className={`p-6 sm:p-7 ${
            idx < KPI_ITEMS.length - 1 ? "border-b lg:border-b-0 lg:border-r border-espresso/12" : ""
          } ${idx % 2 === 0 ? "sm:border-r lg:border-r border-espresso/12" : ""}`}
        >
          <div className="font-mono text-[10px] tracking-[0.18em] text-espresso/55 uppercase">
            {item.label}
          </div>
          <div className="mt-3 font-display text-3xl font-bold tracking-editorial text-espresso">
            {item.value}
          </div>
          <div className="mt-1.5 font-mono text-[11px] text-espresso/60">{item.sublabel}</div>
        </div>
      ))}
    </div>
  );
}
