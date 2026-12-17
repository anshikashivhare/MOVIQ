"use client";

import { CloudReveal } from "@/components/CloudReveal";

const PILLARS = [
  {
    index: "01",
    title: "Multimodal Graph Routing",
    metric: "Dijkstra & A*",
    description:
      "Unifies BCLL trunk BRTS buses, city feeder shuttles, intermediate public transport, and concourse transfers into a single continuous path.",
  },
  {
    index: "02",
    title: "Conformal ETA Intervals",
    metric: "±2.46 min Arterial",
    description:
      "Promoted HistGradientBoosting inference delivers point estimates alongside 80% out-of-fold conformal prediction bands—never false certainty.",
  },
  {
    index: "03",
    title: "Spatiotemporal Demand",
    metric: "R² 0.8871 · 13 Features",
    description:
      "Anticipates hourly passenger surges across 16 Bhopal zones under peak-hour, monsoon rain, and special-event regimes.",
  },
];

export function EditorialStatement() {
  return (
    <section id="statement" className="bg-ivory py-24 sm:py-36 px-6 sm:px-10 hairline-t">
      <div className="mx-auto max-w-7xl">
        <CloudReveal>
          <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-end">
            <div className="lg:col-span-8">
              <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-5">
                01 · Philosophy of Ease
              </p>
              <h2 className="font-display text-4xl sm:text-6xl font-bold tracking-monumental leading-[1.02] text-espresso">
                Urban travel should feel effortless, transparent, and ahead of the signal.
              </h2>
            </div>
            <div className="lg:col-span-4">
              <p className="text-sm sm:text-base leading-relaxed text-espresso/75">
                Built around the real geography of Bhopal—from Bairagarh and Upper Lake to MP
                Nagar, Rani Kamalapati, and Kolar—MOVIQ replaces fragmented schedules with
                calibrated mobility intelligence.
              </p>
            </div>
          </div>
        </CloudReveal>

        <div className="mt-20 grid grid-cols-1 gap-0 border-t border-espresso/12 md:grid-cols-3">
          {PILLARS.map((pillar, idx) => (
            <CloudReveal
              key={pillar.index}
              delayMs={idx * 110}
              className={`py-10 ${idx < 2 ? "md:pr-10 md:border-r md:border-espresso/12" : ""} ${
                idx > 0 ? "md:pl-10 border-t md:border-t-0 border-espresso/12" : ""
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs tracking-[0.18em] text-espresso/50">
                  /{pillar.index}
                </span>
                <span className="rounded-full border border-espresso/15 bg-ivory-200 px-3 py-1 font-mono text-[10px] tracking-[0.12em] text-espresso uppercase">
                  {pillar.metric}
                </span>
              </div>
              <h3 className="mt-8 font-display text-2xl font-bold tracking-editorial text-espresso">
                {pillar.title}
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-espresso/70">
                {pillar.description}
              </p>
            </CloudReveal>
          ))}
        </div>
      </div>
    </section>
  );
}
