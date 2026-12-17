"use client";

import { useState } from "react";
import { Bus, Footprints, Navigation2 } from "lucide-react";
import { CloudReveal } from "@/components/CloudReveal";

interface FleetTier {
  id: string;
  tag: string;
  name: string;
  subtitle: string;
  roadType: string;
  meanSpeed: string;
  conformalBand: string;
  headway: string;
  corridors: string;
  notes: string;
  icon: typeof Bus;
}

const FLEET_TIERS: FleetTier[] = [
  {
    id: "brts",
    tag: "Tier 01 · Arterial Spine",
    name: "BCLL Trunk BRTS",
    subtitle: "Dedicated high-capacity rapid transit across Bhopal's primary east-west and central axes.",
    roadType: "Arterial Corridor",
    meanSpeed: "19.08 km/h",
    conformalBand: "±2.46 min (82.3% cov.)",
    headway: "8 — 10 min",
    corridors: "SR-01, SR-02, SR-06",
    notes:
      "Lowest ETA variance in the network. Anchors long-haul movement between Bairagarh, New Market, MP Nagar, Rani Kamalapati, and AIIMS.",
    icon: Bus,
  },
  {
    id: "ipt",
    tag: "Tier 02 · Intermediate Public Transport",
    name: "Smart Feeder & E-Rickshaw",
    subtitle: "Agile collector and neighborhood connectors bridging residential wards to trunk stations.",
    roadType: "Collector / Local",
    meanSpeed: "15.06 — 10.92 km/h",
    conformalBand: "±3.48 to ±6.17 min",
    headway: "5 — 7 min",
    corridors: "FD-05, TR-03, TR-04",
    notes:
      "Dynamically absorbs Kolar, Shahpura, and Karond feeder demand with conformal intervals tuned for signal and lane friction.",
    icon: Navigation2,
  },
  {
    id: "walk",
    tag: "Tier 03 · Concourse Transfer",
    name: "Last-Mile Micro-Walk",
    subtitle: "Step-free pedestrian links and calibrated transfer buffers at intermodal hubs.",
    roadType: "Hub Concourse",
    meanSpeed: "4.80 km/h",
    conformalBand: "Deterministic 2 — 4 min",
    headway: "On-demand",
    corridors: "MP Nagar & ISBT Hubs",
    notes:
      "Accounts for dwell time and accessibility grading so multimodal itineraries never propose impossible platform sprints.",
    icon: Footprints,
  },
];

export function FleetAndModesShowcase() {
  const [selectedId, setSelectedId] = useState<string>("brts");
  const active = FLEET_TIERS.find((t) => t.id === selectedId) ?? FLEET_TIERS[0];
  const ActiveIcon = active.icon;

  return (
    <section className="bg-espresso text-ivory py-24 sm:py-32 px-6 sm:px-10">
      <div className="mx-auto max-w-7xl">
        <CloudReveal>
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-12 border-b border-ivory/15">
            <div>
              <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta-light uppercase mb-4">
                02 · Multimodal Architecture
              </p>
              <h2 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-ivory">
                Every tier of the city,
                <br />
                engineered as one fleet.
              </h2>
            </div>

            <div className="flex flex-wrap gap-2">
              {FLEET_TIERS.map((tier) => {
                const isSelected = tier.id === active.id;
                return (
                  <button
                    key={tier.id}
                    type="button"
                    onClick={() => setSelectedId(tier.id)}
                    className={`rounded-full px-5 py-2.5 text-xs font-medium tracking-wide transition-all duration-300 ease-flight ${
                      isSelected
                        ? "bg-ivory text-espresso"
                        : "border border-ivory/20 text-ivory/75 hover:border-ivory/50 hover:text-ivory"
                    }`}
                  >
                    {tier.name}
                  </button>
                );
              })}
            </div>
          </div>
        </CloudReveal>

        <div className="mt-14 grid grid-cols-1 gap-10 lg:grid-cols-12 items-center">
          {/* Left Visual Spec Card */}
          <div className="lg:col-span-6">
            <div className="relative overflow-hidden rounded-[2rem] border border-ivory/15 bg-espresso-950 p-8 sm:p-10">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] tracking-[0.2em] text-ivory/60 uppercase">
                  {active.tag}
                </span>
                <div className="flex h-11 w-11 items-center justify-center rounded-full border border-ivory/20 bg-ivory/5">
                  <ActiveIcon className="h-5 w-5 text-terracotta-light" />
                </div>
              </div>

              <h3 className="mt-8 font-display text-3xl sm:text-4xl font-bold tracking-editorial text-ivory">
                {active.name}
              </h3>
              <p className="mt-3 text-sm leading-relaxed text-ivory/75">{active.subtitle}</p>

              {/* Stylized vector altitude/corridor blueprint */}
              <div className="mt-10 rounded-2xl border border-ivory/10 bg-espresso/60 p-5">
                <div className="flex items-center justify-between font-mono text-[10px] tracking-[0.16em] text-ivory/50 uppercase mb-3">
                  <span>Corridor Kinematics</span>
                  <span>{active.corridors}</span>
                </div>
                <svg viewBox="0 0 420 96" className="w-full h-20" aria-hidden="true">
                  <line x1="0" y1="78" x2="420" y2="78" stroke="#FFF8ED" strokeOpacity="0.15" />
                  <path
                    d="M 10 68 C 90 68, 120 26, 210 26 C 300 26, 330 58, 410 30"
                    fill="none"
                    stroke="#FFF8ED"
                    strokeOpacity="0.3"
                    strokeWidth="2"
                  />
                  <path
                    d="M 10 68 C 90 68, 120 26, 210 26 C 300 26, 330 58, 410 30"
                    fill="none"
                    stroke="#D77A57"
                    strokeWidth="2.5"
                    className="animate-glide"
                  />
                  <circle cx="10" cy="68" r="4" fill="#FFF8ED" />
                  <circle cx="210" cy="26" r="5" fill="#D77A57" />
                  <circle cx="410" cy="30" r="4" fill="#FFF8ED" />
                </svg>
              </div>
            </div>
          </div>

          {/* Right Specification Table (Jesko-style technical readout) */}
          <div className="lg:col-span-6 space-y-6">
            <div className="divide-y divide-ivory/15 border-y border-ivory/15">
              <div className="py-5 flex items-baseline justify-between gap-4">
                <span className="font-mono text-xs tracking-[0.16em] text-ivory/55 uppercase">
                  Road Classification
                </span>
                <span className="font-display text-xl font-semibold text-ivory">
                  {active.roadType}
                </span>
              </div>
              <div className="py-5 flex items-baseline justify-between gap-4">
                <span className="font-mono text-xs tracking-[0.16em] text-ivory/55 uppercase">
                  Mean Operating Speed
                </span>
                <span className="font-mono text-xl font-semibold text-ivory">
                  {active.meanSpeed}
                </span>
              </div>
              <div className="py-5 flex items-baseline justify-between gap-4">
                <span className="font-mono text-xs tracking-[0.16em] text-ivory/55 uppercase">
                  80% Conformal Half-Width
                </span>
                <span className="font-mono text-xl font-semibold text-terracotta-light">
                  {active.conformalBand}
                </span>
              </div>
              <div className="py-5 flex items-baseline justify-between gap-4">
                <span className="font-mono text-xs tracking-[0.16em] text-ivory/55 uppercase">
                  Scheduled Headway
                </span>
                <span className="font-mono text-xl font-semibold text-ivory">
                  {active.headway}
                </span>
              </div>
            </div>

            <p className="text-sm leading-relaxed text-ivory/75">{active.notes}</p>
          </div>
        </div>
      </div>
    </section>
  );
}
