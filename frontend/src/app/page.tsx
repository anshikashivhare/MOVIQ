import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { HeroPortal } from "@/components/HeroPortal";
import { EditorialStatement } from "@/components/EditorialStatement";
import { FleetAndModesShowcase } from "@/components/FleetAndModesShowcase";
import { CloudReveal } from "@/components/CloudReveal";
import { JourneyPlannerWidget } from "@/components/JourneyPlannerWidget";
import { BhopalTransitMap } from "@/maps/BhopalTransitMap";
import { KpiStrip } from "@/dashboard/KpiStrip";

export default function HomePage() {
  return (
    <>
      {/* 1. Jesko-inspired Window Aperture Hero */}
      <HeroPortal />

      {/* 2. Cloud-Clearing Editorial Statement */}
      <EditorialStatement />

      {/* 3. Espresso Contrast Fleet & Multimodal Tiers */}
      <FleetAndModesShowcase />

      {/* 4. Live Bhopal Geospatial Corridor Preview */}
      <section className="bg-ivory py-24 sm:py-32 px-6 sm:px-10 hairline-b">
        <div className="mx-auto max-w-7xl space-y-12">
          <CloudReveal>
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
              <div>
                <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-4">
                  03 · Live Spatial Canvas
                </p>
                <h2 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
                  Six corridors, mapped in warm clarity.
                </h2>
              </div>
              <Link
                href="/map"
                className="inline-flex items-center gap-2 rounded-full border border-espresso/20 bg-white px-6 py-3 text-xs font-semibold tracking-wider text-espresso uppercase transition-all duration-300 ease-flight hover:bg-espresso hover:text-ivory self-start md:self-auto"
              >
                <span>Open Full Explorer</span>
                <ArrowUpRight className="h-4 w-4" />
              </Link>
            </div>
          </CloudReveal>

          <BhopalTransitMap heightClassName="h-[460px] sm:h-[520px]" />
        </div>
      </section>

      {/* 5. Conformal ML Precision & Operator Telemetry Snapshot */}
      <section className="bg-ivory-200/60 py-24 sm:py-28 px-6 sm:px-10 hairline-b">
        <div className="mx-auto max-w-7xl space-y-12">
          <CloudReveal>
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
              <div>
                <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-4">
                  04 · Conformal Intelligence
                </p>
                <h2 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
                  Calibrated intervals, not blind guesses.
                </h2>
              </div>
              <div className="flex flex-wrap gap-3">
                <Link
                  href="/dashboard"
                  className="inline-flex items-center gap-2 rounded-full border border-espresso/20 bg-white px-5 py-2.5 text-xs font-semibold tracking-wider text-espresso uppercase hover:bg-espresso hover:text-ivory transition-colors"
                >
                  <span>Operator Cockpit</span>
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </Link>
                <Link
                  href="/models"
                  className="inline-flex items-center gap-2 rounded-full bg-espresso px-5 py-2.5 text-xs font-semibold tracking-wider text-ivory uppercase hover:bg-espresso-800 transition-colors"
                >
                  <span>Inspect ML Lab</span>
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          </CloudReveal>

          <KpiStrip />
        </div>
      </section>

      {/* 6. Frictionless Journey Inquiry / Dispatch */}
      <section className="bg-ivory py-24 sm:py-32 px-6 sm:px-10">
        <div className="mx-auto max-w-7xl space-y-12">
          <CloudReveal>
            <div className="max-w-2xl space-y-4">
              <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase">
                05 · Instant Dispatch
              </p>
              <h2 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
                Where across Bhopal are you headed?
              </h2>
              <p className="text-sm sm:text-base text-espresso/75">
                Compare direct BCLL trunk lines against multimodal BRTS + smart IPT itineraries
                with live 80% conformal arrival intervals.
              </p>
            </div>
          </CloudReveal>

          <JourneyPlannerWidget compact />
        </div>
      </section>
    </>
  );
}
