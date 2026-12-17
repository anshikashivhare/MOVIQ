"use client";

import Link from "next/link";
import { ArrowDown, ArrowUpRight, Compass, Radio } from "lucide-react";
import { usePortalScroll } from "@/hooks/useScrollReveal";

export function HeroPortal() {
  const scrollProgress = usePortalScroll(600);

  // Subtle Jesko-inspired portal expansion & counter-parallax as user scrolls
  const portalScale = 1 + scrollProgress * 0.12;
  const horizonTranslateY = scrollProgress * -36;
  const headlineOpacity = Math.max(0.25, 1 - scrollProgress * 0.75);

  return (
    <section className="relative min-h-screen overflow-hidden bg-ivory pt-28 pb-16 px-6 sm:px-10 flex flex-col justify-between atmospheric-grain">
      {/* Top Editorial Micro-Header */}
      <div className="mx-auto w-full max-w-7xl flex flex-wrap items-center justify-between gap-4 pt-2">
        <div className="inline-flex items-center gap-2.5 font-mono text-[11px] tracking-[0.2em] text-espresso/65 uppercase">
          <Compass className="h-3.5 w-3.5 text-terracotta" />
          <span>Unified Multimodal Mobility · Bhopal Pilot</span>
        </div>
        <div className="inline-flex items-center gap-2 font-mono text-[11px] tracking-[0.2em] text-espresso/65 uppercase">
          <Radio className="h-3.5 w-3.5 text-slateTeal" />
          <span>HGB Conformal Engine · 80.75% Coverage</span>
        </div>
      </div>

      {/* Central Jesko-Inspired Portal + Monumental Display */}
      <div className="mx-auto w-full max-w-7xl my-auto py-8 sm:py-12">
        <div
          style={{ opacity: headlineOpacity }}
          className="text-center space-y-5 transition-opacity duration-150"
        >
          <p className="font-mono text-[11px] tracking-[0.26em] text-espresso/60 uppercase">
            Corridors SR-01 — SR-06 · 36 Nodes · Zero Clutter
          </p>
          <h1 className="font-display text-5xl sm:text-7xl lg:text-[6.25rem] font-bold tracking-monumental leading-[0.94] text-espresso">
            We are urban
            <br />
            movement<span className="text-terracotta">.</span>
          </h1>
        </div>

        {/* Window-Aperture Portal (scales subtly on scroll like looking through a cabin aperture) */}
        <div className="relative mx-auto mt-10 sm:mt-14 max-w-5xl">
          <div
            style={{ transform: `scale(${portalScale})` }}
            className="relative mx-auto overflow-hidden rounded-[48px] sm:rounded-[180px] border border-espresso/15 bg-espresso shadow-editorial transition-transform duration-150 ease-out"
          >
            {/* Atmospheric Bhopal Horizon & Transit Telemetry Scene */}
            <div className="relative h-[320px] sm:h-[420px] w-full overflow-hidden">
              {/* Warm sunset-to-ivory sky gradient */}
              <div
                className="absolute inset-0"
                style={{
                  background:
                    "linear-gradient(180deg, #2B2221 0%, #4E3C38 34%, #B86E4B 68%, #F3DEC0 100%)",
                }}
              />

              {/* Subtle horizon sun glow */}
              <div
                style={{ transform: `translateY(${horizonTranslateY * 0.5}px)` }}
                className="absolute left-1/2 top-[48%] h-44 w-44 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ivory/35 blur-2xl"
              />

              {/* Parallax Bhopal Upper Lake + VIP Road Causeway SVG */}
              <svg
                viewBox="0 0 1200 440"
                preserveAspectRatio="xMidYMid slice"
                style={{ transform: `translateY(${horizonTranslateY}px)` }}
                className="absolute inset-0 h-[115%] w-full"
                aria-hidden="true"
              >
                {/* Distant Vindhya hills silhouette */}
                <path
                  d="M0 250 Q 190 195 360 230 T 760 215 T 1200 245 L 1200 440 L 0 440 Z"
                  fill="#312726"
                  fillOpacity="0.42"
                />
                {/* Upper Lake water plane */}
                <path
                  d="M0 280 Q 300 265 600 278 T 1200 270 L 1200 440 L 0 440 Z"
                  fill="#241C1B"
                  fillOpacity="0.72"
                />
                {/* Elevated transit corridor arc */}
                <path
                  d="M -40 365 C 240 290, 560 325, 1240 245"
                  stroke="#FFF8ED"
                  strokeOpacity="0.35"
                  strokeWidth="2"
                  fill="none"
                />
                <path
                  d="M -40 365 C 240 290, 560 325, 1240 245"
                  stroke="#FFF8ED"
                  strokeWidth="2.5"
                  fill="none"
                  className="animate-glide"
                />
                {/* Secondary feeder trajectory */}
                <path
                  d="M 80 410 C 380 350, 740 360, 1120 315"
                  stroke="#D77A57"
                  strokeOpacity="0.75"
                  strokeWidth="2"
                  fill="none"
                  className="animate-glide"
                />

                {/* Bhopal Hub Beacons */}
                <g transform="translate(260, 326)">
                  <circle r="11" fill="#FFF8ED" fillOpacity="0.2" className="animate-beacon" />
                  <circle r="4" fill="#FFF8ED" />
                </g>
                <g transform="translate(610, 304)">
                  <circle r="13" fill="#B85D3B" fillOpacity="0.35" className="animate-beacon" />
                  <circle r="4.5" fill="#FFF8ED" />
                </g>
                <g transform="translate(940, 272)">
                  <circle r="11" fill="#FFF8ED" fillOpacity="0.2" className="animate-beacon" />
                  <circle r="4" fill="#FFF8ED" />
                </g>
              </svg>

              {/* Floating Cabin Telemetry HUD inside Portal */}
              <div className="relative z-10 flex h-full flex-col justify-between p-6 sm:p-10 text-ivory">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="rounded-full border border-ivory/25 bg-espresso/45 px-4 py-1.5 backdrop-blur-md font-mono text-[10px] tracking-[0.18em] uppercase">
                    SR-01 · Bairagarh ⇄ Rani Kamalapati
                  </div>
                  <div className="rounded-full border border-ivory/25 bg-espresso/45 px-4 py-1.5 backdrop-blur-md font-mono text-[10px] tracking-[0.18em] uppercase">
                    ETA 14.2 min · ±2.46 min (80% OOF)
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
                  <div className="max-w-md space-y-1.5">
                    <div className="font-mono text-[10px] tracking-[0.22em] text-ivory/70 uppercase">
                      Live Multimodal Telemetry
                    </div>
                    <p className="font-display text-xl sm:text-2xl font-semibold tracking-editorial text-ivory">
                      Bhopal transit, calibrated to the minute.
                    </p>
                  </div>

                  <div className="flex items-center gap-3">
                    <Link
                      href="/planner"
                      className="inline-flex items-center gap-2 rounded-full bg-ivory px-5 py-2.5 text-xs font-semibold tracking-wide text-espresso transition-transform duration-300 ease-flight hover:scale-[1.03]"
                    >
                      <span>Launch Planner</span>
                      <ArrowUpRight className="h-3.5 w-3.5" />
                    </Link>
                    <Link
                      href="/map"
                      className="inline-flex items-center gap-2 rounded-full border border-ivory/35 bg-espresso/50 px-5 py-2.5 text-xs font-medium tracking-wide text-ivory backdrop-blur-md transition-colors hover:bg-espresso/75"
                    >
                      <span>Open Map</span>
                    </Link>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Flanking Precision Readouts */}
          <div className="mt-8 grid grid-cols-2 gap-4 sm:grid-cols-4 border-t border-espresso/12 pt-6">
            <div>
              <div className="font-mono text-[10px] tracking-[0.18em] text-espresso/55 uppercase">
                Corridors
              </div>
              <div className="mt-1 font-display text-2xl font-bold text-espresso">06 Active</div>
            </div>
            <div>
              <div className="font-mono text-[10px] tracking-[0.18em] text-espresso/55 uppercase">
                Transit Nodes
              </div>
              <div className="mt-1 font-display text-2xl font-bold text-espresso">36 Stops</div>
            </div>
            <div>
              <div className="font-mono text-[10px] tracking-[0.18em] text-espresso/55 uppercase">
                ETA HGB MAE
              </div>
              <div className="mt-1 font-display text-2xl font-bold text-espresso">2.28 min</div>
            </div>
            <div>
              <div className="font-mono text-[10px] tracking-[0.18em] text-espresso/55 uppercase">
                Telemetry R²
              </div>
              <div className="mt-1 font-display text-2xl font-bold text-espresso">0.9918</div>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Scroll Cue */}
      <div className="mx-auto w-full max-w-7xl flex items-center justify-between pt-4">
        <span className="font-mono text-[10px] tracking-[0.2em] text-espresso/50 uppercase">
          Scroll to descend through the network
        </span>
        <a
          href="#statement"
          className="inline-flex items-center gap-2 font-mono text-[10px] tracking-[0.2em] text-espresso/70 uppercase hover:text-espresso transition-colors"
        >
          <span>Explore</span>
          <ArrowDown className="h-3.5 w-3.5 animate-bounce" />
        </a>
      </div>
    </section>
  );
}
