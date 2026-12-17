import Link from "next/link";
import { ArrowUpRight } from "lucide-react";

export function Footer() {
  return (
    <footer className="bg-espresso text-ivory pt-20 pb-12 px-6 sm:px-10 border-t border-ivory/10">
      <div className="mx-auto max-w-7xl">
        <div className="grid grid-cols-1 gap-12 pb-16 border-b border-ivory/15 md:grid-cols-12">
          <div className="md:col-span-5 space-y-5">
            <div className="inline-flex items-center gap-3">
              <span className="flex h-7 w-7 items-center justify-center rounded-full border border-ivory/30 font-mono text-xs">
                M
              </span>
              <span className="font-mono text-xs tracking-[0.22em] text-ivory/70 uppercase">
                Bhopal Multimodal Transit OS
              </span>
            </div>
            <p className="max-w-md text-sm leading-relaxed text-ivory/75">
              MOVIQ unifies Bhopal City Link Limited corridors, intermediate public transport,
              and conformal machine learning into one calm, predictive urban mobility layer.
            </p>
            <div className="font-mono text-[11px] tracking-[0.14em] text-ivory/50 uppercase">
              23.2599° N · 77.4126° E — Madhya Pradesh, India
            </div>
          </div>

          <div className="md:col-span-3 space-y-4">
            <h3 className="font-mono text-[11px] tracking-[0.2em] text-ivory/50 uppercase">
              Platform
            </h3>
            <ul className="space-y-2.5 text-sm text-ivory/80">
              <li>
                <Link href="/planner" className="hover:text-ivory transition-colors inline-flex items-center gap-1">
                  Multimodal Planner <ArrowUpRight className="h-3.5 w-3.5 opacity-60" />
                </Link>
              </li>
              <li>
                <Link href="/map" className="hover:text-ivory transition-colors inline-flex items-center gap-1">
                  Live Corridor Map <ArrowUpRight className="h-3.5 w-3.5 opacity-60" />
                </Link>
              </li>
              <li>
                <Link href="/dashboard" className="hover:text-ivory transition-colors inline-flex items-center gap-1">
                  Operator Dashboard <ArrowUpRight className="h-3.5 w-3.5 opacity-60" />
                </Link>
              </li>
              <li>
                <Link href="/models" className="hover:text-ivory transition-colors inline-flex items-center gap-1">
                  ML Telemetry Lab <ArrowUpRight className="h-3.5 w-3.5 opacity-60" />
                </Link>
              </li>
            </ul>
          </div>

          <div className="md:col-span-4 space-y-4">
            <h3 className="font-mono text-[11px] tracking-[0.2em] text-ivory/50 uppercase">
              Synthetic Pilot Notice
            </h3>
            <p className="text-xs leading-relaxed text-ivory/65">
              All route geometries, conformal uncertainty intervals, and Phase 4–6 HGB/RF metrics
              are calibrated on <code className="font-mono text-ivory/90">MOVIQ_Bhopal_Synthetic_Dataset v1.0</code>{" "}
              (24,000 ETA &amp; 18,000 demand observations). Intended for architectural &amp; algorithmic prototyping.
            </p>
            <div className="inline-flex items-center gap-2 rounded-full border border-ivory/15 px-3 py-1 font-mono text-[10px] tracking-[0.16em] text-ivory/70 uppercase">
              <span className="h-1.5 w-1.5 rounded-full bg-terracotta-light" />
              Next.js App Router · FastAPI Ready
            </div>
          </div>
        </div>

        <div className="pt-10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="font-display text-4xl sm:text-6xl font-bold tracking-monumental text-ivory/95">
            MOVIQ<span className="text-terracotta-light">.</span>
          </div>
          <div className="font-mono text-[11px] tracking-[0.16em] text-ivory/50 uppercase">
            Unified Urban Mobility · Bhopal Pilot
          </div>
        </div>
      </div>
    </footer>
  );
}
