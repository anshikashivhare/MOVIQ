"use client";

import dynamic from "next/dynamic";
import type { BhopalMapClientProps } from "@/maps/BhopalMapClient";

const DynamicBhopalMap = dynamic(() => import("@/maps/BhopalMapClient"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[520px] w-full items-center justify-center rounded-[2rem] border border-espresso/15 bg-ivory-200/80">
      <div className="text-center space-y-2">
        <div className="font-mono text-[11px] tracking-[0.2em] text-espresso/60 uppercase">
          Initializing Geospatial Layer
        </div>
        <div className="font-display text-lg font-semibold text-espresso">
          Loading Bhopal Corridors...
        </div>
      </div>
    </div>
  ),
});

export function BhopalTransitMap(props: BhopalMapClientProps) {
  return <DynamicBhopalMap {...props} />;
}
