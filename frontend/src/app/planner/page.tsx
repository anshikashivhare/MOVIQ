"use client";

import { useState } from "react";
import { JourneyPlannerWidget } from "@/components/JourneyPlannerWidget";
import { BhopalTransitMap } from "@/maps/BhopalTransitMap";
import type { MultimodalItinerary } from "@/types/mobility";

export default function PlannerPage() {
  const [selectedItinerary, setSelectedItinerary] = useState<MultimodalItinerary | null>(null);

  return (
    <div className="min-h-screen bg-ivory pt-28 pb-24 px-6 sm:px-10">
      <div className="mx-auto max-w-7xl space-y-10">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-8 border-b border-espresso/12">
          <div>
            <p className="font-mono text-[11px] tracking-[0.22em] text-terracotta uppercase mb-3">
              Multimodal Graph Engine · Bhopal Pilot
            </p>
            <h1 className="font-display text-4xl sm:text-5xl font-bold tracking-monumental text-espresso">
              Journey Planner
            </h1>
          </div>
          <p className="max-w-md text-sm text-espresso/70">
            Select any computed itinerary below to trace its multimodal legs and transfer hubs
            directly across the Bhopal network map.
          </p>
        </div>

        <BhopalTransitMap
          highlightedItinerary={selectedItinerary}
          heightClassName="h-[420px] sm:h-[480px]"
        />

        <JourneyPlannerWidget onSelectItinerary={setSelectedItinerary} />
      </div>
    </div>
  );
}
