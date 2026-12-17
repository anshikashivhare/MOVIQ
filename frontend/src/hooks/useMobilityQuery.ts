"use client";

import { useCallback, useEffect, useState } from "react";
import type {
  DisruptionAlert,
  JourneyPlanRequest,
  MultimodalItinerary,
  TransitRoute,
  VehicleTelemetry,
} from "@/types/mobility";
import { getLiveFleetAndDisruptions, planMultimodalTrip } from "@/services/mobilityService";

export function useLiveNetwork() {
  const [vehicles, setVehicles] = useState<VehicleTelemetry[]>([]);
  const [disruptions, setDisruptions] = useState<DisruptionAlert[]>([]);
  const [routes, setRoutes] = useState<TransitRoute[]>([]);
  const [source, setSource] = useState<"backend" | "simulation">("simulation");
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    const res = await getLiveFleetAndDisruptions();
    setVehicles(res.data.vehicles);
    setDisruptions(res.data.disruptions);
    setRoutes(res.data.routes);
    setSource(res.source);
    setLoading(false);
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return { vehicles, disruptions, routes, source, loading, refresh };
}

export function useJourneyPlanner(initialRequest: JourneyPlanRequest) {
  const [request, setRequest] = useState<JourneyPlanRequest>(initialRequest);
  const [itineraries, setItineraries] = useState<MultimodalItinerary[]>([]);
  const [source, setSource] = useState<"backend" | "simulation">("simulation");
  const [loading, setLoading] = useState(false);

  const runPlan = useCallback(async (nextReq: JourneyPlanRequest) => {
    setLoading(true);
    setRequest(nextReq);
    const res = await planMultimodalTrip(nextReq);
    setItineraries(res.data);
    setSource(res.source);
    setLoading(false);
  }, []);

  useEffect(() => {
    runPlan(initialRequest);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return { request, itineraries, source, loading, runPlan };
}
