const DEFAULT_API_BASE_URL = "http://localhost:8000/api/v1";

export function getApiBaseUrl(): string {
  return process.env.NEXT_PUBLIC_API_BASE_URL ?? DEFAULT_API_BASE_URL;
}

export interface ApiCallResult<T> {
  data: T;
  source: "backend" | "simulation";
}

export async function postJsonWithFallback<TRequest, TResponse>(
  path: string,
  payload: TRequest,
  fallbackFactory: (req: TRequest) => TResponse,
  timeoutMs = 1500
): Promise<ApiCallResult<TResponse>> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${getApiBaseUrl()}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!res.ok) {
      return { data: fallbackFactory(payload), source: "simulation" };
    }

    const data = (await res.json()) as TResponse;
    return { data, source: "backend" };
  } catch {
    clearTimeout(timer);
    return { data: fallbackFactory(payload), source: "simulation" };
  }
}

export async function getJsonWithFallback<TResponse>(
  path: string,
  fallbackFactory: () => TResponse,
  timeoutMs = 1200
): Promise<ApiCallResult<TResponse>> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${getApiBaseUrl()}${path}`, {
      method: "GET",
      signal: controller.signal,
    });
    clearTimeout(timer);

    if (!res.ok) {
      return { data: fallbackFactory(), source: "simulation" };
    }

    const data = (await res.json()) as TResponse;
    return { data, source: "backend" };
  } catch {
    clearTimeout(timer);
    return { data: fallbackFactory(), source: "simulation" };
  }
}
