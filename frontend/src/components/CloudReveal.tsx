"use client";

import type { ReactNode } from "react";
import { useScrollReveal } from "@/hooks/useScrollReveal";

interface CloudRevealProps {
  children: ReactNode;
  className?: string;
  delayMs?: number;
}

export function CloudReveal({ children, className = "", delayMs = 0 }: CloudRevealProps) {
  const { ref, isVisible } = useScrollReveal<HTMLDivElement>(0.12);

  return (
    <div
      ref={ref}
      style={{ transitionDelay: `${delayMs}ms` }}
      className={`cloud-reveal ${isVisible ? "is-visible" : ""} ${className}`}
    >
      {children}
    </div>
  );
}
