"use client";

import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowUpRight, Menu, X } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/planner", label: "Planner" },
  { href: "/map", label: "Live Map" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/models", label: "ML Lab" },
];

export function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="fixed inset-x-0 top-0 z-50 px-4 pt-4 sm:px-8 sm:pt-5 pointer-events-none">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4">
        {/* Brand Pill */}
        <Link
          href="/"
          className="pointer-events-auto inline-flex items-center gap-3 rounded-full border border-espresso/15 bg-ivory/85 px-4 py-2.5 shadow-pill backdrop-blur-xl transition-transform duration-300 ease-flight hover:-translate-y-0.5"
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-espresso text-[10px] font-mono font-semibold text-ivory">
            M
          </span>
          <span className="font-display text-sm font-bold tracking-[0.14em] text-espresso uppercase">
            MOVIQ
          </span>
          <span className="hidden sm:inline-block h-3 w-px bg-espresso/20" />
          <span className="hidden sm:inline-block font-mono text-[10px] tracking-[0.14em] text-espresso/60 uppercase">
            23.2599° N · BHOPAL
          </span>
        </Link>

        {/* Center Navigation Pill */}
        <nav
          aria-label="Primary navigation"
          className="pointer-events-auto hidden md:flex items-center gap-1 rounded-full border border-espresso/15 bg-ivory/85 p-1.5 shadow-pill backdrop-blur-xl"
        >
          {NAV_ITEMS.map((item) => {
            const active = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-full px-4 py-1.5 text-xs font-medium tracking-wide transition-all duration-300 ease-flight ${
                  active
                    ? "bg-espresso text-ivory shadow-sm"
                    : "text-espresso/75 hover:bg-espresso/5 hover:text-espresso"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* Right Action Pill */}
        <div className="pointer-events-auto flex items-center gap-2">
          <div className="hidden lg:flex items-center gap-2 rounded-full border border-espresso/15 bg-ivory/85 px-3.5 py-2 backdrop-blur-xl">
            <span className="h-2 w-2 rounded-full bg-slateTeal animate-pulse" />
            <span className="font-mono text-[10px] tracking-[0.12em] text-espresso/70 uppercase">
              Pilot v1.0
            </span>
          </div>

          <Link
            href="/planner"
            className="hidden sm:inline-flex items-center gap-2 rounded-full bg-espresso px-5 py-2.5 text-xs font-medium tracking-wide text-ivory shadow-pill transition-all duration-300 ease-flight hover:bg-espresso-800 hover:-translate-y-0.5"
          >
            <span>Plan Route</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Link>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label={mobileOpen ? "Close menu" : "Open menu"}
            className="md:hidden inline-flex h-10 w-10 items-center justify-center rounded-full border border-espresso/15 bg-ivory/90 text-espresso shadow-pill backdrop-blur-xl"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="pointer-events-auto mx-auto mt-3 max-w-sm rounded-3xl border border-espresso/15 bg-ivory/95 p-4 shadow-editorial backdrop-blur-xl md:hidden">
          <div className="flex flex-col gap-1">
            {NAV_ITEMS.map((item) => {
              const active = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileOpen(false)}
                  className={`flex items-center justify-between rounded-2xl px-4 py-3 text-sm font-medium transition-colors ${
                    active ? "bg-espresso text-ivory" : "text-espresso hover:bg-espresso/5"
                  }`}
                >
                  <span>{item.label}</span>
                  <ArrowUpRight className="h-4 w-4 opacity-60" />
                </Link>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
}
