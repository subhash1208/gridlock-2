import type { Metadata, Viewport } from "next";
import { Plus_Jakarta_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { Providers } from "./providers";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
  weight: ["400", "500", "600"],
});

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
};

export const metadata: Metadata = {
  title: "Namma Traffic Lens — Bengaluru Parking Congestion Intelligence",
  description:
    "AI-powered parking congestion analytics for Bengaluru — hotspot detection, economic impact scoring, and enforcement optimization.",
  icons: {
    icon: "/logo.png",
    apple: "/logo.png",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <body
        className={`${plusJakarta.variable} ${plusJakarta.className} ${jetbrainsMono.variable} min-h-screen bg-[var(--color-bg-base)] text-[var(--color-text-primary)] antialiased`}
      >
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
