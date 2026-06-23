/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  turbopack: {},
  async rewrites() {
    return [
      { source: "/api/v1/:path*", destination: "http://localhost:8000/api/v1/:path*" },
      { source: "/health", destination: "http://localhost:8000/health" },
      { source: "/docs", destination: "http://localhost:8000/docs" },
      { source: "/openapi.json", destination: "http://localhost:8000/openapi.json" },
    ];
  },
  webpack: (config) => {
    config.resolve.fallback = {
      ...config.resolve.fallback,
      fs: false,
    };
    return config;
  },
};

export default nextConfig;
