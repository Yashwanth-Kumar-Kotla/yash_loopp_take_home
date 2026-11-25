import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Strict mode double-mounts components in development: the LiveKit room would connect, disconnect and
  // reconnect, and a mic publish on the first (torn-down) connection fails with "engine not connected
  // within timeout". Production never double-mounts; this keeps dev behaving like prod.
  reactStrictMode: false,
};

export default nextConfig;
