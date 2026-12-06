// Runs before the static assets: one canonical host, the right type for the engine, and long caching for
// the files whose names carry their content hash.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.frankentorch.com") {
      url.hostname = "frankentorch.com";
      return Response.redirect(url.href, 308);
    }
    const response = await env.ASSETS.fetch(request);
    // Everything under /assets/ is named by its content hash, so a copy never goes stale. Only a 200 is
    // marked: a 404 there (a deploy still landing, say) must not be kept by browsers for a year.
    if (url.pathname.startsWith("/assets/") && response.status === 200) {
      const kept = new Response(response.body, response);
      kept.headers.set("Cache-Control", "public, max-age=31536000, immutable");
      // Streaming compilation needs application/wasm.
      if (url.pathname.endsWith(".wasm")) kept.headers.set("Content-Type", "application/wasm");
      return kept;
    }
    return response;
  },
};
